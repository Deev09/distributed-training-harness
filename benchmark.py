"""Orchestrate repeatable benchmark runs across parallelism strategies."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import strategies

# train.py prints this prefix when a strategy cannot run on this hardware.
UNSUPPORTED_MARKER = "UNSUPPORTED:"
# Strategies that are single-process by construction, so they never join a sweep.
SINGLE_PROCESS_ONLY = {"single", "dp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--world-sizes",
        default="1,2",
        help="Comma-separated process counts, e.g. 1,2,4",
    )
    parser.add_argument(
        "--strategies",
        default="ddp",
        help=(
            "Comma-separated parallelism strategies to compare at each world size "
            "> 1. Known: " + ", ".join(sorted(strategies.BUILDERS))
        ),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=16_384)
    parser.add_argument("--batch-size", type=int, default=128, help="Per-rank batch size")
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help=(
            "Hold the global batch constant instead, deriving the per-rank batch "
            "from it. Without this, data-parallel strategies grow the global batch "
            "with world size, so every row optimizes a different problem and the "
            "loss column cannot be compared across runs."
        ),
    )
    parser.add_argument("--model-size", default="large", choices=sorted(strategies.MODEL_PRESETS))
    parser.add_argument(
        "--threads-per-rank",
        type=int,
        default=1,
        help=(
            "Intra-op threads per process, held constant across world sizes so "
            "speedup measures parallelism rather than thread allocation. torchrun "
            "forces 1 for world_size > 1, which would otherwise hand the ws=1 "
            "baseline every core. Pass 0 to leave PyTorch's defaults alone."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def build_plan(world_sizes: list[int], requested: list[str]) -> list[tuple[str, int]]:
    """Expand strategies x world sizes into the runs that actually make sense.

    The single-process baseline is always included: speedup is undefined without
    it. DataParallel is single-process by design, so it is run once at ws=1
    rather than under torchrun.
    """
    plan: list[tuple[str, int]] = [("single", 1)]
    if "dp" in requested:
        plan.append(("dp", 1))
    for world_size in sorted(set(world_sizes)):
        if world_size == 1:
            continue
        for strategy in requested:
            if strategy in SINGLE_PROCESS_ONLY:
                continue
            plan.append((strategy, world_size))
    return plan


def run_one(args: argparse.Namespace, strategy: str, world_size: int) -> dict[str, Any]:
    train_script = Path(__file__).with_name("train.py")
    run_name = f"{strategy}_ws{world_size}"
    base = {"run_name": run_name, "strategy": strategy, "world_size": world_size}

    if args.global_batch_size is not None:
        batch_size = strategies.per_rank_batch(strategy, args.global_batch_size, world_size)
        if batch_size < 1:
            return {
                **base,
                "status": "skipped",
                "error": f"--global-batch-size {args.global_batch_size} does not divide "
                         f"across {world_size} ranks",
            }
    else:
        batch_size = args.batch_size

    if world_size == 1:
        command = [sys.executable, str(train_script)]
    else:
        torchrun = shutil.which("torchrun")
        if torchrun is None:
            # Fall back to the running interpreter so an unactivated venv (where
            # .venv/bin is not on PATH) does not fail the whole sweep.
            fallback = Path(sys.executable).with_name("torchrun")
            if not fallback.exists():
                return {**base, "status": "failed", "error": "torchrun was not found on PATH"}
            torchrun = str(fallback)
        command = [torchrun, "--standalone", "--nproc_per_node", str(world_size), str(train_script)]

    command.extend(
        [
            "--strategy", strategy,
            "--epochs", str(args.epochs),
            "--samples", str(args.samples),
            "--batch-size", str(batch_size),
            "--model-size", args.model_size,
            "--device", args.device,
            "--output-dir", str(args.output_dir),
            "--run-name", run_name,
        ]
    )

    env = os.environ.copy()
    if args.threads_per_rank > 0:
        env["OMP_NUM_THREADS"] = str(args.threads_per_rank)
        env["MKL_NUM_THREADS"] = str(args.threads_per_rank)

    print(f"\n=== strategy={strategy} world_size={world_size} ===")
    completed = subprocess.run(command, text=True, capture_output=True, check=False, env=env)
    combined_output = (completed.stdout + "\n" + completed.stderr).strip()

    # Checked before the return code: torchrun rewrites a child's exit status,
    # so the printed marker is the reliable signal.
    if UNSUPPORTED_MARKER in combined_output:
        match = re.search(rf"{UNSUPPORTED_MARKER}\s*(.+)", combined_output)
        reason = match.group(1).strip() if match else "unsupported on this hardware"
        print(f"skipped: {reason}")
        return {**base, "status": "skipped", "error": reason}

    if completed.returncode != 0:
        print(combined_output[-4_000:])
        return {
            **base,
            "status": "failed",
            "return_code": completed.returncode,
            "error": combined_output[-1_000:],
        }

    summary_path = args.output_dir / f"{run_name}.json"
    if not summary_path.exists():
        return {
            **base,
            "status": "failed",
            "error": "training exited successfully but produced no summary JSON",
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["status"] = "success"
    return summary


def add_derived_metrics(rows: list[dict[str, Any]]) -> None:
    """Attach speedup, scaling efficiency, and per-rank state vs the DDP peer."""
    baseline = next(
        (r for r in rows if r.get("status") == "success" and r.get("strategy") == "single"),
        None,
    )
    baseline_throughput = float(baseline["throughput_samples_per_s"]) if baseline else None

    # Per-rank state that DDP holds at the same world size is the reference point
    # every sharding strategy is trying to beat.
    ddp_state = {
        row["world_size"]: float(row["param_mb_local_max_rank"])
        + float(row["optimizer_state_mb_local_max_rank"])
        for row in rows
        if row.get("status") == "success" and row.get("strategy") == "ddp"
    }

    for row in rows:
        throughput = row.get("throughput_samples_per_s")
        if baseline_throughput and throughput is not None:
            speedup = float(throughput) / baseline_throughput
            row["speedup_vs_single"] = round(speedup, 4)
            row["scaling_efficiency_pct"] = round(100 * speedup / row["world_size"], 2)
        else:
            row["speedup_vs_single"] = ""
            row["scaling_efficiency_pct"] = ""

        if row.get("status") == "success":
            state = float(row["param_mb_local_max_rank"]) + float(
                row["optimizer_state_mb_local_max_rank"]
            )
            row["state_mb_local"] = round(state, 3)
            reference = ddp_state.get(row["world_size"])
            row["state_vs_ddp_pct"] = round(100 * state / reference, 2) if reference else ""
        else:
            row["state_mb_local"] = ""
            row["state_vs_ddp_pct"] = ""


FIELDNAMES = [
    "run_name",
    "strategy",
    "world_size",
    "status",
    "device",
    "backend",
    "omp_num_threads",
    "model_size",
    "params_total_m",
    "shards_data",
    "batch_size_per_rank",
    "global_batch_size",
    "samples_processed",
    "wall_time_s",
    "throughput_samples_per_s",
    "speedup_vs_single",
    "scaling_efficiency_pct",
    "average_loss",
    "param_mb_local_max_rank",
    "optimizer_state_mb_local_max_rank",
    "state_mb_local",
    "state_vs_ddp_pct",
    "peak_rss_mb_max_rank",
    "peak_memory_mb_max_rank",
    "return_code",
    "error",
]


def main() -> None:
    args = parse_args()
    world_sizes = [int(v.strip()) for v in args.world_sizes.split(",") if v.strip()]
    if not world_sizes or any(v < 1 for v in world_sizes):
        raise SystemExit("--world-sizes must contain positive integers")

    requested = [s.strip() for s in args.strategies.split(",") if s.strip()]
    unknown = [s for s in requested if s not in strategies.BUILDERS]
    if unknown:
        raise SystemExit(
            f"unknown strategies {unknown}; known: {', '.join(sorted(strategies.BUILDERS))}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(world_sizes, requested)
    rows = [run_one(args, strategy, world_size) for strategy, world_size in plan]
    add_derived_metrics(rows)

    csv_path = args.output_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {csv_path}")
    header = (
        f"{'strategy':<9} | {'ws':>2} | {'status':<7} | {'throughput':>11} | "
        f"{'speedup':>7} | {'eff%':>6} | {'state MB':>8} | {'vs DDP':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.get('strategy',''):<9} | {row['world_size']:>2} | "
            f"{row.get('status',''):<7} | "
            f"{str(row.get('throughput_samples_per_s','')):>11} | "
            f"{str(row.get('speedup_vs_single','')):>7} | "
            f"{str(row.get('scaling_efficiency_pct','')):>6} | "
            f"{str(row.get('state_mb_local','')):>8} | "
            f"{str(row.get('state_vs_ddp_pct','')):>7}"
        )
    skipped = [r for r in rows if r.get("status") == "skipped"]
    for row in skipped:
        print(f"\nskipped {row['run_name']}: {row['error']}")


if __name__ == "__main__":
    main()
