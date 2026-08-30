"""Turn benchmark_results.csv into a short engineering report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

STRATEGY_NOTES = {
    "single": "One process. The baseline every speedup is measured against.",
    "ddp": "Model replicated on every rank; data sharded. Params and optimizer state are duplicated in full on each rank.",
    "dp": "Legacy single-process multi-GPU. Superseded by DDP; needs >=2 CUDA devices.",
    "zero1": "DDP plus sharded optimizer state. Params and grads stay replicated, so only the optimizer column should drop.",
    "fsdp": "ZeRO-3. Params, grads, and optimizer state are all sharded, so both memory columns drop, paid for with gather/scatter traffic.",
    "tp": "Weights split within each layer; every rank sees the same batch. Communicates twice per block, so it is latency-bound on small models.",
    "pp": "Contiguous layer groups per rank, run as microbatches. Memory drops roughly linearly, but pipeline bubbles cap the speedup.",
}


def _float(row: dict[str, str], key: str) -> float | None:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/benchmark_results.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/analysis.md"))
    args = parser.parse_args()

    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    successful = [row for row in rows if row.get("status") == "success"]
    lines = ["# Distributed-training benchmark", "", f"Source: `{args.csv}`", ""]

    if successful:
        first = successful[0]
        lines.extend(
            [
                f"Model: `{first.get('model_size')}` preset, "
                f"{first.get('params_total_m')}M parameters. "
                f"Device: `{first.get('device')}`.",
                "",
            ]
        )

    lines.append("## Throughput and scaling")
    lines.append("")
    lines.append(
        "| Strategy | Processes | Throughput (samples/s) | Speedup | Efficiency | Status |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in rows:
        lines.append(
            "| {strategy} | {world_size} | {throughput} | {speedup} | {efficiency} | {status} |".format(
                strategy=row.get("strategy", ""),
                world_size=row.get("world_size", ""),
                throughput=row.get("throughput_samples_per_s") or "—",
                speedup=row.get("speedup_vs_single") or "—",
                efficiency=(row.get("scaling_efficiency_pct") or "—")
                + ("%" if row.get("scaling_efficiency_pct") else ""),
                status=row.get("status", ""),
            )
        )

    lines.extend(["", "## Per-rank memory", "", "How much state one rank holds. This is what the sharding strategies exist to reduce.", ""])
    lines.append("| Strategy | Processes | Params (MB) | Optimizer state (MB) | Total (MB) | vs DDP | Peak RSS (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in successful:
        lines.append(
            "| {strategy} | {world_size} | {params} | {optim} | {total} | {vs_ddp} | {rss} |".format(
                strategy=row.get("strategy", ""),
                world_size=row.get("world_size", ""),
                params=row.get("param_mb_local_max_rank", "—"),
                optim=row.get("optimizer_state_mb_local_max_rank", "—"),
                total=row.get("state_mb_local", "—"),
                vs_ddp=(row.get("state_vs_ddp_pct") or "—")
                + ("%" if row.get("state_vs_ddp_pct") else ""),
                rss=row.get("peak_rss_mb_max_rank", "—"),
            )
        )

    lines.extend(["", "## Interpretation", ""])
    if len(successful) < 2:
        lines.append(
            "There are not yet two successful configurations. Fix the failed run or "
            "run on a machine with the requested number of GPUs/processes."
        )
    else:
        baseline = next((r for r in successful if r.get("strategy") == "single"), None)
        if baseline is None:
            lines.append("No single-process baseline was available, so speedup is undefined.")
        else:
            best = max(
                successful, key=lambda r: _float(r, "throughput_samples_per_s") or float("-inf")
            )
            lines.append(
                f"Highest throughput: `{best.get('strategy')}` at world size "
                f"{best.get('world_size')} ({best.get('throughput_samples_per_s')} samples/s)."
            )
            leanest = min(successful, key=lambda r: _float(r, "state_mb_local") or float("inf"))
            lines.append(
                f"Smallest per-rank state: `{leanest.get('strategy')}` at world size "
                f"{leanest.get('world_size')} ({leanest.get('state_mb_local')} MB, "
                f"{leanest.get('state_vs_ddp_pct')}% of DDP)."
            )
            losses = [_float(r, "average_loss") for r in successful]
            losses = [v for v in losses if v is not None]
            if losses:
                spread = max(losses) - min(losses)
                lines.append(
                    f"Average loss across strategies spans {min(losses):.6f}–{max(losses):.6f} "
                    f"(spread {spread:.2e}). A tight spread is the correctness signal that every "
                    "strategy computed the same thing by a different route."
                )

    observed = [s for s in STRATEGY_NOTES if any(r.get("strategy") == s for r in rows)]
    if observed:
        lines.extend(["", "## What each strategy trades", ""])
        for strategy in observed:
            lines.append(f"- **{strategy}**: {STRATEGY_NOTES[strategy]}")

    skipped = [row for row in rows if row.get("status") == "skipped"]
    if skipped:
        lines.extend(["", "## Skipped configurations", ""])
        for row in skipped:
            lines.append(f"- `{row.get('run_name')}`: {row.get('error')}")

    lines.extend(
        [
            "",
            "## What this experiment isolates",
            "",
            "- The model, synthetic workload, and seed stay constant across strategies.",
            "- `world_size` changes how many processes participate.",
            "- Data-parallel strategies shard the batch, so `global_batch_size = batch_size x world_size`.",
            "- Tensor and pipeline parallelism replicate the batch instead, so their global batch size stays at the per-rank value and samples are counted once rather than summed.",
            "- Throughput is measured using the slowest rank's elapsed time, so one straggler affects the result.",
            "- A failed configuration is recorded as data rather than silently omitted; an unsupported one is recorded as skipped.",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
