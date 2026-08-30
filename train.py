"""Small, reproducible distributed-training workload.

The script intentionally uses synthetic data so that benchmark results are about
the execution system rather than dataset download or preprocessing noise.

Single process:
    python train.py --device cpu --strategy single

DDP on one machine:
    torchrun --standalone --nproc_per_node=2 train.py --strategy ddp

Other parallelism strategies (see strategies.STRATEGY_HELP):
    torchrun --standalone --nproc_per_node=2 train.py --strategy fsdp
    torchrun --standalone --nproc_per_node=2 train.py --strategy tp
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import strategies
from strategies import UnsupportedStrategy

# Exit code the benchmark runner reads as "skipped, not broken".
UNSUPPORTED_EXIT_CODE = 3


@dataclass
class RankContext:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy",
        choices=["auto", *sorted(strategies.BUILDERS)],
        default="auto",
        help=(
            "auto: 'single' when run directly, 'ddp' under torchrun, so the same "
            "command works either way. "
            + "; ".join(f"{k}: {v}" for k, v in strategies.STRATEGY_HELP.items())
        ),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=16_384)
    parser.add_argument("--input-dim", type=int, default=128)
    parser.add_argument(
        "--model-size",
        choices=sorted(strategies.MODEL_PRESETS),
        default="large",
        help="Preset model scale. Sharding only pays off above 'small'.",
    )
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override the preset")
    parser.add_argument("--num-blocks", type=int, default=None, help="Override the preset")
    parser.add_argument("--ffn-mult", type=int, default=None, help="Override the preset")
    parser.add_argument("--batch-size", type=int, default=128, help="Per-rank batch size")
    parser.add_argument(
        "--pp-microbatches",
        type=int,
        default=None,
        help="Pipeline microbatches per step (default: world_size)",
    )
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def distributed_setup(requested_device: str) -> RankContext:
    """Initialize the process group if launched by torchrun."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")

    use_cuda = requested_device == "cuda" or (
        requested_device == "auto" and torch.cuda.is_available()
    )
    if use_cuda:
        if world_size > 1:
            torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank if world_size > 1 else 0)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if world_size > 1:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    return RankContext(rank, world_size, local_rank, device, backend)


def make_dataset(samples: int, input_dim: int, seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(samples, input_dim, generator=generator)
    separating_vector = torch.randn(input_dim, generator=generator)
    scores = features @ separating_vector
    labels = (scores > 0).float()
    return TensorDataset(features, labels)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _all_reduce(value: float, device: torch.device, op) -> float:
    if not dist.is_available() or not dist.is_initialized():
        return value
    # Reductions ride on CPU tensors under gloo regardless of the compute device.
    reduce_device = device if device.type == "cuda" else torch.device("cpu")
    tensor = torch.tensor(value, dtype=torch.float64, device=reduce_device)
    dist.all_reduce(tensor, op=op)
    return float(tensor.item())


def reduce_max(value: float, device: torch.device) -> float:
    return _all_reduce(value, device, dist.ReduceOp.MAX)


def reduce_sum(value: float, device: torch.device) -> float:
    return _all_reduce(value, device, dist.ReduceOp.SUM)


def train(args: argparse.Namespace) -> dict[str, Any] | None:
    ctx = distributed_setup(args.device)
    if args.strategy == "auto":
        args.strategy = "ddp" if ctx.world_size > 1 else "single"
    seed_everything(args.seed)

    model = strategies.build_model(args).to(ctx.device)
    # Captured before wrapping: the full logical model, independent of sharding.
    params_total = sum(p.numel() for p in model.parameters())
    loss_fn = nn.BCEWithLogitsLoss()

    runtime = strategies.build_runtime(args.strategy, model, ctx, args, loss_fn)

    dataset = make_dataset(args.samples, args.input_dim, args.seed + 1)
    sampler: DistributedSampler | None = None
    if runtime.shards_data and ctx.world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=ctx.world_size,
            rank=ctx.rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        # Model-parallel ranks must see identical batches; the shared seed makes
        # the shuffled order match across processes.
        shuffle=sampler is None,
        drop_last=True,
        num_workers=0,
        pin_memory=ctx.device.type == "cuda",
    )

    # A short warmup removes first-use costs from the scaling measurement.
    warmup_iterator = iter(loader)
    for _ in range(min(args.warmup_steps, len(loader))):
        features, labels = next(warmup_iterator)
        runtime.step(features.to(ctx.device), labels.to(ctx.device))
    synchronize(ctx.device)

    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)

    synchronize(ctx.device)
    start = time.perf_counter()
    total_loss = 0.0
    loss_steps = 0
    local_samples = 0
    steps = 0

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch + 1)
        for features, labels in loader:
            features, labels = features.to(ctx.device), labels.to(ctx.device)
            loss = runtime.step(features, labels)
            if loss is not None:
                total_loss += loss
                loss_steps += 1
            local_samples += int(features.shape[0])
            steps += 1

    synchronize(ctx.device)
    elapsed = reduce_max(time.perf_counter() - start, ctx.device)

    if runtime.shards_data:
        # Data parallel: each rank consumed a distinct slice, so sum them.
        total_samples = int(reduce_sum(local_samples, ctx.device))
        global_batch_size = args.batch_size * ctx.world_size
    else:
        # Model parallel: every rank saw the same batch. Counting it once is the
        # difference between a real number and a world_size-times inflated one.
        total_samples = int(reduce_max(local_samples, ctx.device))
        global_batch_size = args.batch_size

    # Only ranks that own a loss contribute; with pipelining that is the last stage.
    summed_loss = reduce_sum(total_loss, ctx.device)
    counted_steps = reduce_sum(loss_steps, ctx.device)
    average_loss = summed_loss / max(counted_steps, 1)

    peak_memory_mb = 0.0
    if ctx.device.type == "cuda":
        peak_memory_mb = reduce_max(
            torch.cuda.max_memory_allocated(ctx.device) / (1024 * 1024), ctx.device
        )
    # Host RSS is the only memory signal available on CPU, where the CUDA
    # allocator stats are always zero.
    peak_rss_mb = reduce_max(strategies.peak_rss_bytes() / (1024 * 1024), ctx.device)
    param_mb_local = reduce_max(
        strategies.local_param_bytes(runtime.module) / (1024 * 1024), ctx.device
    )
    optim_mb_local = reduce_max(
        strategies.local_optimizer_state_bytes(runtime.optimizer) / (1024 * 1024), ctx.device
    )

    summary: dict[str, Any] = {
        "run_name": args.run_name or f"{args.strategy}_ws{ctx.world_size}",
        "strategy": args.strategy,
        "world_size": ctx.world_size,
        "backend": ctx.backend if ctx.world_size > 1 else "none",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "device": str(ctx.device),
        "model_size": args.model_size,
        "params_total_m": round(params_total / 1e6, 4),
        "epochs": args.epochs,
        "samples_requested": args.samples,
        "samples_processed": total_samples,
        "shards_data": runtime.shards_data,
        "batch_size_per_rank": args.batch_size,
        "global_batch_size": global_batch_size,
        "steps_per_rank": steps,
        "wall_time_s": round(elapsed, 6),
        "throughput_samples_per_s": round(total_samples / max(elapsed, 1e-9), 3),
        "average_loss": round(average_loss, 6),
        "param_mb_local_max_rank": round(param_mb_local, 3),
        "optimizer_state_mb_local_max_rank": round(optim_mb_local, 3),
        "peak_rss_mb_max_rank": round(peak_rss_mb, 3),
        "peak_memory_mb_max_rank": round(peak_memory_mb, 3),
    }
    summary.update(runtime.notes)

    if ctx.rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"{summary['run_name']}.json"
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    return summary if ctx.rank == 0 else None


def main() -> None:
    args = parse_args()
    try:
        train(args)
    except UnsupportedStrategy as error:
        # Not a crash: this configuration cannot run on this hardware. The runner
        # records it as skipped so the comparison table stays honest.
        print(f"UNSUPPORTED: {error}")
        raise SystemExit(UNSUPPORTED_EXIT_CODE)


if __name__ == "__main__":
    main()
