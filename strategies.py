"""Parallelism strategies under test, behind one interface.

Each strategy answers three questions the harness needs:

1. How is the model wrapped or split across ranks?
2. Does each rank see a *different* slice of the batch (data parallel) or the
   *same* batch (model parallel)? This changes how samples are counted.
3. How much parameter and optimizer state does one rank actually hold? That is
   the number ZeRO, FSDP, and TP exist to reduce, so it is measured rather than
   assumed.
"""

from __future__ import annotations

import resource
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist
from torch import nn


# Strategies where each rank consumes a distinct slice of the batch. The rest
# replicate the batch and shard the model instead, which changes both how samples
# are counted and how a fixed global batch is divided.
DATA_PARALLEL = {"single", "ddp", "dp", "zero1", "fsdp"}


def per_rank_batch(strategy: str, global_batch: int, world_size: int) -> int:
    """Split a fixed global batch across ranks, or replicate it for model parallel."""
    if strategy in DATA_PARALLEL:
        return global_batch // world_size
    return global_batch


class UnsupportedStrategy(RuntimeError):
    """Raised when a strategy cannot run on the current hardware."""


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

MODEL_PRESETS: dict[str, dict[str, int]] = {
    # ~0.5M params. Fast smoke tests; too small for sharding to pay off.
    "small": {"hidden_dim": 256, "num_blocks": 2, "ffn_mult": 2},
    # ~12.6M params. Default for strategy comparison: big enough that per-rank
    # parameter and optimizer state are worth sharding, small enough for a laptop.
    "large": {"hidden_dim": 512, "num_blocks": 6, "ffn_mult": 4},
    # ~67M params. For a real multi-GPU box.
    "xl": {"hidden_dim": 1024, "num_blocks": 8, "ffn_mult": 4},
}


class Block(nn.Module):
    """A residual FFN block: the standard unit tensor parallelism shards."""

    def __init__(self, hidden_dim: int, ffn_mult: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * ffn_mult)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim * ffn_mult, hidden_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.fc2(self.act(self.fc1(features)))


class Head(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features).squeeze(-1)


class BenchmarkMLP(nn.Module):
    """Held in an nn.Sequential so pipeline parallelism can slice it by layer."""

    def __init__(self, input_dim: int, hidden_dim: int, num_blocks: int, ffn_mult: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            *[Block(hidden_dim, ffn_mult) for _ in range(num_blocks)],
            Head(hidden_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def build_model(args: Any) -> BenchmarkMLP:
    preset = MODEL_PRESETS[args.model_size]
    return BenchmarkMLP(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim or preset["hidden_dim"],
        num_blocks=args.num_blocks or preset["num_blocks"],
        ffn_mult=args.ffn_mult or preset["ffn_mult"],
    )


# --------------------------------------------------------------------------
# Memory accounting
# --------------------------------------------------------------------------


def _local_bytes(tensor: torch.Tensor) -> int:
    """Bytes this rank physically holds, unwrapping DTensor shards (TP/FSDP2)."""
    local = tensor
    if hasattr(tensor, "to_local"):
        try:
            local = tensor.to_local()
        except Exception:  # pragma: no cover - defensive
            local = tensor
    return local.numel() * local.element_size()


def local_param_bytes(module: nn.Module) -> int:
    return sum(_local_bytes(p) for p in module.parameters())


def local_optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Optimizer state held by this rank. ZeRO keeps it on a wrapped local optim."""
    candidates = [optimizer]
    inner = getattr(optimizer, "optim", None)
    if inner is not None:
        candidates.append(inner)

    total = 0
    for candidate in candidates:
        state = getattr(candidate, "state", None) or {}
        for entry in state.values():
            if not isinstance(entry, dict):
                continue
            for value in entry.values():
                if torch.is_tensor(value):
                    total += _local_bytes(value)
        if total:
            break
    return total


def peak_rss_bytes() -> int:
    """Peak resident set size for this process. macOS reports bytes, Linux KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


# --------------------------------------------------------------------------
# Strategy runtime
# --------------------------------------------------------------------------


@dataclass
class Runtime:
    """What train.py needs to run one step, regardless of strategy."""

    module: nn.Module
    optimizer: torch.optim.Optimizer
    step: Callable[[torch.Tensor, torch.Tensor], float | None]
    # True  -> each rank gets a distinct data slice; samples summed across ranks.
    # False -> every rank sees the same batch; samples counted once.
    shards_data: bool
    # Only the last pipeline stage produces a loss; other ranks return None.
    produces_loss: bool = True
    notes: dict[str, Any] = field(default_factory=dict)


def _plain_step(
    module: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> Callable[[torch.Tensor, torch.Tensor], float]:
    def step(features: torch.Tensor, labels: torch.Tensor) -> float:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(module(features), labels)
        loss.backward()
        optimizer.step()
        return float(loss.detach().item())

    return step


def _adamw(params: Any, args: Any) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=args.learning_rate)


def _mesh(device: torch.device, world_size: int):
    from torch.distributed.device_mesh import init_device_mesh

    return init_device_mesh(device.type, (world_size,))


def build_single(model, ctx, args, loss_fn) -> Runtime:
    if ctx.world_size > 1:
        raise UnsupportedStrategy(
            "strategy 'single' is the one-process baseline; use --world-sizes 1"
        )
    optimizer = _adamw(model.parameters(), args)
    return Runtime(model, optimizer, _plain_step(model, optimizer, loss_fn), shards_data=True)


def build_ddp(model, ctx, args, loss_fn) -> Runtime:
    from torch.nn.parallel import DistributedDataParallel as DDP

    # device_ids must name THIS rank's GPU, not GPU 0, or every rank binds to one device.
    device_ids = [ctx.local_rank] if ctx.device.type == "cuda" else None
    module = DDP(model, device_ids=device_ids)
    optimizer = _adamw(module.parameters(), args)
    return Runtime(module, optimizer, _plain_step(module, optimizer, loss_fn), shards_data=True)


def build_dp(model, ctx, args, loss_fn) -> Runtime:
    """Legacy single-process, multi-thread DataParallel. Needs >=2 CUDA devices."""
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible < 2:
        raise UnsupportedStrategy(
            f"DataParallel needs >=2 CUDA devices, found {visible}. On CPU it builds "
            "but device_ids is empty, so it would silently parallelize nothing."
        )
    if ctx.world_size > 1:
        raise UnsupportedStrategy(
            "DataParallel is single-process by design; run it with --world-sizes 1"
        )
    module = nn.DataParallel(model)
    optimizer = _adamw(module.parameters(), args)
    return Runtime(
        module,
        optimizer,
        _plain_step(module, optimizer, loss_fn),
        shards_data=True,
        notes={"dp_devices": visible},
    )


def build_zero1(model, ctx, args, loss_fn) -> Runtime:
    """ZeRO stage 1: replicated params/grads, optimizer state sharded across ranks."""
    from torch.distributed.optim import ZeroRedundancyOptimizer
    from torch.nn.parallel import DistributedDataParallel as DDP

    device_ids = [ctx.local_rank] if ctx.device.type == "cuda" else None
    module = DDP(model, device_ids=device_ids)
    optimizer = ZeroRedundancyOptimizer(
        module.parameters(),
        optimizer_class=torch.optim.AdamW,
        lr=args.learning_rate,
    )
    return Runtime(module, optimizer, _plain_step(module, optimizer, loss_fn), shards_data=True)


def build_fsdp(model, ctx, args, loss_fn) -> Runtime:
    """ZeRO stage 3 via FSDP2: params, grads, and optimizer state all sharded."""
    from torch.distributed.fsdp import fully_shard

    mesh = _mesh(ctx.device, ctx.world_size)
    # Shard each block separately so parameters are gathered per-block rather than
    # all at once -- this is what makes FSDP's memory ceiling lower than ZeRO-1's.
    for layer in model.layers:
        if isinstance(layer, Block):
            fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    # Optimizer must be built AFTER sharding: parameters are DTensors by now.
    optimizer = _adamw(model.parameters(), args)
    return Runtime(model, optimizer, _plain_step(model, optimizer, loss_fn), shards_data=True)


def build_tp(model, ctx, args, loss_fn) -> Runtime:
    """Tensor parallelism: each block's FFN is split across ranks, batch replicated."""
    from torch.distributed.tensor.parallel import (
        ColwiseParallel,
        RowwiseParallel,
        parallelize_module,
    )

    mesh = _mesh(ctx.device, ctx.world_size)
    plan: dict[str, Any] = {}
    for index, layer in enumerate(model.layers):
        if isinstance(layer, Block):
            # Colwise shards fc1's output dim; rowwise shards fc2's input dim and
            # all-reduces back to replicated, so the residual add stays valid.
            plan[f"layers.{index}.fc1"] = ColwiseParallel()
            plan[f"layers.{index}.fc2"] = RowwiseParallel()
    if not plan:
        raise UnsupportedStrategy("tensor parallelism needs at least one Block to shard")
    module = parallelize_module(model, mesh, plan)
    optimizer = _adamw(module.parameters(), args)
    return Runtime(
        module,
        optimizer,
        _plain_step(module, optimizer, loss_fn),
        # Every rank runs the same batch through its shard of the weights.
        shards_data=False,
        notes={"tp_sharded_blocks": len(plan) // 2},
    )


def build_pp(model, ctx, args, loss_fn) -> Runtime:
    """Pipeline parallelism: contiguous layer groups per rank, microbatched."""
    from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

    layers = list(model.layers)
    if ctx.world_size > len(layers):
        raise UnsupportedStrategy(
            f"pipeline parallelism needs <= one stage per layer: world_size="
            f"{ctx.world_size} but the model has {len(layers)} layers"
        )
    microbatches = args.pp_microbatches or ctx.world_size
    if args.batch_size % microbatches != 0:
        raise UnsupportedStrategy(
            f"--batch-size {args.batch_size} must divide evenly into {microbatches} "
            "microbatches; pass --pp-microbatches"
        )

    # Contiguous split, remainder spread over the earliest stages.
    per_stage, extra = divmod(len(layers), ctx.world_size)
    bounds, cursor = [], 0
    for index in range(ctx.world_size):
        width = per_stage + (1 if index < extra else 0)
        bounds.append((cursor, cursor + width))
        cursor += width
    start, end = bounds[ctx.rank]
    submodule = nn.Sequential(*layers[start:end]).to(ctx.device)

    stage = PipelineStage(submodule, ctx.rank, ctx.world_size, ctx.device)
    schedule = ScheduleGPipe(stage, n_microbatches=microbatches, loss_fn=loss_fn)
    optimizer = _adamw(submodule.parameters(), args)
    is_last = ctx.rank == ctx.world_size - 1

    def step(features: torch.Tensor, labels: torch.Tensor) -> float | None:
        optimizer.zero_grad(set_to_none=True)
        if ctx.rank == 0:
            schedule.step(features)
            result = None
        elif is_last:
            losses: list[torch.Tensor] = []
            schedule.step(target=labels, losses=losses)
            result = float(torch.stack(losses).mean().item()) if losses else None
        else:
            schedule.step()
            result = None
        optimizer.step()
        return result

    return Runtime(
        submodule,
        optimizer,
        step,
        # One batch traverses the whole pipeline; it is not split across ranks.
        shards_data=False,
        produces_loss=is_last,
        notes={"pp_stage_layers": end - start, "pp_microbatches": microbatches},
    )


BUILDERS: dict[str, Callable[..., Runtime]] = {
    "single": build_single,
    "ddp": build_ddp,
    "dp": build_dp,
    "zero1": build_zero1,
    "fsdp": build_fsdp,
    "tp": build_tp,
    "pp": build_pp,
}

STRATEGY_HELP = {
    "single": "one process, no parallelism (baseline)",
    "ddp": "DistributedDataParallel: replicated model, sharded data",
    "dp": "nn.DataParallel: legacy single-process multi-GPU (CUDA only)",
    "zero1": "ZeRO-1: DDP plus sharded optimizer state",
    "fsdp": "ZeRO-3 / FSDP2: sharded params, grads, and optimizer state",
    "tp": "tensor parallel: FFN weights split across ranks, batch replicated",
    "pp": "pipeline parallel: layer groups per rank, GPipe schedule",
}


def build_runtime(strategy: str, model, ctx, args, loss_fn) -> Runtime:
    if strategy not in BUILDERS:
        raise UnsupportedStrategy(f"unknown strategy {strategy!r}")
    if strategy != "single" and strategy != "dp" and ctx.world_size == 1:
        raise UnsupportedStrategy(
            f"strategy {strategy!r} needs world_size > 1; use 'single' for the baseline"
        )
    return BUILDERS[strategy](model, ctx, args, loss_fn)
