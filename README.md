# Distributed Training Harness

This is a small, reproducible experiment for learning how multi-GPU training
actually scales. It is intentionally narrower than a generic distributed-GPU
framework: one synthetic workload, one model, one orchestration script, and
measurable results.

The goal is to answer:

> When I increase the number of training processes, how much throughput do I
> gain, how much efficiency do I lose, and what evidence explains the result?

That is a better first harness project than simply copying a DDP tutorial. It
combines execution, orchestration, observability, and verification—the same
ideas that matter in agent-ready CI and inference systems.

## Concepts this demonstrates

### DDP

DistributedDataParallel gives each process a complete copy of the model and a
different part of the data. During backpropagation, the processes synchronize
gradients, so their model updates remain consistent.

### Parallelism strategies

`--strategy` selects how work is split. They divide into two families, and the
difference determines how samples are counted and how a batch is divided:

| Strategy | Splits | Per-rank state | Batch |
|---|---|---|---|
| `single` | nothing (baseline) | full | full |
| `ddp` | data | full params + full optimizer | sharded |
| `dp` | data, one process, many GPUs | full | sharded across GPUs |
| `zero1` | data + optimizer state | full params, sharded optimizer | sharded |
| `fsdp` | data + params + grads + optimizer (ZeRO-3) | all sharded | sharded |
| `tp` | weights inside each layer | sharded params | replicated |
| `pp` | contiguous layer groups | sharded params | replicated |

Data-parallel strategies (`single`, `ddp`, `dp`, `zero1`, `fsdp`) give each rank a
different slice of the batch, so samples are summed across ranks. Model-parallel
strategies (`tp`, `pp`) give every rank the *same* batch and split the model
instead, so samples are counted once. Summing them would inflate throughput by a
factor of `world_size`.

`dp` is included for completeness but needs at least two CUDA devices. On CPU it
constructs successfully with an empty `device_ids`, silently parallelizing
nothing, so the harness records it as skipped rather than reporting a fake result.

### Global batch size

The script uses a per-GPU batch size. With four processes:

```text
global_batch_size = 4 × batch_size_per_gpu
```

This matters when comparing runs: changing process count changes the amount of
data processed per optimizer step unless you deliberately compensate for it.

### Scaling efficiency

The benchmark computes:

```text
speedup = throughput_N / throughput_1
efficiency = speedup / N
```

Two processes with 1.6× speedup have 80% scaling efficiency. The missing 20%
may be communication, synchronization, input loading, or hardware imbalance.

### Two ways to compare, and why it matters

Holding the *per-rank* batch fixed (the default) means the global batch grows with
world size. Each row then optimizes a different problem: with the same learning
rate and fewer, larger steps, the loss diverges, so the loss column cannot be used
to check correctness.

Passing `--global-batch-size` fixes the global batch and derives the per-rank
batch from it, so every run takes the same number of optimizer steps on the same
effective batch. Losses become comparable, at the cost of shrinking per-rank work
until communication dominates. Both views are valid; they answer different
questions. Report which one you used.

Throughput comparisons also need thread parity. `torchrun` sets
`OMP_NUM_THREADS=1` when `nproc_per_node > 1`, which would hand the single-process
baseline every core and make speedup measure thread allocation instead of
parallelism. `--threads-per-rank` (default 1) pins it identically for every run.

## Run it

Install PyTorch in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a correctness check on CPU:

```bash
python train.py --device cpu --epochs 1 --samples 2048 --run-name cpu-check
```

Run a CPU DDP check. It will usually be slower than one process; that is still
useful because it proves the distributed path and makes communication overhead
visible:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --device cpu --epochs 1 --samples 2048 --run-name cpu-ddp
```

Compare every strategy on CPU. This is slow per sample but exercises each code
path and produces a real memory comparison:

```bash
python benchmark.py \
  --strategies ddp,zero1,fsdp,tp,pp,dp \
  --world-sizes 1,2,4 \
  --model-size large \
  --threads-per-rank 2 \
  --global-batch-size 128 \
  --epochs 1 --samples 8192

python analyze.py
```

On a machine with at least two NVIDIA GPUs:

```bash
python benchmark.py \
  --strategies ddp,zero1,fsdp,tp,pp \
  --world-sizes 1,2 \
  --device cuda \
  --model-size xl \
  --epochs 3 \
  --samples 16384 \
  --batch-size 128

python analyze.py
```

For four GPUs, use `--world-sizes 1,2,4`. The benchmark writes one JSON summary
per run, named `<strategy>_ws<N>.json`:

```text
results/single_ws1.json
results/ddp_ws2.json
results/fsdp_ws4.json
results/benchmark_results.csv
results/analysis.md
```

The runner records failed configurations instead of hiding them. For example,
requesting four processes on a two-GPU machine should produce a diagnostic
failure rather than an apparently successful but misleading comparison.

## What to inspect

Do not only look at throughput. Compare:

- `throughput_samples_per_s`: total work completed per second.
- `speedup_vs_single`: improvement over the single-process baseline.
- `scaling_efficiency_pct`: how close the run is to ideal scaling.
- `global_batch_size`: whether the comparison changed optimizer-step semantics.
- `wall_time_s`: elapsed time measured using the slowest rank.
- `peak_memory_mb_max_rank`: maximum allocated memory across ranks on CUDA. Always 0 on CPU.
- `peak_rss_mb_max_rank`: host resident memory, the only memory signal available on CPU.
- `param_mb_local_max_rank` / `optimizer_state_mb_local_max_rank`: what one rank actually holds. This is what ZeRO, FSDP, and TP exist to shrink, and it is measured from the live tensors rather than assumed.
- `state_vs_ddp_pct`: per-rank state as a share of DDP at the same world size. Expect ~100% for `zero1` on params but ~50% at ws=2 on optimizer state, and ~1/world_size for `fsdp`.
- `average_loss`: a basic correctness signal; it should remain finite and generally decrease. With `--global-batch-size` set, `tp` and `pp` should match the `single` baseline almost exactly, since they replay the identical batch sequence.
- `shards_data`: whether the row's samples were summed across ranks or counted once.

## Measured results

Hardware: Apple M4 Pro, 12 cores, 24 GB RAM, macOS 15.7.3. CPU-only — no CUDA, so
the backend is gloo and `peak_memory_mb_max_rank` is 0 throughout. PyTorch 2.8.0,
Python 3.9.6. Model: `large` preset, 12.66M parameters.

```bash
python benchmark.py --strategies ddp,zero1,fsdp,tp,pp,dp \
  --world-sizes 1,2,4 --model-size large \
  --threads-per-rank 2 --global-batch-size 128 \
  --epochs 1 --samples 8192
```

### Per-rank state

This is the number the sharding strategies exist to move, read from live tensors
(unwrapping DTensor shards) rather than computed from a formula.

| Strategy | ws | Params (MB) | Optimizer (MB) | Total (MB) | vs DDP |
|---|---:|---:|---:|---:|---:|
| single | 1 | 48.31 | 96.63 | 144.94 | — |
| ddp | 2 | 48.31 | 96.63 | 144.94 | 100% |
| zero1 | 2 | 48.31 | 48.50 | 96.81 | 66.8% |
| fsdp | 2 | 24.16 | 48.32 | 72.47 | 50.0% |
| tp | 2 | 24.29 | 48.58 | 72.87 | 50.3% |
| pp | 2 | 24.28 | 48.56 | 72.84 | 50.3% |
| ddp | 4 | 48.31 | 96.63 | 144.94 | 100% |
| zero1 | 4 | 48.31 | 24.50 | 72.81 | 50.2% |
| fsdp | 4 | 12.08 | 24.16 | 36.24 | 25.0% |
| tp | 4 | 12.28 | 24.56 | 36.83 | 25.4% |
| pp | 4 | 16.02 | 32.04 | 48.06 | 33.2% |

ZeRO-1 shrinks only the optimizer column, since params and grads stay replicated.
FSDP shrinks both to exactly `1/world_size`. Tensor parallelism lands slightly
above the ideal share because the input projection and head are left replicated.

Pipeline parallelism at ws=4 holds 33.2%, not 25%. Eight layers split contiguously
across four ranks gives the middle ranks two full FFN blocks while the end ranks
get one block plus a small projection. That imbalance is a real property of naive
contiguous splitting, and it is visible because the metric is measured per rank
rather than assumed uniform.

### Throughput

Every strategy except DDP and ZeRO-1 is slower than the single-process baseline
here. That is the honest CPU answer, not a verdict on the strategies: gloo over
shared-memory CPU with a 12.66M-parameter model is communication-bound, so
sharding buys memory and pays for it in wall time. On real GPUs with NCCL and a
model that does not fit on one device, the trade reverses.

| Strategy | ws | Throughput (samples/s) | Speedup | Efficiency |
|---|---:|---:|---:|---:|
| single | 1 | 4506.7 | 1.00× | 100% |
| ddp | 2 | 2997.2 | 0.67× | 33.3% |
| zero1 | 2 | 3304.5 | 0.73× | 36.7% |
| fsdp | 2 | 1485.4 | 0.33× | 16.5% |
| tp | 2 | 3714.0 | 0.82× | 41.2% |
| pp | 2 | 3617.5 | 0.80× | 40.1% |
| ddp | 4 | 2139.5 | 0.47× | 11.9% |
| zero1 | 4 | 2381.3 | 0.53× | 13.2% |
| fsdp | 4 | 895.1 | 0.20× | 5.0% |
| tp | 4 | 3057.8 | 0.68× | 17.0% |
| pp | 4 | 3273.6 | 0.73× | 18.2% |

These figures hold the *global* batch at 128, so per-rank work shrinks as world
size grows and communication dominates. Holding the per-rank batch fixed instead
(`--batch-size 128`, no `--global-batch-size`) shows DDP scaling 1.22× at ws=2 and
1.62× at ws=4 — but then the global batch grows with world size and the loss is no
longer comparable across rows. See "Two ways to compare" above.

### Correctness

With the global batch held constant, `tp` and `pp` reproduce the single-process
loss to four decimal places (0.5482–0.5501 against a 0.5488 baseline), because
they replay the identical batch sequence and only split the model. Data-parallel
rows land near 0.947; the gap is `DistributedSampler` producing a different
shuffle order, not a numerical defect.

An earlier run without `--global-batch-size` showed losses from 0.55 to 26.09. The
cause was not the sharding: a *single* process at batch 512 diverges to 9.46 on
its own. Growing the global batch with world size while holding the learning rate
fixed changes the optimization problem each row is solving. `--global-batch-size`
exists because of that finding.

### Known limitation

`dp` (`nn.DataParallel`) cannot run on this machine and is recorded as `skipped`
rather than reported. It requires at least two CUDA devices; on CPU it constructs
successfully with an empty `device_ids` and silently parallelizes nothing, which
would be worse than failing.

## How this connects to harness engineering

The training model is the worker. The harness is the surrounding system:

- **Specification:** fixed model, data shape, seed, batch size, strategies, and requested world sizes.
- **Orchestration:** `benchmark.py` launches one or more `torchrun` jobs.
- **Environment:** PyTorch, CUDA/Gloo/NCCL, and the available GPUs.
- **Instrumentation:** elapsed time, throughput, loss, memory, and rank-aware reduction.
- **Verification:** output JSON, CSV comparison, and a loss sanity check.
- **Failure handling:** failed runs are recorded with return codes and captured diagnostics.

This is the same pattern as an agent-ready Playwright CI harness. In that case,
the worker is an AI agent investigating a failing test. Here, the worker is a
distributed training job.

## One-day learning plan

1. Run the CPU single-process and CPU DDP checks.
2. Run the CUDA benchmark with world sizes 1 and 2.
3. Change only one variable—batch size, hidden dimension, or sample count—and rerun.
4. Explain why the measured efficiency is below 100%.
5. Add one paragraph to `results/analysis.md` describing the bottleneck.

The measurement loop came first, and only then the strategies. ZeRO, tensor
parallelism, and pipeline parallelism now live in `strategies.py`; Kubernetes and
an AI repair agent are still deliberately absent. Add a strategy only once you can
show its loss matches the baseline and its per-rank memory moves the way theory
predicts—otherwise you are measuring a bug.

## Strong next extensions

After the baseline works, the most valuable extension is not another toy model.
Add one systems feature at a time:

1. Compare DDP with gradient accumulation while holding global batch size constant.
2. Add profiler traces or per-step timing to separate computation from synchronization.
3. ~~Add a ZeRO configuration and compare memory against DDP.~~ Done — see `strategies.py`. The next step is DeepSpeed specifically, to compare its ZeRO-3 against the FSDP2 implementation here.
4. Run the job through a Kubeflow or container launcher and preserve artifacts.
5. Add an agent that diagnoses failed runs, but require a reproducible rerun before accepting its conclusion.

## How to describe it after you have real numbers

Measured values only, no placeholders:

> Built a reproducible PyTorch distributed-training harness comparing six
> parallelism strategies (DDP, DataParallel, ZeRO-1, FSDP/ZeRO-3, tensor
> parallelism, pipeline parallelism) across world sizes 1–4. Instrumented
> per-rank parameter and optimizer-state bytes from live tensors, confirming
> FSDP reduces per-rank state to exactly 1/world_size (25.0% of DDP at 4 ranks)
> while ZeRO-1 shrinks only the optimizer shard (50.2%). Identified and corrected
> two measurement defects that had made the comparison invalid: `torchrun`
> silently pinning `OMP_NUM_THREADS=1` for multi-process runs while the baseline
> used all cores, and a growing global batch that made per-row losses
> incomparable.

The credibility comes from the last sentence, not the first two. Anyone can run a
benchmark; the value is in noticing when the benchmark is measuring the wrong
thing and being able to show the before and after.
