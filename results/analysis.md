# Distributed-training benchmark

Source: `results/benchmark_results.csv`

Model: `large` preset, 12.6648M parameters. Device: `cpu`.

## Throughput and scaling

| Strategy | Processes | Throughput (samples/s) | Speedup | Efficiency | Status |
|---|---:|---:|---:|---:|---|
| single | 1 | 4506.657 | 1.0 | 100.0% | success |
| dp | 1 | — | — | — | skipped |
| ddp | 2 | 2997.247 | 0.6651 | 33.25% | success |
| zero1 | 2 | 3304.489 | 0.7332 | 36.66% | success |
| fsdp | 2 | 1485.382 | 0.3296 | 16.48% | success |
| tp | 2 | 3714.01 | 0.8241 | 41.21% | success |
| pp | 2 | 3617.534 | 0.8027 | 40.14% | success |
| ddp | 4 | 2139.536 | 0.4748 | 11.87% | success |
| zero1 | 4 | 2381.28 | 0.5284 | 13.21% | success |
| fsdp | 4 | 895.139 | 0.1986 | 4.97% | success |
| tp | 4 | 3057.77 | 0.6785 | 16.96% | success |
| pp | 4 | 3273.58 | 0.7264 | 18.16% | success |

## Per-rank memory

How much state one rank holds. This is what the sharding strategies exist to reduce.

| Strategy | Processes | Params (MB) | Optimizer state (MB) | Total (MB) | vs DDP | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|
| single | 1 | 48.313 | 96.625 | 144.938 | — | 685.953 |
| ddp | 2 | 48.313 | 96.625 | 144.938 | 100.0% | 824.359 |
| zero1 | 2 | 48.313 | 48.5 | 96.813 | 66.8% | 798.391 |
| fsdp | 2 | 24.157 | 48.315 | 72.472 | 50.0% | 581.609 |
| tp | 2 | 24.289 | 48.578 | 72.867 | 50.27% | 474.031 |
| pp | 2 | 24.281 | 48.563 | 72.844 | 50.26% | 582.578 |
| ddp | 4 | 48.313 | 96.625 | 144.938 | 100.0% | 732.828 |
| zero1 | 4 | 48.313 | 24.5 | 72.813 | 50.24% | 744.094 |
| fsdp | 4 | 12.08 | 24.159 | 36.239 | 25.0% | 547.047 |
| tp | 4 | 12.277 | 24.555 | 36.832 | 25.41% | 381.312 |
| pp | 4 | 16.02 | 32.039 | 48.059 | 33.16% | 471.875 |

## Interpretation

Highest throughput: `single` at world size 1 (4506.657 samples/s).
Smallest per-rank state: `fsdp` at world size 4 (36.239 MB, 25.0% of DDP).
Average loss across strategies spans 0.548237–0.948651 (spread 4.00e-01). A tight spread is the correctness signal that every strategy computed the same thing by a different route.

## What each strategy trades

- **single**: One process. The baseline every speedup is measured against.
- **ddp**: Model replicated on every rank; data sharded. Params and optimizer state are duplicated in full on each rank.
- **dp**: Legacy single-process multi-GPU. Superseded by DDP; needs >=2 CUDA devices.
- **zero1**: DDP plus sharded optimizer state. Params and grads stay replicated, so only the optimizer column should drop.
- **fsdp**: ZeRO-3. Params, grads, and optimizer state are all sharded, so both memory columns drop, paid for with gather/scatter traffic.
- **tp**: Weights split within each layer; every rank sees the same batch. Communicates twice per block, so it is latency-bound on small models.
- **pp**: Contiguous layer groups per rank, run as microbatches. Memory drops roughly linearly, but pipeline bubbles cap the speedup.

## Skipped configurations

- `dp_ws1`: DataParallel needs >=2 CUDA devices, found 0. On CPU it builds but device_ids is empty, so it would silently parallelize nothing.

## What this experiment isolates

- The model, synthetic workload, and seed stay constant across strategies.
- `world_size` changes how many processes participate.
- Data-parallel strategies shard the batch, so `global_batch_size = batch_size x world_size`.
- Tensor and pipeline parallelism replicate the batch instead, so their global batch size stays at the per-rank value and samples are counted once rather than summed.
- Throughput is measured using the slowest rank's elapsed time, so one straggler affects the result.
- A failed configuration is recorded as data rather than silently omitted; an unsupported one is recorded as skipped.
