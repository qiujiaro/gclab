# Module 3 CUDA Measurement Experiment Design

This experiment establishes reproducible CUDA measurements for memory copies, GPU peer transfers,
and copy/compute overlap. Each configuration is measured at least three times and summarized using
its median result. Regression comparison starts only after a later run is collected independently.

## Questions and variables

The experiment answers three questions:

1. How do transfer size, direction, and pinned memory affect copy latency and bandwidth?
2. How much does direct P2P improve GPU-to-GPU transfer performance, and does bidirectional traffic
   scale?
3. How do stream ordering and event dependencies affect copy/compute overlap?

| Benchmark | Independent variables | Primary dependent variable |
|---|---|---|
| `memcpy_bw` | Bytes, H2D/D2H/D2D, pageable/pinned | Average copy latency |
| `p2p_bw` | Bytes, peer state, direction, uni/bidirectional | Average transfer latency |
| `stream_overlap` | Serial, independent, event-dependent, legacy default | Copy/compute makespan |

Bandwidth is derived from elapsed time:

```text
unidirectional_GBps = bytes / (latency_us * 1000)
bidirectional_GBps  = 2 * bytes / (latency_us * 1000)
```

For `stream_overlap`, bandwidth is effective throughput over the entire copy/compute graph, not pure
PCIe bandwidth.

## Controlled conditions

Baseline and current runs must use the same:

- GPU model, device pair, topology, driver, and CUDA version;
- build type, CUDA architecture, and benchmark commit;
- message sizes, iterations, warmup, streams, and transfer directions;
- overlap copy size, kernel implementation, and kernel iterations;
- GPU power policy, thermal state, CPU NUMA placement, and competing workload as far as practical.

The current CSV schema does not record warmup, kernel iterations, Git commit, build type, or topology.
Save the benchmark commands, `nvidia-smi`, `nvidia-smi topo -m`, and `git rev-parse HEAD` beside every
run.

## Measurement matrix

| Benchmark | Standard matrix |
|---|---|
| `memcpy_bw` | 1 KiB to 1 GiB; H2D, D2H, D2D; pageable and pinned host memory |
| `p2p_bw` | 1 byte to 1 GiB; GPU 0→1 and 1→0; peer access off/on; uni/bidirectional |
| `stream_overlap` | 64 MiB; 1,000 kernel iterations; four execution cases |

Use 5 warmup and 50 measured iterations for memcpy and P2P. Use 3 warmup and 20 measured iterations
for stream overlap. Run every benchmark three times. All built-in data validation must pass before a
result is accepted.

P2P uses separate send and receive buffers for each direction. Run peer-enabled cases only when both
directed capabilities are available.

## Collection

```bash
mkdir -p results/m3/runs/current/raw

for run in 1 2 3; do
  build-cuda-gpu/bench/cuda/memcpy_bw \
    --device 0 --min-bytes 1024 --max-bytes 1073741824 \
    --iters 50 --warmup 5 \
    > "results/m3/runs/current/raw/memcpy_gpu0_run${run}.csv"

  build-cuda-gpu/bench/cuda/p2p_bw \
    --src 0 --dst 1 --min-bytes 1 --max-bytes 1073741824 \
    --iters 50 --warmup 5 --peer-access both --bidirectional \
    > "results/m3/runs/current/raw/p2p_0_1_run${run}.csv"

  build-cuda-gpu/bench/cuda/stream_overlap \
    --device 0 --bytes 67108864 --iters 20 --warmup 3 \
    --kernel-iters 1000 --case all \
    > "results/m3/runs/current/raw/stream_overlap_gpu0_run${run}.csv"
done
```

Use `--peer-access off` when the selected pair lacks bidirectional peer capability.

## Baseline comparison

Keep an accepted baseline immutable and store new measurements separately:

```text
results/m3/
├── baseline/l40s_cuda12.9/raw/
└── runs/current/
    ├── raw/
    └── analysis/
```

Compare them with:

```bash
conda run -n dsci552 python analysis/analyze_m3.py \
  --baseline results/m3/baseline/l40s_cuda12.9/raw \
  --current results/m3/runs/current/raw \
  --output results/m3/runs/current/analysis \
  --plots \
  --fail-on-regression
```

The analyzer groups identical configurations and reports median latency, median bandwidth, min/max,
and relative range.

| Status | Default rule |
|---|---|
| PASS | Regression at most 5% |
| WARN | Regression greater than 5% and at most 10% |
| FAIL | Regression greater than 10% |
| INVALID | Fewer than 3 samples, variation over 10%, or different GPU models |
| NEW | Configuration only in current |
| MISSING | Configuration only in baseline |

A latency increase or bandwidth decrease is a regression. Update the baseline only after the new
result passes correctness checks and its performance change is understood and accepted.

## Profiler check

Profiler runs are additional diagnostics and must not replace or be mixed with the formal CSV runs.
Collect one Nsight Systems trace for stream overlap:

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --force-overwrite=true \
  --output=results/m3/runs/current/stream_overlap \
  build-cuda-gpu/bench/cuda/stream_overlap \
    --device 0 --bytes 67108864 --iters 5 --warmup 1 \
    --kernel-iters 1000 --case all
```

Confirm copy/kernel concurrency in the independent case and synchronization in the dependent cases.
Use Nsight Compute only when the compute kernel needs further diagnosis.

## Completion criteria

M3 is complete when it has three validated runs per benchmark, enough environment metadata to
identify the GPU/driver/CUDA combination, summary plots, and a profiler artifact supporting the
benchmark interpretation. A baseline/current regression decision requires an independently
collected second dataset and belongs to the M6 regression workflow; comparing a dataset with itself
is only an analysis-pipeline check.
