# gclab: GPU Collective Communication & Performance Lab

A hands-on systems project for learning how GPU collective communication works, from α-β cost models
and hand-written ring/tree collectives up to NCCL internals and PyTorch DDP, with reproducible
benchmarks and failure-injection experiments.

A proposed extension track (M7-TP, M10, M11) builds on those primitives to show how communication
cost drives model-level decisions: Transformer tensor parallelism, communication-aware automatic
sharding of `torch.export` graphs, and a small tensor-parallel decoder for inference profiling. See
[docs/EXTENSION_PLAN.md](docs/EXTENSION_PLAN.md).

Development is **CPU-first**: algorithms, schedulers, harnesses and analysis are built and tested on a
laptop. Rented GPUs (2×L40S PCIe, optionally 2×H100 NVLink) are used only in short sessions that run
prepared scripts. Every result is labelled `SIMULATED` (discrete-event model), `ESTIMATED` (analytic
planner prediction, M10–M11) or `MEASURED` (hardware).

## Status

| Module | Topic | State |
|---|---|---|
| M1 | Rank runtime, Transport, α-β model, Broadcast/Reduce | complete |
| M2 | Ring/Tree AllReduce, AllGather, ReduceScatter, chunk pipelining, topology simulation, algbw/busbw | complete |
| M3 | CUDA fundamentals: memory transfers, P2P, streams/events, topology probing | complete; validated on 2×L40S |
| M4 | CUDA P2P transport, reduction kernel, ring AllReduce, NCCL comparison | scaffolded |
| M5 | NCCL internals: initialization, topology, channels, algorithms/protocols, transports | planned |
| M6 | Benchmark framework: NCCL harness, matrix runner, result schema, plots, regression gate | planned |
| M7 | PyTorch distributed: DDP, bucketing, communication hooks, tensor parallelism | in progress; T24 complete |
| M8 | Debugging, reliability, timeouts, and failure injection | planned |
| M9 | Advanced optimization project | planned |
| M7-TP | Transformer tensor parallelism: column/row linear, TP attention/FFN, sequence parallelism, tests vs unsharded reference | proposed |
| M10 | Communication-aware automatic sharding: `torch.export` capture, spec propagation, α-β/compute/memory-ranked strategies, SPMD rewrite | proposed |
| M11 | Distributed Transformer inference: prefill/decode, KV cache, TP=2, attention backends, TTFT/TPOT profiling | proposed |

See [docs/ROADMAP.md](docs/ROADMAP.md) for dependencies, implementation tasks, experiments, and
completion gates for every module.

M3 includes labelled `MEASURED` results from two NVIDIA L40S GPUs. Other GPU
modules do not yet have hardware results.

## Quick start (CPU only)

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench/sim_rooted_bench --ranks 2,4,8 > m1_sim.csv
mkdir -p results/m2
./build/bench/sim_allreduce_bench > results/m2/sim_allreduce.csv
python3 analysis/analyze_m2.py results/m2/sim_allreduce.csv
```

Requirements: C++17 compiler, CMake ≥ 3.20, and Python ≥ 3.10 for analysis. No third-party
dependencies. The proposed PyTorch track (M7, M10, M11) will add exactly one: a pinned `torch` wheel
in a Python 3.12 venv, kept out of the core C++ build.

CUDA M3/M4 compile environment (Apple Silicon builds a Linux x86_64 image):

```bash
./scripts/docker_build_cuda_image.sh
./scripts/docker_compile.sh
```

See [docker/README.md](docker/README.md) for GPU-host execution and version details.

### CUDA fundamentals benchmarks

Configure a native CUDA build with `GCLAB_ENABLE_CUDA=ON`, then run the M3
benchmarks on a Linux host with NVIDIA GPUs:

```bash
cmake -S . -B build-cuda -DGCLAB_ENABLE_CUDA=ON
cmake --build build-cuda -j

./build-cuda/bench/cuda/cuda_device_info
./build-cuda/bench/cuda/memcpy_bw --min-bytes 1024 --max-bytes 1073741824
./build-cuda/bench/cuda/p2p_bw --src 0 --dst 1 --peer-access both
./build-cuda/bench/cuda/stream_overlap --device 0 --case all
```

`p2p_bw` checks directed peer capability, supports peer access on/off runs and
validates transfers in both directions. `stream_overlap` compares four CUDA
execution graphs: one-stream serial execution, independent copy/compute
streams, explicit event dependency, and legacy-default-stream synchronization.
It uses pinned host memory, CUDA event timing, output validation, and NVTX
ranges for Nsight Systems. Benchmark results are emitted as CSV on standard
output; redirect them into `results/` when collecting a GPU session.
The complete protocol is documented in
[Module 3 CUDA Measurement Experiment Design](docs/modules/03-cuda-experiment-design.md).

CUDA binaries can be compiled in Docker on macOS, but CUDA kernels and runtime
validation require a Linux host with a compatible NVIDIA driver.

Compare a stable M3 baseline with a newly collected run using the
dependency-free analysis tool:

```bash
python3 analysis/analyze_m3.py \
  --baseline results/m3/baseline/l40s_cuda12.9/raw \
  --current results/m3/runs/current/raw \
  --output results/m3/runs/current/analysis \
  --plots \
  --fail-on-regression
```

The tool recursively loads measured-result CSVs, groups identical benchmark
configurations, compares median latency and bandwidth, rejects undersampled or
noisy results, and writes baseline/current summaries, `comparison.csv`, a
human-readable `comparison.md`, and three optional PNG comparison plots.
Install plotting support with `python3 -m pip install -r
analysis/requirements.txt`; omit `--plots` for dependency-free operation.
Defaults are three samples, a 5% warning, a 10% failure, and a 10% maximum
run-to-run range. Updating a baseline is an explicit operation after a new
result has been reviewed and accepted.

## Layout

```
include/gclab/   public headers (common/, sim/, cuda/)
src/             implementations
tests/           step-by-step unit tests, dependency-free harness
bench/           benchmark drivers (CSV to stdout)
analysis/        result schema, plots
docs/            roadmap, extension plan, per-module guides
pytorch/         (proposed, M7/M10/M11) gclab_torch: tp/, cost/, autoshard/, infer/
```

## Pinned references

NCCL `v2.32.6-1`, PyTorch `v2.15.0`: see [docs/ROADMAP.md §8](docs/ROADMAP.md).
