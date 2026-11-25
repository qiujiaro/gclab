# Module 2: AllReduce Algorithms, Pipelining, and Topology

`P0 · CPU_ONLY · complete`

## Scope

Module 2 adds non-blocking transport requests, Ring ReduceScatter/AllGather/AllReduce,
binomial and double-binary-tree AllReduce, uneven block partitioning, chunking, topology
routes with shared-resource contention, and nccl-tests-compatible `algbw`/`busbw` formulas.

All timing results in this module are `SIMULATED`. They describe the configured alpha-beta
and contention model, not a GPU or interconnect measurement.

## Correctness and timing gate

```bash
cmake -S . -B build-m2
cmake --build build-m2 -j8
ctest --test-dir build-m2 --output-on-failure -L module2
```

The tests cover:

- asynchronous request ownership, one-shot waits, failures, and `wait_all`;
- Ring correctness for non-power-of-two ranks, odd counts, zero counts, Sum/Max, and in-place buffers;
- chunked versus unchunked results and timing under the single-port model;
- binomial and double-binary-tree correctness for ranks 1 through 16;
- PCIe shared-uplink contention versus independent NVLink-mesh routes;
- decimal GB/s and nccl-tests bus-bandwidth correction factors;
- benchmark CLI smoke coverage and strict CSV-to-SVG analysis tests.

## Benchmark

The default matrix contains:

- algorithms: `ring`, `tree`, `double_tree`;
- topology presets: `pcie_switch`, `nvlink_mesh`;
- ranks: 2, 4, 8;
- messages: 1 KiB through 4 MiB, powers of two;
- chunks: unchunked, 4 KiB, and 64 KiB for algorithms that support chunking.

```bash
mkdir -p results/m2
./build-m2/bench/sim_allreduce_bench > results/m2/sim_allreduce.csv
python3 analysis/plot_allreduce.py results/m2/sim_allreduce.csv \
  --crossover results/m2/crossover.svg \
  --chunks results/m2/chunk_sweep.svg
```

Use `sim_allreduce_bench --help` to change the matrix or topology parameters. CSV data goes
to stdout and errors go to stderr. The analysis script uses only Python's standard library.

### Output schema

```text
mode,collective,algorithm,topology,nranks,count,bytes,chunk_bytes,
latency_us,algbw_GBps,busbw_GBps
```

`analysis/schema.py` rejects missing or extra columns, invalid types or units, non-finite
values, non-positive latency, inconsistent `count`/`bytes`, and any mode except `SIMULATED`.
This prevents malformed benchmark files from silently producing plausible-looking plots.

## Reading the reference results

The checked-in reference sweep is under `results/m2/`.

- Tree has the expected small-message advantage from logarithmic step count.
- Ring becomes competitive as messages grow because each rank handles a fraction of the
  payload per step.
- The PCIe preset serializes routes sharing its switch uplink, while the NVLink-mesh preset
  allows independent routes to progress concurrently.
- Ring chunk sizes have equal simulated time in the current one-port model: adjacent chunks
  reserve the same port back-to-back without an extra latency bubble.
- Double-tree uses explicit chunk waves, so overly small chunks add waves and increase latency.

The model intentionally omits reduction compute cost (`gamma`), protocol overhead, copy-engine
behavior, and GPU scheduling. M3 measures the hardware fundamentals; M4 uses them for a CUDA
collective.

## Completion gate

M2 is complete when all module tests pass and the default benchmark CSV validates and produces
both SVG plots. The checked-in reference run has 546 data rows and satisfies that gate.
