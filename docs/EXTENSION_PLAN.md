# Extension Plan: Communication-Aware Model Sharding and Distributed Inference

Status: **proposal for review**. Nothing in this document is implemented yet. The roadmap
(`docs/ROADMAP.md`) carries the durable milestone definitions; this file holds the audit that
motivated them and the reasoning behind the scope.

Audit date: 2026-11-30, at commit `7919c49` plus the staged M3 benchmark changes.

---

## 1. Current architecture and implementation status

### What exists and is verified

| Area | Files | Status (verified by running `ctest` on CPU) |
|---|---|---|
| α-β link model | `sim/cost_model.{h,cc}` | implemented, `test_step1` green |
| Tagged channels, abort, deadlines | `sim/channel`, `sim/world` | implemented, `test_step2` green |
| Port-model transport + async requests | `sim/inproc_transport`, `sim/transport.h` | implemented, `test_step3`, `test_step5` green |
| Broadcast (linear/binomial), Reduce (linear/binomial) | `sim/collectives.cc` | implemented incl. P1 stretch, `test_step4` green |
| Ring RS/AG/AllReduce, chunking, tree, double binary tree | `sim/collectives.cc` | implemented, `test_step6–8` green |
| Topology routes with shared-resource contention | `sim/topology`, `World::reserve_shared_resources` | implemented, `pcie_switch` and `nvlink_mesh` presets |
| algbw/busbw (nccl-tests formulas) | `sim/bandwidth` | implemented |
| Hardware-independent ring schedule | `common/ring_schedule` | implemented, `test_step9` green |
| SIMULATED sweep + strict CSV schema + SVG plots | `bench/sim_allreduce_bench.cc`, `analysis/` | implemented, reference run in `results/m2/` |

All 11 CPU tests pass. The M1 row in the README still says "in progress" and stale
`TODO(step N)` comments remain in `cost_model.cc`, `channel.cc`, `inproc_transport.cc` and
`collectives.cc` above code that is implemented. The likely remaining M1 item is the
`docs/modules/01-notes.md` write-up, which does not exist.

### Partially implemented

| Area | State |
|---|---|
| M3 `memcpy_bw`, `stream_overlap` | Substantial implementations staged (uncommitted). Not yet run on a GPU. |
| M3 `p2p_bw` | Staged but incomplete: `set_peer_access` still throws. `initialize_resources` memsets `src_buffer` twice and passes `resources.dst_buffer` where a stream is expected (`bench/cuda/p2p_bw.cu:167-169`), which is unlikely to compile. |
| M4 CUDA ring | `P2PTransport` copy primitive and a scalar FP32 reduce kernel exist. `RingAllReduceExecutor::run()` throws `NotImplemented`. |
| CUDA build | Docker image (CUDA 12.9, NCCL 2.32.6) and compile scripts exist. No GPU results. |

### Planned only (no code)

M5 (NCCL reading), M6 (NCCL harness, regression gate), M7 (PyTorch DDP/TP), M8 (faults),
M9 (advanced project). There is no `pytorch/` directory and no Python dependency beyond the
standard library. PyTorch is not installed in the local environment (system Python is 3.14).

---

## 2. Reusable existing components

| Component | How the new milestones reuse it |
|---|---|
| α-β `LinkParams` and `Topology::pcie_switch` | The parameter vocabulary for the sharding planner's communication cost. The planner uses the same α/β/shared-uplink semantics, so a strategy cost and an M2 simulation describe the same machine. |
| M2 collective cost behaviour | Closed-form ring/tree costs are ported to Python and **cross-checked against `sim_allreduce_bench` output** in a CTest. The C++ simulator stays the oracle; the Python planner must agree with it. |
| `SIMULATED`/`MEASURED` labelling and strict schema (`analysis/schema.py`) | Extended with an `ESTIMATED` mode (analytic planner prediction) and new row types for TP, sharding, and inference benchmarks. |
| algbw/busbw conventions | Reported for every collective observed inside TP/inference runs, so M11 numbers line up with M6/nccl-tests numbers. |
| M3 measurements (H2D, P2P on/off, stream overlap) | Calibrate the planner's PCIe α/β and explain whether NCCL used P2P or SHM on the rented L40S pair. |
| M6 NCCL harness (planned) | Measured α/β per collective and size: the calibration input for predicted-vs-measured comparisons. |
| `World` failure model (abort on first error, bounded timeouts) | Design reference for distributed test harnesses: every multi-process test has a timeout and kills peers on failure. |
| `ring_schedule` / M4 executor | Not on the critical path. A stretch goal compares NCCL AllReduce inside a TP layer with the M4 executor on the same buffers. |

### What is deliberately *not* reused

`sim::Transport` operates on host buffers with CPU reductions; M4's design notes already
reject passing device pointers through it. PyTorch tensor parallelism therefore communicates
through `torch.distributed` (Gloo on CPU, NCCL on GPU) behind a small Python `Communicator`
interface. gclab's contribution at that layer is the cost model, the measurement contract, and
the graph transformation, not a replacement transport.

---

## 3. Technical gaps

1. **No Python/PyTorch layer.** Needs a pinned environment (Python 3.12 venv, PyTorch CPU
   wheel locally, CUDA wheel on the GPU host) and a test runner that works with the existing
   CTest flow.
2. **The cost model has communication terms only.** There is no γ (reduction compute), no
   operator compute cost, and no memory model. The planner needs all three.
3. **No calibrated hardware parameters.** All α/β values so far are illustrative. Predictions
   for L40S PCIe need M3/M6 measurements first, and until then every prediction is labelled
   `ESTIMATED (uncalibrated)`.
4. **The cost model is C++ and the planner is Python.** Choice: port the closed-form formulas
   to Python and cross-check them against the C++ simulator. pybind11 bindings are rejected as
   an unnecessary build dependency for a handful of formulas.
5. **No collective that is traceable by `torch.export`.** Graph rewriting needs collectives that
   survive in an FX graph and dispatch to whichever communicator is active.
6. **No profiling pipeline for PyTorch workloads.** Profiler/Nsight traces need parsing into
   schema rows (kernel time, NCCL time, exposed communication).
7. **No GPU validation has happened yet.** M3 must run before any M7–M11 GPU session can be
   interpreted (P2P on L40S cloud instances is commonly disabled).

---

## 4. Proposed milestone definitions

### M7 (extended): PyTorch distributed, with a Transformer tensor-parallel track

M7 keeps DDP, bucketing, and comm hooks. The previous P1 task "TP MLP" (T22) becomes a P0 track:

- `ColumnParallelLinear` / `RowParallelLinear` with explicit autograd functions for the
  Megatron `f`/`g` conjugate operators (identity ↔ AllReduce).
- TP multi-head attention (heads split across ranks; QKV column-parallel, output row-parallel)
  and TP FFN (gate/up column-parallel, down row-parallel).
- Sequence-parallel regions for norms and residuals, where AllReduce becomes
  ReduceScatter + AllGather. This is where RS/AG appear in TP.
- Tensor layout and shape validation at every layer boundary (divisibility of heads, hidden size
  and FFN size by TP degree; contiguous layout; local vs global shape).
- Numerical tests against an unsharded reference, forward and backward, on Gloo (CPU) and then
  NCCL (2×L40S).

### M10 (new): Communication-aware automatic model sharding

Capture a supported model with `torch.export`, propagate sharding specifications through the
ATen/FX graph, enumerate candidate strategies, score them with compute + α-β communication +
memory costs, rewrite the graph into a per-rank SPMD program with inserted collectives, and
validate against both the original model and M7's hand-written TP.

Supported operator set (initial, explicit): `linear`/`mm`/`addmm`, `matmul`/`bmm`, elementwise
`add`/`mul`, `gelu`/`silu`, `layer_norm`/RMSNorm pattern, `softmax`, `view`/`reshape`/
`transpose`/`permute`, `scaled_dot_product_attention`, `embedding`. Anything else is an error
naming the operator, not a silent replicate.

### M11 (new): Distributed Transformer inference and profiling

A small Llama-architecture decoder (RMSNorm, RoPE, SwiGLU, GQA-capable attention, random or
loaded weights) with separate prefill and decode paths, a preallocated KV cache, TP=2 execution
using M7 layers (and, when ready, M10 output), attention backend comparison, one profiling-
justified kernel optimization, and a measurement suite (TTFT, TPOT, tokens/s, memory, KV
footprint, collective latency, kernel time, comm/compute split, 1 vs 2 GPU scaling, predicted vs
measured).

---

## 5. Dependencies between milestones

```
 M1 ─▶ M2 (α-β, topology, collective costs) ──────────────┐
                                                           ▼
 M3 (measured PCIe α/β, P2P status) ─▶ M6 (NCCL harness) ─▶ calibration ─┐
                                                                         ▼
 M7-DDP ···· (independent)        M7-TP (manual TP on Gloo → NCCL) ─▶ M10 autoshard ─▶ M11-TP inference
                                        │                                               ▲
                                        └──────────── M11-single (model, KV cache, ─────┘
                                                      prefill/decode on CPU/1 GPU)
```

- **M10 needs M7-TP** as its manual baseline and as the reference output for its rewrite.
- **M10's CPU work does not need M3/M6.** Uncalibrated estimates are allowed but labelled.
  Predicted-vs-measured needs M6's harness, or at least `torch.distributed` microbenchmarks.
- **M11-single** (model, KV cache, prefill/decode correctness) can start in parallel with M10.
  M11-TP needs M7-TP; using M10's output in M11 is the final integration step, not a
  prerequisite.
- M5, M8 and M9 are not prerequisites for M10/M11.

---

## 6. Minimal viable implementation scope

| Milestone | MVP (must ship) | Explicitly deferred |
|---|---|---|
| M7-TP | Column/row linear with autograd; TP MLP + TP attention block; Gloo tests TP∈{1,2,4} fwd+bwd vs reference; NCCL run TP=2 | Sequence parallelism (P1), vocab-parallel embedding/loss (P2) |
| M10 | `torch.export` capture of a 1–2 block Transformer; spec propagation over the supported op set; strategies limited to {replicate, column, row} per linear plus attention-head sharding; exhaustive search with pruning; graph rewrite emitting `gclab::` functional collectives; output equals original on Gloo; matches M7 manual TP plan on the reference block | DP over general DAGs, dynamic shapes beyond batch, pipeline parallelism, training graphs, DTensor lowering (used only as a cross-check) |
| M11 | Decoder model, static KV cache, prefill + greedy decode, TP=2 on 2×L40S, math vs SDPA flash/efficient backend, TTFT/TPOT/tok/s/memory table, profiler + one nsys trace, predicted vs measured decode-step comm | Triton/CUDA kernel (only if a profile justifies it), paged KV cache, batching scheduler, TensorRT-LLM comparison |

---

## 7. Proposed source files and directory changes

The roadmap's target layout already reserves `pytorch/`. All new Python lives there as one
small package with no dependency besides `torch` (and `numpy` only if needed by tests).

```
pytorch/
├── README.md                     environment pin, how to run tests on CPU/GPU
├── requirements-cpu.txt          torch==<pinned>, CPU index URL
├── gclab_torch/
│   ├── comm.py                   Communicator protocol; TorchDistComm (gloo/nccl); TracingComm
│   ├── launch.py                 spawn helper with per-test timeout, peer kill on failure
│   ├── tp/
│   │   ├── layers.py             ColumnParallelLinear, RowParallelLinear, f/g autograd fns
│   │   ├── transformer.py        TP attention, TP MLP, TP block
│   │   ├── sequence_parallel.py  RS/AG regions (P1)
│   │   └── validate.py           shape/divisibility/layout checks
│   ├── cost/
│   │   ├── alpha_beta.py         closed-form collective costs (port of M2 semantics)
│   │   ├── hardware.py           HardwareProfile: link α/β, GPU memory, FLOP/s, mem BW, provenance
│   │   ├── compute.py            roofline op cost
│   │   └── calibrate.py          load MEASURED rows (M3/M6) into a HardwareProfile
│   ├── autoshard/
│   │   ├── capture.py            torch.export wrapper, decomposition, param-lifting map
│   │   ├── spec.py               Placement {Shard(d), Replicate, Partial(op)}, ShardingSpec
│   │   ├── rules.py              per-op sharding rules for the supported op set
│   │   ├── propagate.py          forward spec propagation + redistribution cost edges
│   │   ├── strategy.py           candidate enumeration, scoring, feasibility, selection
│   │   ├── collectives.py        torch.library ops gclab::all_reduce/all_gather/reduce_scatter
│   │   ├── transform.py          FX rewrite: local shapes, parameter slicing, collective insertion
│   │   └── report.py             strategy table (ESTIMATED) + unsupported-op diagnostics
│   └── infer/
│       ├── model.py              Llama-style decoder (single-GPU and TP variants)
│       ├── kv_cache.py           static preallocated cache, footprint accounting
│       ├── engine.py             prefill / decode loop, greedy sampling, CUDA-event timing
│       ├── attention.py          backend selection: math, SDPA flash/efficient
│       └── kernels/              (only if justified) Triton/CUDA kernel + reference
├── tests/                        unittest-based; CTest-registered with labels torch_cpu / gpu
└── bench/
    ├── tp_bench.py               per-layer TP latency, collective share
    ├── autoshard_bench.py        predicted vs measured per strategy
    └── infer_bench.py            TTFT/TPOT/tok-s/memory sweeps
analysis/
├── schema.py                     + ESTIMATED mode, + tp/autoshard/infer row types
├── parse_torch_profile.py        profiler JSON → kernel/NCCL/exposed-comm rows
└── plot_infer.py                 scaling, TTFT/TPOT, predicted-vs-measured plots
docs/modules/
├── 07-pytorch.md                 (written when M7 starts)
├── 10-autoshard.md
└── 11-inference.md
scripts/
├── gpu_session_D.sh              M7-TP + M10 GPU validation
└── gpu_session_E.sh              M11 inference profiling
```

No changes to existing C++ code are required. One new CTest (`test_cost_parity`) runs
`sim_allreduce_bench` and compares its rows with `gclab_torch.cost.alpha_beta`. Torch tests are
added to CTest only when `find_package(Python3)` finds an interpreter with `torch` importable,
so the existing dependency-free build keeps working.

### Key design decisions

1. **Own sharding IR, DTensor vocabulary.** Placements mirror DTensor (`Shard`, `Replicate`,
   `Partial`) so results can be cross-checked with DTensor, but propagation, costing and rewrite
   are implemented here. Lowering to DTensor would hide exactly the logic this milestone is meant
   to demonstrate.
2. **Collectives as `torch.library` custom ops.** `gclab::all_reduce` and friends have fake/meta
   implementations (for export and shape propagation) and a real implementation that dispatches
   to the active `Communicator`. The rewritten graph stays exportable and inspectable, and the
   same graph runs on Gloo, NCCL, or a tracing communicator that records (op, bytes, group) for
   cost comparison.
3. **Parameters are sharded at rewrite time.** `torch.export` lifts parameters to graph inputs;
   the transform uses the graph signature to slice each rank's parameters, so per-rank memory is
   real and not a masked full copy.
4. **Search before cleverness.** For 1–4 Transformer blocks with three choices per linear, pruned
   exhaustive search is tractable and gives a provable optimum under the model. DP over the
   block chain is P1, and ILP is a non-goal.
5. **Three result labels.** `SIMULATED` (C++ discrete-event model), `ESTIMATED` (analytic
   planner formula), `MEASURED` (hardware). Plots never mix them unlabelled.

### What `torch.export`, Dynamo and `torch.compile` each contribute (to be documented in M10)

- `torch.compile` = Dynamo (bytecode-level capture with guards and graph breaks) + AOTAutograd +
  a backend (Inductor). Graph breaks are allowed, so the program may be several FX graphs.
- `torch.export` requires a single full graph with no breaks. It produces an `ExportedProgram`
  holding an ATen-level FX `GraphModule`, a graph signature (which placeholders are parameters,
  buffers, user inputs), and range constraints for symbolic shapes. Strict mode traces with
  Dynamo; non-strict mode traces at the Python level with fake tensors.
- M10 consumes `ExportedProgram` (stable signature, decomposable to core ATen) and does not
  depend on Inductor. A stretch experiment checks that the rewritten module also compiles under
  `torch.compile`.

---

## 8. Testing and benchmarking methodology

### Correctness (CPU-first)

| Layer | Oracle | Environment |
|---|---|---|
| Cost formulas | C++ `sim_allreduce_bench` rows (unchunked ring/tree, PCIe and NVLink presets), tolerance 1e-6 relative | CPU, CTest |
| Shape/spec propagation | Hand-derived specs for each supported op; `FakeTensor` shape checks | CPU, no process group |
| TP layers (M7) | Unsharded `nn.Linear`/block with identical weights; fwd + bwd grads | Gloo, world size 1/2/4, fp32, `rtol=1e-5, atol=1e-6` (reduction order differs) |
| Autoshard rewrite (M10) | Original exported module output; M7 manual TP output | Gloo, shapes swept over batch ∈ {1,3,8}, seq ∈ {1,7,64}, hidden ∈ {64,96}, TP ∈ {1,2,4} |
| Unsupported ops | Expected diagnostic text naming the op | CPU |
| Inference (M11) | Full-sequence recompute without cache vs cached decode, token-by-token logits; greedy token equality over N steps | CPU fp32, then GPU bf16 with looser tolerance and a token-match criterion |
| GPU integration | Same tests on NCCL, 2×L40S | `gpu` label, Session D/E |

Every multi-process test runs under `launch.py` with a hard timeout and kills peers on the first
failure, the same policy as `World::run`.

### Benchmarking

The existing M3/M4 benchmark plan applies: fixed question, warmup, CUDA-event timing,
P50/P95/P99, validated outputs before timing rows, environment metadata (`git_sha`, GPU, driver,
CUDA, NCCL, torch, env vars, P2P matrix).

- **Predicted vs measured:** for each strategy and shape, emit an `ESTIMATED` row (planner) and a
  `MEASURED` row (profiler NCCL kernel time and end-to-end step time), joined by a config key.
  Report the ratio, and do not tune the model until the two agree.
- **Inference metrics:** TTFT = prefill latency (CUDA events around prefill + first sample);
  TPOT = median decode-step latency after warmup; tokens/s = batch × steps / decode time;
  memory = `torch.cuda.max_memory_allocated` + analytic KV bytes
  `2 · layers · batch · seq · kv_heads · head_dim · dtype_bytes / TP`.
- **Comm/compute split:** PyTorch Profiler kernel categories (NCCL vs GEMM vs attention vs
  other), plus exposed communication = NCCL time not overlapped with compute on another stream,
  from the trace timeline.
- **Regression detection:** stored baselines per config with tolerance bands (M6's `regress.py`
  design), applied to TPOT and per-collective latency.

### PCIe-specific honesty rules

- Record whether NCCL used P2P or SHM (`NCCL_DEBUG=INFO`) for every run. L40S cloud instances
  frequently have P2P disabled.
- Decode-time TP AllReduces are small (batch × hidden × 2 bytes) and therefore latency-bound on
  PCIe. Expect TP=2 to *lose* to TP=1 on decode latency for small models, and report it.
- Never extrapolate PCIe results to NVLink systems. The planner may show NVLink-preset
  `ESTIMATED` rows, labelled as such.

---

## 9. Estimated CPU and GPU development requirements

| Work | CPU hours | GPU (2×L40S instance-hours) | Session |
|---|---|---|---|
| M3 finish + run (prerequisite for calibration) | already planned | already planned (A) | A |
| M7-TP track | 14–18 | 1.0 | D |
| M10 capture/spec/propagate/rewrite/tests | 30–40 | 0 | |
| M10 cost model + planner + predicted-vs-measured | 10–12 | 1.0 | D |
| M11 model, KV cache, prefill/decode, tests | 16–20 | 0 | |
| M11 TP inference, profiling, backend comparison | 10–12 | 2.0–2.5 | E |
| M11 kernel optimization (conditional) | 8–12 | 0.5–1.0 | E or F |
| TensorRT-LLM comparison (stretch) | 6–8 | 1.5 | F |

Baseline addition: about 80–100 CPU hours and about 4.5 GPU instance-hours (Sessions D+E),
about 7 h with the conditional kernel work and the TensorRT-LLM stretch. Model sizes for M11 are
chosen to fit one L40S (48 GB) with room for KV cache. Weight loading is optional: random weights
are sufficient for performance work, and correctness never depends on model quality.

---

## 10. Non-goals and stretch goals

### Non-goals

- A production serving engine, HTTP server, tokenizer stack, or request scheduler.
- Continuous batching, paged attention, speculative decoding, quantization pipelines.
- Arbitrary PyTorch model support, training-graph sharding, pipeline or expert parallelism.
- A replacement for NCCL or `torch.distributed` transports.
- NVLink, InfiniBand, RDMA, or multi-node requirements in core work.
- ILP-based or learned sharding search.

### Stretch goals

- Sequence parallelism selected automatically by the planner (RS/AG vs AllReduce trade-off).
- DP over block chains for deeper models, and a memory-constrained search that forces sharding.
- Decode-step computation/communication overlap (async AllReduce + independent work, measured
  exposed comm before and after).
- A Triton or CUDA kernel (for example fused RMSNorm+residual, or split-K decode attention over
  the KV cache), only if profiling shows it dominates a decode step.
- M4 hand-written ring vs NCCL inside a TP layer.
- TensorRT-LLM TP=2 reference on the same Llama-style config (random weights), if the
  environment supports it. The M11 model follows the Llama architecture specifically so that
  this conversion is possible.
- 2×H100 NVLink comparison session, reported separately from PCIe results.
