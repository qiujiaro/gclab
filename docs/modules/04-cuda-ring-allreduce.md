# Module 4: CUDA P2P Ring AllReduce

`P0 · GPU_COMPILE → MULTI_GPU · scaffolded`

## Goal

Implement a correct two-or-more-GPU Ring AllReduce using CUDA peer copies and a reduction kernel, then
compare it with NCCL using the same buffers, message sizes, warmup policy, and CUDA-event timing.

## Architecture

```text
make_ring_allreduce_schedule(nranks, rank)       CPU_ONLY, exhaustively tested
                    │
                    ▼
          RingAllReduceExecutor                  CUDA orchestration
          ┌──────────────┴──────────────┐
          ▼                             ▼
 P2PTransport                    launch_reduce_float
 cudaMemcpyPeerAsync             CUDA reduction kernel
          └──────────────┬──────────────┘
                         ▼
                  streams + events
```

The reusable unit is the schedule in `common/ring_schedule.h`. The existing `sim::Transport` is not a
valid CUDA backend boundary: M2 collective code allocates `std::vector<float>`, calls `std::memcpy`, and
performs reductions on the CPU. Passing device pointers through that API would compile in places but be
semantically wrong.

## Skeleton map

| Area | Files | State |
|---|---|---|
| Ring plan | `common/ring_schedule.h`, `src/common/ring_schedule.cc` | implemented and CPU-tested |
| Peer copies | `cuda/p2p_transport.h`, `src/cuda/p2p_transport.cu` | primitive implemented |
| Reduction | `cuda/reduce_kernels.cuh`, `src/cuda/reduce_kernels.cu` | scalar FP32 Sum/Max baseline |
| Orchestration | `cuda/ring_allreduce.h`, `src/cuda/ring_allreduce.cu` | resource skeleton; `run()` TODO |
| Driver | `bench/cuda/ring_allreduce.cu` | CLI skeleton |
| Header compile gate | `tests/gpu/test_cuda_compile.cu` | compile-only |

## Correct implementation sequence

### 1. Make the two-GPU case correct

- Validate device list, buffer count, pointer ownership, count, and P2P support.
- Allocate a working buffer and receive scratch buffer per device.
- Copy input to working buffers outside the timed region or label it consistently with NCCL.
- Execute one ReduceScatter exchange/reduction and one AllGather exchange.
- Synchronize once at the end for the first correctness implementation.
- Compare every output element against a CPU reference for Sum and Max.

Test counts `0, 1, 3, 7, 1024, 1025` before benchmarking powers of two. Odd and non-divisible counts
exercise the uneven `BlockRange` logic that perfect benchmark sizes hide.

### 2. Generalize through the schedule

For every `RingStep`:

- derive the byte offset and size from `block_for_rank`;
- enqueue the peer transfer on the receiving or sending device's stream consistently;
- during ReduceScatter, do not reduce until the receive event is complete;
- during AllGather, forward a block only after its producing copy is complete;
- record one completion event per device/step and express the next dependency with
  `cudaStreamWaitEvent` where supported by the chosen design.

Avoid `cudaDeviceSynchronize` inside the loop. It makes correctness easy but destroys the pipeline and
turns the benchmark into host-controlled bulk-synchronous steps.

### 3. Optimize only after correctness

- Replace the scalar kernel body with aligned `float4` work plus a scalar tail.
- Reuse scratch buffers and events across iterations.
- Split large rank blocks into chunks and overlap copy of chunk `k+1` with reduction of chunk `k`.
- Measure whether more streams help; extra streams can add scheduling and event overhead.
- Keep the scalar implementation as a correctness oracle and small-message fallback.

### 4. Compare with NCCL fairly

- Same device set, data type, operation, count, input placement, stream priority, warmups, and iterations.
- Time both with CUDA events, not one with CPU wall time.
- Report median and tail latency rather than only the minimum.
- Validate results before using timing rows.
- Record NCCL, CUDA, driver, topology, P2P matrix, and relevant environment variables.
- Report `algbw` and AllReduce `busbw = algbw * 2(p-1)/p` using the same decimal units as M2.

## Key technical points

- Ring AllReduce is `ReduceScatter + AllGather`, each with `p-1` steps.
- Each rank moves `2(p-1)/p * n` bytes, which is bandwidth-efficient, but incurs `O(p)` synchronization
  steps and is therefore vulnerable at small messages.
- `cudaMemcpyPeerAsync` moves bytes but does not perform reduction. The reduction must run after the
  incoming data is visible and before that block is forwarded.
- A CUDA stream is associated with a current device. Always set the intended device before creating,
  recording, waiting, synchronizing, or destroying its resources.
- Events encode data dependencies. Host synchronization should be reserved for iteration boundaries and
  correctness checks.
- NCCL does not simply issue one peer memcpy per Ring step: its fused/persistent kernels, protocols, and
  connector FIFOs reduce launch and synchronization overhead. The hand-written Ring is a learning
  baseline, not an expected NCCL replacement.

## Largest obstacles

1. **Cross-device dependency ownership.** It is easy to record an event on one device and wait or destroy
   it under the wrong current context. Failures can be intermittent and topology-dependent.
2. **Read/write hazards.** A rank may overwrite a scratch or working block while its neighbor still reads
   it. Correct buffer rotation and event placement matter more than the copy call itself.
3. **CPU/CUDA abstraction mismatch.** Reusing the current CPU collective literally would dereference
   device pointers on the host. The schedule/executor split avoids this: M2 consumes the shared schedule
   for peer and block selection, while each backend keeps its own data movement and reduction logic.
4. **P2P may be unavailable.** The executor must fail clearly or invoke a separately labelled host-staged
   backend. Silent fallback makes both correctness reasoning and performance comparison misleading.
5. **Benchmarking NCCL fairly.** NCCL has warmup, internal initialization, channel selection, and
   asynchronous enqueue behavior. Including initialization on one side or synchronizing each step on the
   other can produce a convincing but invalid comparison.

## Completion gate

- CPU schedule tests pass for ranks 1 through 16.
- CUDA compile gate succeeds without running a GPU.
- GPU correctness covers Sum/Max, odd counts, uneven blocks, in-place/out-of-place policy, and repeated
  iterations on every selected device.
- No per-step device-wide synchronization remains in the measured implementation.
- P2P-unavailable behavior is explicit and tested.
- Own Ring and NCCL results use the same measurement contract and produce labelled `MEASURED` rows.

Test Plan
1. Define the contract
2. Select an oracle
3. List input dimensions
4. Select boundary values
5. Write pure logic tests
6. Write component tests
7. Write integration tests
8. Write error-path tests
9. Write stress tests for repetition/concurrency
10. Add sanitizers and timeouts

Benchmark Plan
11. Formulate a specific question
12. Define independent variables
13. Define metrics
14. Fix control variables
15. Establish a correctness gate
16. Perform allocation and initialization
17. Execute a warmup phase
18. Implement accurate timing
19. Run multiple iterations
20. Calculate P50/P95/P99 percentiles
21. Save raw data and environment configuration
22. Compare against theoretical expectations, simple implementations, and production implementations
23. Use a profiler to explain performance gaps