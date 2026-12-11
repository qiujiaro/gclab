# Module 3: CUDA Fundamentals and Measurement

`P0 · GPU_COMPILE → SINGLE_GPU/MULTI_GPU · complete; validated on 2×L40S`

## Goal

M3 does not implement a collective. It establishes what the actual machine can do and a trustworthy
way to measure it: host/device copies, device/device copies, peer access, CUDA streams/events, and
copy/compute overlap. These measurements replace guesses in the simulator with labelled hardware
evidence.

## Implementation map

| Area | Files | State |
|---|---|---|
| CUDA errors | `include/gclab/common/cuda_check.h` | usable |
| Device/P2P probe | `cuda/device_info.h`, `src/cuda/device_info.cu`, `cuda_device_info` | implemented |
| Event timing | `cuda/timer.h`, `src/cuda/timer.cu` | usable |
| Memcpy benchmark | `bench/cuda/memcpy_bw.cu` | implemented and validated on L40S |
| P2P benchmark | `bench/cuda/p2p_bw.cu` | implemented and validated on two L40S GPUs |
| Overlap benchmark | `bench/cuda/stream_overlap.cu` | implemented and validated on L40S |
| Host capability probe | `scripts/gpu_capability_check.sh` | usable |
| Compile environment | `docker/Dockerfile.cuda-dev`, `scripts/docker_*` | CUDA 12.9/NCCL 2.32.6 amd64 image |

CUDA remains opt-in:

```bash
cmake -S . -B build-cuda -DGCLAB_ENABLE_CUDA=ON
cmake --build build-cuda -j
./build-cuda/bench/cuda/cuda_device_info
./scripts/gpu_capability_check.sh build-cuda
```

macOS cannot execute CUDA. A Linux CUDA development image can prove `GPU_COMPILE`; event timings and
P2P behavior require a real NVIDIA GPU.

See [Module 3 CUDA Measurement Experiment Design](03-cuda-experiment-design.md) for the controlled
variables, measurement matrix, collection procedure, baseline policy, statistical analysis, and
profiler validation used for hardware runs.

Results: [`results/m3/README.md`](../../results/m3/README.md). The existing
self-comparison validates the pipeline, not performance regression.

On Apple Silicon, build and run the pinned x86_64 toolchain through Docker Desktop:

```bash
./scripts/docker_build_cuda_image.sh
./scripts/docker_compile.sh
```

The same image runs natively on the typical x86_64 L40S/H100 rental host. See
`docker/README.md`; use `scripts/docker_gpu_test.sh` there to expose the GPUs and run the GPU gate.

## Implementation order

### 1. Result contract first

Every benchmark row must contain at least:

```text
mode,benchmark,path,src_device,dst_device,bytes,pinned,bidirectional,
streams,iterations,latency_us,bandwidth_GBps,gpu,driver,cuda,timestamp
```

Use `mode=MEASURED`. Never put theoretical or simulated numbers in the same unlabeled series.

### 2. `memcpy_bw`

- Allocate both pageable (`malloc`) and pinned (`cudaHostAlloc`) host buffers.
- Allocate device buffers once, outside the timed loop.
- Initialize data and verify at least one transfer per configuration.
- Warm up before recording.
- Record start/stop events on the stream that owns the copies.
- Measure H2D, D2H, and local D2D separately over a power-of-two size sweep.
- Report decimal GB/s and record whether the host allocation is pageable or pinned.

Pinned asynchronous copies are required for meaningful copy/compute overlap. Excessive pinned memory
can hurt the host, so reuse bounded allocations rather than pinning the full sweep simultaneously.

### 3. `p2p_bw`

- Query the full directed `cudaDeviceCanAccessPeer` matrix before enabling anything.
- Benchmark both directions independently; `0→1` support does not imply `1→0` support.
- Enable peer access explicitly and handle `cudaErrorPeerAccessAlreadyEnabled`.
- Measure unidirectional and simultaneous bidirectional traffic.
- Label the path `P2P` only when peer access was confirmed. A host-staged fallback needs a different row.
- Run latency with small messages and bandwidth with large messages; one metric cannot represent both.

### 4. `stream_overlap`

Implement four deliberately different cases:

1. copy then compute on one stream;
2. copy and compute on independent non-default streams;
3. independent streams joined by an explicit event dependency;
4. a legacy-default-stream case that demonstrates implicit synchronization.

Use a compute kernel with enough work to overlap, pinned memory for asynchronous host copies, CUDA
events for device elapsed time, and NVTX ranges so the same cases are readable in Nsight Systems.

## Key technical points

- `cudaMemcpyAsync` returning does not mean the transfer is complete.
- CPU wall time measures enqueue overhead unless the stream/event is synchronized.
- `cudaEventRecord` timestamps progress at that point in one stream; cross-stream ordering requires an
  explicit event wait or another dependency.
- Pinned memory removes the driver's pageable staging copy, but pin/unpin cost must stay outside timing.
- Copy/compute overlap requires hardware engines, suitable transfer direction, pinned memory, and no
  accidental dependency. Multiple streams alone do not guarantee overlap.
- P2P capability is a runtime property of the actual topology, driver, IOMMU/cloud configuration, and
  GPU exposure. GPU model names alone are insufficient.

## Largest obstacles

1. **No local runtime feedback.** CUDA code can compile in a container on the Mac but only a GPU box can
   reveal P2P, DMA-engine, and overlap behavior. Most mistakes otherwise survive until the paid session.
2. **False timing confidence.** Missing warmup or synchronization produces clean-looking but meaningless
   numbers. Timing correctness is more important than benchmark volume.
3. **Mislabelled paths.** Cloud platforms can expose two GPUs while disabling direct peer access. A
   successful copy is not proof that it used the expected path.
4. **Overlap is topology-specific.** Results depend on copy-engine count, direction, stream semantics,
   and contention. The benchmark must explain the dependency graph, not just print throughput.

## Completion gate

- CUDA targets and `test_cuda_compile` build in the selected Linux toolkit environment.
- Capability output records devices, compute capability, copy engines, and a directed P2P matrix.
- All three benchmarks emit validated `MEASURED` rows and verify transferred data.
- A real-GPU run captures pageable/pinned bandwidth, P2P on/off behavior, and an Nsight overlap trace.
- Every unsupported feature is reported explicitly; no path silently falls back under the same label.
