# CUDA development image

The image is deliberately `linux/amd64`: Apple-Silicon Docker Desktop runs it
through Rosetta/QEMU, producing x86_64 Linux binaries suitable for typical L40S
or H100 rental hosts. It contains CUDA 12.9.1 and the project-pinned NCCL
2.32.6 package.

## Build on the Mac

Enable Docker Desktop's x86_64/Rosetta emulation, then run:

```bash
./scripts/docker_build_cuda_image.sh
./scripts/docker_compile.sh
```

The compile gate targets SM 8.9 (L40S) and SM 9.0 (H100) by default and writes
to the ignored `build-cuda-amd64/` directory.

Override defaults when necessary:

```bash
GCLAB_CUDA_ARCHITECTURES=89 \
GCLAB_CUDA_IMAGE=my-cuda-image:dev \
./scripts/docker_compile.sh
```

## Run on a Linux GPU host

Install the NVIDIA driver, Docker, and NVIDIA Container Toolkit on the host.
Build or pull the same image, then run:

```bash
./scripts/docker_gpu_test.sh
```

The script exposes GPUs with `--gpus all`, compiles natively for x86_64, prints
the device/P2P matrix, runs the header compile gate, and executes CTest tests
labelled `gpu`. M3/M4 will add runtime correctness tests under that label.

For a profiling image containing both Nsight Systems (`nsys`) and Nsight
Compute (`ncu`) CLIs:

```bash
GCLAB_CUDA_IMAGE_TARGET=profiler \
GCLAB_CUDA_IMAGE=gclab-cuda-profiler:cuda12.9 \
./scripts/docker_build_cuda_image.sh
```

The container supplies CUDA user-space libraries; the Linux host supplies the
kernel driver. Mac Docker can compile but cannot execute CUDA kernels.

## Interactive shell: `scripts/docker_shell.sh`

Run from the GPU host (not inside a container). Uses the profiler image, so
`nsys` and `ncu` are available; sets `CUDA_BUILD_DIR=build-cuda-gpu`.

```bash
scripts/docker_shell.sh                                   # interactive bash
scripts/docker_shell.sh ctest --test-dir build-cuda-gpu   # one command
```

Override with `GCLAB_CUDA_IMAGE` and `GCLAB_CUDA_BUILD_DIR`. Rebuild after
pulling new code.

`ncu` fails with "driver resource was unavailable" while the host's DCGM
service holds the GPU counters. Pause it around the run, and note `ncu` uses
`--export`, not `--output`:

```bash
sudo dcgmi profile --pause     # host
ncu --set basic --export results/m3/report "$CUDA_BUILD_DIR/bench/cuda/stream_overlap" --case serial
sudo dcgmi profile --resume    # host
```
