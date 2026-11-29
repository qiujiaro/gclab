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
