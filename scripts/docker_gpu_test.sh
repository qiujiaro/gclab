#!/usr/bin/env bash
set -euo pipefail

image="${GCLAB_CUDA_IMAGE:-gclab-cuda-dev:cuda12.9-nccl2.32.6}"
platform="${GCLAB_CUDA_PLATFORM:-linux/amd64}"
architectures="${GCLAB_CUDA_ARCHITECTURES:-89;90}"
build_dir="${GCLAB_CUDA_BUILD_DIR:-build-cuda-gpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "docker_gpu_test.sh requires a Linux host with NVIDIA Container Toolkit" >&2
  exit 2
fi

docker run --rm \
  --platform "${platform}" \
  --gpus all \
  --ipc host \
  --user "$(id -u):$(id -g)" \
  --env HOME=/tmp/gclab-home \
  --env GCLAB_BUILD_DIR="${build_dir}" \
  --env GCLAB_ARCHITECTURES="${architectures}" \
  --volume "${repo_root}:/workspace/gclab" \
  --workdir /workspace/gclab \
  "${image}" \
  bash -c '
    set -euo pipefail
    mkdir -p "${HOME}"
    cmake -S . -B "${GCLAB_BUILD_DIR}" \
      -DGCLAB_ENABLE_CUDA=ON \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="${GCLAB_ARCHITECTURES}"
    cmake --build "${GCLAB_BUILD_DIR}" --parallel
    "${GCLAB_BUILD_DIR}/bench/cuda/cuda_device_info"
    "${GCLAB_BUILD_DIR}/tests/gpu/test_cuda_compile"
    ctest --test-dir "${GCLAB_BUILD_DIR}" --output-on-failure -L gpu
  '
