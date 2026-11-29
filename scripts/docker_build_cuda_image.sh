#!/usr/bin/env bash
set -euo pipefail

image="${GCLAB_CUDA_IMAGE:-gclab-cuda-dev:cuda12.9-nccl2.32.6}"
platform="${GCLAB_CUDA_PLATFORM:-linux/amd64}"
target="${GCLAB_CUDA_IMAGE_TARGET:-dev}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

docker build \
  --platform "${platform}" \
  --target "${target}" \
  --tag "${image}" \
  --file "${repo_root}/docker/Dockerfile.cuda-dev" \
  "${repo_root}"

echo "built ${image} (${platform}, target=${target})"
