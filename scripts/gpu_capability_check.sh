#!/usr/bin/env bash
set -euo pipefail

build_dir="${1:-build-cuda}"

echo "== gclab CUDA runtime probe =="
if [[ -x "${build_dir}/bench/cuda/cuda_device_info" ]]; then
  "${build_dir}/bench/cuda/cuda_device_info"
else
  echo "missing ${build_dir}/bench/cuda/cuda_device_info; configure with -DGCLAB_ENABLE_CUDA=ON" >&2
fi

echo "== nvidia-smi =="
nvidia-smi

echo "== topology =="
nvidia-smi topo -m

if command -v lspci >/dev/null 2>&1; then
  echo "== PCI tree =="
  lspci -tv
fi

if command -v numactl >/dev/null 2>&1; then
  echo "== NUMA =="
  numactl --hardware
fi
