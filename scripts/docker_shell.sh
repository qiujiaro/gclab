#!/usr/bin/env bash
# Open a shell (or run one command) in the gclab CUDA container on a Linux GPU host.
# Defaults to the profiler image so nsys and ncu are available alongside the build tools.
#
#   scripts/docker_shell.sh                      # interactive bash
#   scripts/docker_shell.sh ctest --test-dir build-cuda-gpu
#
# Overrides: GCLAB_CUDA_IMAGE, GCLAB_CUDA_BUILD_DIR
set -euo pipefail

image="${GCLAB_CUDA_IMAGE:-gclab-cuda-profiler:cuda12.9}"
build_dir="${GCLAB_CUDA_BUILD_DIR:-build-cuda-gpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "docker_shell.sh requires a Linux host with NVIDIA Container Toolkit" >&2
  exit 2
fi

if [[ $# -eq 0 ]]; then
  set -- bash
fi

tty_flags=(-i)
if [[ -t 0 && -t 1 ]]; then
  tty_flags=(-it)
fi

# Host passwd/group give the container user a name (no "I have no name!").
exec docker run --rm "${tty_flags[@]}" \
  --gpus all \
  --ipc host \
  --user "$(id -u):$(id -g)" \
  --volume /etc/passwd:/etc/passwd:ro \
  --volume /etc/group:/etc/group:ro \
  --env HOME=/tmp/gclab-home \
  --env CUDA_BUILD_DIR="${build_dir}" \
  --volume "${repo_root}:/workspace/gclab" \
  --workdir /workspace/gclab \
  "${image}" \
  bash -c 'mkdir -p "$HOME" && exec "$@"' _ "$@"
