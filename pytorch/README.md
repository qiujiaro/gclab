# gclab PyTorch track

This directory contains the CPU-first PyTorch distributed work for M7 and the
later tensor-parallel extensions. T24 provides a small communicator abstraction,
collective tracing, and a bounded multi-process launcher. It deliberately keeps
DDP and tensor-parallel layers out of the infrastructure layer.

## Environment

The tested local environment is a Python 3.12 Conda environment named
`gclab-m7`:

```bash
conda create -n gclab-m7 python=3.12 pip -y
conda activate gclab-m7
python -m pip install -r pytorch/requirements-cpu.txt
python -m pip install --no-deps -e pytorch
```

Run the Python tests directly:

```bash
conda run -n gclab-m7 \
  python -m unittest discover -s pytorch/tests -p 'test_*.py' -v
```

Or configure CMake with the environment's interpreter and run the Module 7
label:

```bash
cmake -S . -B build-m7 \
  -DPython3_EXECUTABLE="$(conda run -n gclab-m7 which python)"
cmake --build build-m7 -j
ctest --test-dir build-m7 -L module7 --output-on-failure
```

The core C++ build remains dependency-free. If the selected interpreter cannot
import `torch.distributed`, CMake simply omits the Module 7 Python test.

## T24 contract

- `TorchDistComm` exposes synchronous, functional SUM AllReduce, AllGather,
  ReduceScatter, and barrier operations.
- `TracingComm` records logical payload sizes. These are not estimates of bytes
  transferred over a physical link.
- `launch` uses the spawn start method, a temporary file rendezvous, a hard
  parent-side deadline, and peer cleanup after a rank failure.
- Gloo uses an AllReduce-plus-slice fallback for ReduceScatter. NCCL can use the
  native operation.

Workers passed to `launch` must be module-level functions so that Python's spawn
start method can pickle them.
