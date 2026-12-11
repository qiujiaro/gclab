# M7 TODO

## T24: distributed foundation

- [x] Create the Python 3.12 `gclab-m7` Conda environment.
- [x] Pin and install PyTorch 2.15.0.
- [x] Add the `gclab_torch` package and editable-install metadata.
- [x] Define the synchronous `Communicator` protocol.
- [x] Implement functional AllReduce, AllGather, ReduceScatter, and barrier.
- [x] Add a documented Gloo ReduceScatter fallback.
- [x] Record logical payloads with `TracingComm`.
- [x] Add a spawn-based launcher with a hard deadline and peer cleanup.
- [x] Test Gloo with world sizes 1, 2, and 4.
- [x] Test rank failure propagation and hung-rank cleanup.
- [x] Register the PyTorch tests with CTest only when PyTorch is importable.
- [x] Run the complete `cpu_only` suite with the Conda interpreter.

## T25: tensor-parallel linear layers

- [x] Add the T25 API, algorithm, validation, and acceptance-test skeleton.
- [x] Define copy/reduce conjugate autograd functions (`f` and `g`).
- [x] Define last-dimension gather/scatter conjugate autograd functions.
- [x] Implement `ColumnParallelLinear` with optional gathered output.
- [x] Implement `RowParallelLinear` with optional already-sharded input.
- [x] Add weight and bias shard/load helpers.
- [x] Reject incompatible global/local dimensions with explicit errors.
- [x] Compare forward results with an unsharded `nn.Linear` for TP 1/2/4.
- [x] Compare input, weight, and bias gradients with the unsharded reference.
- [x] Test odd batch and sequence dimensions.
- [x] Verify traced collective payloads against hand-derived byte counts.

## T26: Transformer TP block

- [x] Add the T26 module, reference block, acceptance-test, and benchmark skeleton.
- [x] Implement column/row-parallel SwiGLU FFN.
- [x] Implement head-sharded QKV attention and row-parallel output projection.
- [x] Validate hidden, FFN, head, and local tensor divisibility/layout.
- [x] Compare forward and backward with an unsharded reference block.
- [x] Add a small TP correctness/latency benchmark.

## Later M7 work

- [ ] Add the DDP toy model and bucket-size sweep.
- [ ] Measure gradient-ready time, collective time, and exposed communication.
- [ ] Implement and evaluate the selected bf16 compression or bucket-tuning hook.
- [ ] Run the same correctness suite with NCCL on two GPUs.
- [ ] Add GPU-session environment metadata and measured result rows.
