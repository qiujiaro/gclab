# Module 7: PyTorch distributed foundation

## T24 scope

T24 supplies the common process and collective layer used by the later DDP and
tensor-parallel experiments. It is CPU-first and validated with Gloo before the
same interfaces are exercised with NCCL.

`TorchDistComm` wraps an already initialized process group. Its tensor
collectives are synchronous and functional: each operation returns a new tensor
instead of mutating the caller's input. That behavior favors simple correctness
tests. DDP overlap experiments use PyTorch's native asynchronous `Work` objects
directly rather than expanding this interface prematurely.

`TracingComm` is a decorator. A record's payload bytes are
`numel * element_size`; they describe the logical collective input and output,
not physical wire traffic. Algorithm-dependent ring/tree traffic remains the
job of the M2/M10 cost model.

## Process lifecycle

`gclab_torch.launch.launch` starts one spawned process per rank and initializes
the group with a temporary file rendezvous. Spawn is used on every platform, so
workers must be module-level functions. The parent owns a hard deadline. A
nonzero exit from one rank terminates its peers, and timeout cleanup escalates
from terminate to kill after a short grace period.

Every child destroys its process group in a `finally` block. The parent joins
every process and removes the temporary rendezvous directory before returning.

## Gloo ReduceScatter fallback

The local Gloo path implements ReduceScatter as AllReduce followed by a local
slice because backend support for native ReduceScatter is not assumed. The
trace labels this `all_reduce_fallback`. NCCL uses
`torch.distributed.reduce_scatter_tensor` after moving the requested split
dimension to the front.

This fallback preserves numerical semantics but not performance semantics. It
must not be used as a ReduceScatter latency measurement.

## Completion gate

- Gloo collectives pass for world sizes 1, 2, and 4.
- AllReduce, arbitrary-dimension AllGather, and ReduceScatter match hand-built
  expected tensors.
- Traced logical byte counts match tensor sizes.
- A rank exception reaches the parent and terminates its peers.
- A hung worker is killed by the parent deadline.
- The existing dependency-free C++ suite still runs when PyTorch is absent.

T25 adds explicit f/g autograd functions and column/row-parallel linear layers
on top of this contract.
