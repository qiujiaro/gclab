"""Synchronous collective abstractions used by the tensor-parallel track."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Protocol, runtime_checkable

import torch
import torch.distributed as dist


@runtime_checkable
class Communicator(Protocol):
    """The small collective surface required by hand-written TP layers."""

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    @property
    def backend(self) -> str: ...

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor: ...

    def all_gather(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor: ...

    def reduce_scatter(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor: ...

    def barrier(self) -> None: ...


@dataclass(frozen=True)
class CollectiveRecord:
    sequence: int
    op: str
    rank: int
    world_size: int
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    dtype: str
    input_bytes: int
    output_bytes: int
    implementation: str
    elapsed_ns: int


def _require_tensor(tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(tensor).__name__}")


def _normalize_dim(tensor: torch.Tensor, dim: int) -> int:
    if tensor.ndim == 0:
        raise ValueError("collective dimension is undefined for a scalar tensor")
    if not -tensor.ndim <= dim < tensor.ndim:
        raise IndexError(f"dim {dim} is out of range for a {tensor.ndim}-D tensor")
    return dim % tensor.ndim


class TorchDistComm:
    """A functional wrapper around an initialized torch.distributed group.

    Operations return new tensors and never mutate the caller's input. The API
    is intentionally synchronous; overlap experiments will use DDP's Work API
    directly in a later M7 task.
    """

    def __init__(self, group: dist.ProcessGroup | None = None) -> None:
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available in this PyTorch build")
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed process group is not initialized")
        self._group = group

    @property
    def rank(self) -> int:
        return dist.get_rank(self._group)

    @property
    def world_size(self) -> int:
        return dist.get_world_size(self._group)

    @property
    def backend(self) -> str:
        return str(dist.get_backend(self._group))

    def implementation_for(self, op: str) -> str:
        if self.world_size == 1:
            return "local"
        if op == "reduce_scatter" and self.backend == "gloo":
            return "all_reduce_fallback"
        return "native"

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        _require_tensor(tensor)
        result = tensor.contiguous().clone()
        if self.world_size > 1:
            dist.all_reduce(result, op=dist.ReduceOp.SUM, group=self._group)
        return result

    def all_gather(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
        _require_tensor(tensor)
        dim = _normalize_dim(tensor, dim)
        value = tensor.contiguous()
        if self.world_size == 1:
            return value.clone()

        gathered = [torch.empty_like(value) for _ in range(self.world_size)]
        dist.all_gather(gathered, value, group=self._group)
        return torch.cat(gathered, dim=dim)

    def reduce_scatter(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
        _require_tensor(tensor)
        dim = _normalize_dim(tensor, dim)
        if tensor.shape[dim] % self.world_size != 0:
            raise ValueError(
                f"tensor size {tensor.shape[dim]} along dim {dim} must be divisible "
                f"by world size {self.world_size}"
            )

        value = tensor.movedim(dim, 0).contiguous()
        if self.world_size == 1:
            return value.movedim(0, dim).clone()

        if self.backend == "gloo":
            reduced = value.clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=self._group)
            local = reduced.chunk(self.world_size, dim=0)[self.rank].contiguous()
        else:
            output_shape = list(value.shape)
            output_shape[0] //= self.world_size
            local = torch.empty(output_shape, dtype=value.dtype, device=value.device)
            dist.reduce_scatter_tensor(local, value, op=dist.ReduceOp.SUM, group=self._group)
        return local.movedim(0, dim)

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier(group=self._group)


class TracingComm:
    """Decorator that records logical collective payloads and wall time."""

    def __init__(self, delegate: Communicator) -> None:
        self._delegate = delegate
        self._records: list[CollectiveRecord] = []

    @property
    def rank(self) -> int:
        return self._delegate.rank

    @property
    def world_size(self) -> int:
        return self._delegate.world_size

    @property
    def backend(self) -> str:
        return self._delegate.backend

    @property
    def records(self) -> tuple[CollectiveRecord, ...]:
        return tuple(self._records)

    def clear_records(self) -> None:
        self._records.clear()

    def _implementation_for(self, op: str) -> str:
        implementation_for = getattr(self._delegate, "implementation_for", None)
        if implementation_for is None:
            return "delegate"
        return str(implementation_for(op))

    def _record_tensor_op(
        self,
        op: str,
        tensor: torch.Tensor,
        call: object,
    ) -> torch.Tensor:
        started = perf_counter_ns()
        result = call()
        elapsed = perf_counter_ns() - started
        if not isinstance(result, torch.Tensor):
            raise TypeError(f"{op} delegate returned {type(result).__name__}, expected Tensor")
        self._records.append(
            CollectiveRecord(
                sequence=len(self._records),
                op=op,
                rank=self.rank,
                world_size=self.world_size,
                input_shape=tuple(tensor.shape),
                output_shape=tuple(result.shape),
                dtype=str(tensor.dtype).removeprefix("torch."),
                input_bytes=tensor.numel() * tensor.element_size(),
                output_bytes=result.numel() * result.element_size(),
                implementation=self._implementation_for(op),
                elapsed_ns=elapsed,
            )
        )
        return result

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._record_tensor_op(
            "all_reduce", tensor, lambda: self._delegate.all_reduce(tensor)
        )

    def all_gather(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
        return self._record_tensor_op(
            "all_gather", tensor, lambda: self._delegate.all_gather(tensor, dim=dim)
        )

    def reduce_scatter(self, tensor: torch.Tensor, *, dim: int = 0) -> torch.Tensor:
        return self._record_tensor_op(
            "reduce_scatter",
            tensor,
            lambda: self._delegate.reduce_scatter(tensor, dim=dim),
        )

    def barrier(self) -> None:
        started = perf_counter_ns()
        self._delegate.barrier()
        elapsed = perf_counter_ns() - started
        self._records.append(
            CollectiveRecord(
                sequence=len(self._records),
                op="barrier",
                rank=self.rank,
                world_size=self.world_size,
                input_shape=(),
                output_shape=(),
                dtype="none",
                input_bytes=0,
                output_bytes=0,
                implementation=self._implementation_for("barrier"),
                elapsed_ns=elapsed,
            )
        )
