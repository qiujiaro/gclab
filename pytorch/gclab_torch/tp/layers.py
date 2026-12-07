"""Hand-written tensor-parallel linear layers and autograd mappings."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from ..comm import Communicator
from .validate import require_divisible, require_last_dim, shard_bounds


class _CopyToTensorParallelRegion(torch.autograd.Function):
    """Megatron f: identity in forward, AllReduce in backward."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, comm: Communicator) -> torch.Tensor:
        ctx.comm = comm
        return tensor

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        grad_input = ctx.comm.all_reduce(grad_output)
        return grad_input, None


class _ReduceFromTensorParallelRegion(torch.autograd.Function):
    """Megatron g: AllReduce in forward, identity in backward."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, comm: Communicator) -> torch.Tensor:
        return comm.all_reduce(tensor)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        return grad_output, None


class _GatherFromTensorParallelRegion(torch.autograd.Function):
    """Gather last-dimension shards; split that dimension in backward."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, comm: Communicator) -> torch.Tensor:
        ctx.comm = comm
        return ctx.comm.all_gather(tensor, dim=-1)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        start, end = shard_bounds(
            grad_output.shape[-1],
            ctx.comm.world_size,
            ctx.comm.rank,
        )
        grad_input = grad_output[..., start:end].contiguous()
        return grad_input, None


class _ScatterToTensorParallelRegion(torch.autograd.Function):
    """Split the last dimension in forward; AllGather gradients in backward."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, comm: Communicator) -> torch.Tensor:
        start, end = shard_bounds(tensor.shape[-1], comm.world_size, comm.rank)
        ctx.comm = comm
        return tensor[..., start:end].contiguous()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return ctx.comm.all_gather(grad_output, dim=-1), None


def copy_to_tensor_parallel_region(
    tensor: torch.Tensor, comm: Communicator
) -> torch.Tensor:
    """Apply f: identity forward and SUM-AllReduce backward."""

    return _CopyToTensorParallelRegion.apply(tensor, comm)


def reduce_from_tensor_parallel_region(
    tensor: torch.Tensor, comm: Communicator
) -> torch.Tensor:
    """Apply g: SUM-AllReduce forward and identity backward."""

    return _ReduceFromTensorParallelRegion.apply(tensor, comm)


def gather_from_tensor_parallel_region(
    tensor: torch.Tensor, comm: Communicator
) -> torch.Tensor:
    """Gather last-dimension shards into a replicated tensor."""

    return _GatherFromTensorParallelRegion.apply(tensor, comm)


def scatter_to_tensor_parallel_region(
    tensor: torch.Tensor, comm: Communicator
) -> torch.Tensor:
    """Select this rank's last-dimension shard."""

    return _ScatterToTensorParallelRegion.apply(tensor, comm)


class ColumnParallelLinear(nn.Module):
    """Linear whose output features (weight rows) are split across ranks.

    Local parameter layout:
        weight: [out_features / TP, in_features]
        bias:   [out_features / TP]

    Algorithm:
        local_y = linear(f(x), local_weight, local_bias)
        y = AllGather_last_dim(local_y) if gather_output else local_y
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        comm: Communicator,
        *,
        bias: bool = True,
        gather_output: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        require_divisible(out_features, comm.world_size, name="out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.local_out_features = out_features // comm.world_size
        self.comm = comm
        self.gather_output = gather_output

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty(self.local_out_features, in_features, **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(self.local_out_features, **factory_kwargs)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def load_full_weight(
        self, full_weight: torch.Tensor, full_bias: torch.Tensor | None = None
    ) -> None:
        """Load this rank's output-feature shard from an unsharded Linear."""

        expected_weight_shape = (self.out_features, self.in_features)
        if full_weight.shape != expected_weight_shape:
            raise ValueError(
                f"full_weight must have shape {expected_weight_shape}, "
                f"got {tuple(full_weight.shape)}"
            )
        if full_bias is not None and full_bias.shape != (self.out_features,):
            raise ValueError(
                f"full_bias must have shape ({self.out_features},), "
                f"got {tuple(full_bias.shape)}"
            )

        start, end = _local_shard_bounds(self.out_features, self.comm)
        with torch.no_grad():
            self.weight.copy_(full_weight[start:end])
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias[start:end])

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        require_last_dim(tensor, self.in_features, name="ColumnParallelLinear input")
        input_parallel = copy_to_tensor_parallel_region(tensor, self.comm)
        local_output = functional.linear(input_parallel, self.weight, self.bias)
        if self.gather_output:
            return gather_from_tensor_parallel_region(local_output, self.comm)
        return local_output


class RowParallelLinear(nn.Module):
    """Linear whose input features (weight columns) are split across ranks.

    Local parameter layout:
        weight: [out_features, in_features / TP]
        bias:   [out_features] and replicated on every rank

    Algorithm:
        local_x = x if input_is_parallel else Scatter_last_dim(x)
        partial_y = linear(local_x, local_weight, bias=None)
        y = g(partial_y)
        return y + replicated_bias

    Bias is added after AllReduce so it is not summed TP times.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        comm: Communicator,
        *,
        bias: bool = True,
        input_is_parallel: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        require_divisible(in_features, comm.world_size, name="in_features")
        self.in_features = in_features
        self.out_features = out_features
        self.local_in_features = in_features // comm.world_size
        self.comm = comm
        self.input_is_parallel = input_is_parallel

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(
            torch.empty(out_features, self.local_in_features, **factory_kwargs)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def load_full_weight(
        self, full_weight: torch.Tensor, full_bias: torch.Tensor | None = None
    ) -> None:
        """Load this rank's input-feature shard from an unsharded Linear."""

        expected_weight_shape = (self.out_features, self.in_features)
        if full_weight.shape != expected_weight_shape:
            raise ValueError(
                f"full_weight must have shape {expected_weight_shape}, "
                f"got {tuple(full_weight.shape)}"
            )
        if full_bias is not None and full_bias.shape != (self.out_features,):
            raise ValueError(
                f"full_bias must have shape ({self.out_features},), "
                f"got {tuple(full_bias.shape)}"
            )

        start, end = _local_shard_bounds(self.in_features, self.comm)
        with torch.no_grad():
            self.weight.copy_(full_weight[:, start:end])
            if self.bias is not None and full_bias is not None:
                self.bias.copy_(full_bias)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        expected = self.local_in_features if self.input_is_parallel else self.in_features
        require_last_dim(tensor, expected, name="RowParallelLinear input")
        local_input = (
            tensor
            if self.input_is_parallel
            else scatter_to_tensor_parallel_region(tensor, self.comm)
        )
        output = reduce_from_tensor_parallel_region(
            functional.linear(local_input, self.weight), self.comm
        )
        if self.bias is not None:
            output = output + self.bias
        return output


def _local_shard_bounds(total_size: int, comm: Communicator) -> tuple[int, int]:
    """Internal convenience wrapper for parameter-loading implementations."""

    return shard_bounds(total_size, comm.world_size, comm.rank)
