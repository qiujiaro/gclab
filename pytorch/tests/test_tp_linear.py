"""Acceptance tests for the hand-written tensor-parallel linear layers."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from gclab_torch import LaunchConfig, TracingComm, launch
from gclab_torch.tp import (
    ColumnParallelLinear,
    RowParallelLinear,
    copy_to_tensor_parallel_region,
    gather_from_tensor_parallel_region,
    reduce_from_tensor_parallel_region,
    scatter_to_tensor_parallel_region,
)


_DTYPE = torch.float64


def _values(shape: tuple[int, ...], *, offset: float = 0.0) -> torch.Tensor:
    """Return deterministic, non-symmetric values with the requested shape."""

    count = 1
    for size in shape:
        count *= size
    return (torch.arange(count, dtype=_DTYPE).reshape(shape) + offset) / 17.0


def _linear(in_features: int, out_features: int) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, dtype=_DTYPE)
    with torch.no_grad():
        layer.weight.copy_(_values(tuple(layer.weight.shape), offset=-3.0))
        layer.bias.copy_(_values(tuple(layer.bias.shape), offset=2.0))
    return layer


def _slice(total: int, rank: int, world_size: int) -> slice:
    width = total // world_size
    return slice(rank * width, (rank + 1) * width)


def _f_worker(rank: int, world_size: int, comm: object) -> None:
    value = _values((2, 3), offset=float(rank)).requires_grad_()
    result = copy_to_tensor_parallel_region(value, comm)
    torch.testing.assert_close(result, value)

    local_gradient = torch.full_like(result, float(rank + 1))
    result.backward(local_gradient)
    expected = torch.full_like(value, world_size * (world_size + 1) / 2)
    torch.testing.assert_close(value.grad, expected)


def _g_worker(rank: int, world_size: int, comm: object) -> None:
    value = torch.full((2, 3), float(rank + 1), dtype=_DTYPE, requires_grad=True)
    result = reduce_from_tensor_parallel_region(value, comm)
    expected_sum = world_size * (world_size + 1) / 2
    torch.testing.assert_close(result, torch.full_like(result, expected_sum))

    local_gradient = _values(tuple(result.shape), offset=10.0 + rank)
    result.backward(local_gradient)
    torch.testing.assert_close(value.grad, local_gradient)


def _gather_scatter_worker(rank: int, world_size: int, comm: object) -> None:
    local_width = 3
    full_width = local_width * world_size

    local = torch.full(
        (2, local_width), float(rank + 1), dtype=_DTYPE, requires_grad=True
    )
    gathered = gather_from_tensor_parallel_region(local, comm)
    expected_gather = torch.cat(
        [torch.full_like(local, float(peer + 1)) for peer in range(world_size)],
        dim=-1,
    )
    torch.testing.assert_close(gathered, expected_gather)
    gather_gradient = _values((2, full_width), offset=4.0)
    gathered.backward(gather_gradient)
    torch.testing.assert_close(
        local.grad, gather_gradient[..., _slice(full_width, rank, world_size)]
    )

    full = _values((2, full_width), offset=7.0).requires_grad_()
    scattered = scatter_to_tensor_parallel_region(full, comm)
    torch.testing.assert_close(scattered, full[..., _slice(full_width, rank, world_size)])
    scatter_gradient = torch.full_like(scattered, float(rank + 1))
    scattered.backward(scatter_gradient)
    expected_scatter_gradient = torch.cat(
        [torch.full_like(scatter_gradient, float(peer + 1)) for peer in range(world_size)],
        dim=-1,
    )
    torch.testing.assert_close(full.grad, expected_scatter_gradient)


def _column_reference_worker(rank: int, world_size: int, comm: object) -> None:
    in_features = 8
    out_features = 4 * world_size
    reference = _linear(in_features, out_features)
    layer = ColumnParallelLinear(
        in_features, out_features, comm, gather_output=True, dtype=_DTYPE
    )
    layer.load_full_weight(reference.weight, reference.bias)

    source = _values((3, 7, in_features), offset=1.0)
    reference_input = source.clone().requires_grad_()
    parallel_input = source.clone().requires_grad_()
    output_gradient = _values((3, 7, out_features), offset=-5.0)

    reference_output = reference(reference_input)
    parallel_output = layer(parallel_input)
    torch.testing.assert_close(parallel_output, reference_output)
    reference_output.backward(output_gradient)
    parallel_output.backward(output_gradient)

    shard = _slice(out_features, rank, world_size)
    torch.testing.assert_close(parallel_input.grad, reference_input.grad)
    torch.testing.assert_close(layer.weight.grad, reference.weight.grad[shard])
    assert layer.bias is not None and reference.bias is not None
    torch.testing.assert_close(layer.bias.grad, reference.bias.grad[shard])


def _column_local_worker(rank: int, world_size: int, comm: object) -> None:
    in_features = 6
    out_features = 8
    reference = _linear(in_features, out_features)
    traced = TracingComm(comm)
    layer = ColumnParallelLinear(
        in_features, out_features, traced, gather_output=False, dtype=_DTYPE
    )
    layer.load_full_weight(reference.weight, reference.bias)

    source = _values((3, 5, in_features), offset=2.0)
    reference_input = source.clone().requires_grad_()
    parallel_input = source.clone().requires_grad_()
    full_gradient = _values((3, 5, out_features), offset=-2.0)
    shard = _slice(out_features, rank, world_size)

    reference_output = reference(reference_input)
    local_output = layer(parallel_input)
    assert local_output.shape == (3, 5, out_features // world_size)
    torch.testing.assert_close(local_output, reference_output[..., shard])
    reference_output.backward(full_gradient)
    local_output.backward(full_gradient[..., shard].contiguous())
    torch.testing.assert_close(parallel_input.grad, reference_input.grad)

    assert len(traced.records) == 1
    record = traced.records[0]
    assert record.op == "all_reduce"
    assert record.input_shape == tuple(source.shape)
    assert record.output_shape == tuple(source.shape)
    assert record.input_bytes == source.numel() * source.element_size()
    assert record.output_bytes == record.input_bytes


def _row_reference_worker(rank: int, world_size: int, comm: object) -> None:
    in_features = 4 * world_size
    out_features = 7
    reference = _linear(in_features, out_features)
    layer = RowParallelLinear(in_features, out_features, comm, dtype=_DTYPE)
    layer.load_full_weight(reference.weight, reference.bias)

    source = _values((3, 7, in_features), offset=3.0)
    reference_input = source.clone().requires_grad_()
    parallel_input = source.clone().requires_grad_()
    output_gradient = _values((3, 7, out_features), offset=-1.0)

    reference_output = reference(reference_input)
    parallel_output = layer(parallel_input)
    torch.testing.assert_close(parallel_output, reference_output)
    reference_output.backward(output_gradient)
    parallel_output.backward(output_gradient)

    shard = _slice(in_features, rank, world_size)
    torch.testing.assert_close(parallel_input.grad, reference_input.grad)
    torch.testing.assert_close(layer.weight.grad, reference.weight.grad[:, shard])
    assert layer.bias is not None and reference.bias is not None
    torch.testing.assert_close(layer.bias.grad, reference.bias.grad)


def _row_sharded_input_worker(rank: int, world_size: int, comm: object) -> None:
    in_features = 4 * world_size
    out_features = 5
    reference = _linear(in_features, out_features)
    replicated = RowParallelLinear(in_features, out_features, comm, dtype=_DTYPE)
    sharded = RowParallelLinear(
        in_features,
        out_features,
        comm,
        input_is_parallel=True,
        dtype=_DTYPE,
    )
    replicated.load_full_weight(reference.weight, reference.bias)
    sharded.load_full_weight(reference.weight, reference.bias)

    source = _values((2, 3, in_features), offset=6.0)
    full_input = source.clone().requires_grad_()
    shard = _slice(in_features, rank, world_size)
    local_input = source[..., shard].contiguous().requires_grad_()
    output_gradient = _values((2, 3, out_features), offset=8.0)

    replicated_output = replicated(full_input)
    sharded_output = sharded(local_input)
    torch.testing.assert_close(sharded_output, replicated_output)
    replicated_output.backward(output_gradient)
    sharded_output.backward(output_gradient)
    torch.testing.assert_close(local_input.grad, full_input.grad[..., shard])
    torch.testing.assert_close(sharded.weight.grad, replicated.weight.grad)
    assert sharded.bias is not None and replicated.bias is not None
    torch.testing.assert_close(sharded.bias.grad, replicated.bias.grad)


def _odd_dimensions_worker(rank: int, world_size: int, comm: object) -> None:
    del rank
    in_features = 4 * world_size
    out_features = 3 * world_size
    source = _values((3, 7, in_features))

    column = ColumnParallelLinear(
        in_features, out_features, comm, gather_output=True, dtype=_DTYPE
    )
    row = RowParallelLinear(in_features, 5, comm, dtype=_DTYPE)
    column_output = column(source)
    row_output = row(source)
    assert column_output.shape == (3, 7, out_features)
    assert row_output.shape == (3, 7, 5)
    (column_output.sum() + row_output.sum()).backward()


class _ShapeOnlyComm:
    rank = 0
    world_size = 2
    backend = "test"


class TensorParallelLinearTest(unittest.TestCase):
    def test_f_forward_identity_backward_all_reduce(self) -> None:
        launch(_f_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_g_forward_all_reduce_backward_identity(self) -> None:
        launch(_g_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_gather_and_scatter_are_autograd_conjugates(self) -> None:
        launch(_gather_scatter_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_column_parallel_matches_reference_forward_and_backward(self) -> None:
        for world_size in (1, 2, 4):
            with self.subTest(world_size=world_size):
                launch(
                    _column_reference_worker,
                    LaunchConfig(world_size=world_size, timeout_s=30.0),
                )

    def test_column_parallel_local_output_shape_and_payload(self) -> None:
        launch(_column_local_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_row_parallel_matches_reference_forward_and_backward(self) -> None:
        for world_size in (1, 2, 4):
            with self.subTest(world_size=world_size):
                launch(
                    _row_reference_worker,
                    LaunchConfig(world_size=world_size, timeout_s=30.0),
                )

    def test_row_parallel_accepts_already_sharded_input(self) -> None:
        launch(_row_sharded_input_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_odd_batch_and_sequence_dimensions(self) -> None:
        launch(_odd_dimensions_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_invalid_feature_partitions_fail_explicitly(self) -> None:
        comm = _ShapeOnlyComm()
        with self.assertRaisesRegex(ValueError, "out_features=7.*divisible"):
            ColumnParallelLinear(4, 7, comm)
        with self.assertRaisesRegex(ValueError, "in_features=7.*divisible"):
            RowParallelLinear(7, 4, comm)


if __name__ == "__main__":
    unittest.main()
