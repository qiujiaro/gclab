from __future__ import annotations

import unittest

import torch

from gclab_torch import LaunchConfig, TorchDistComm, TracingComm, launch


def _collective_worker(rank: int, world_size: int, comm: TorchDistComm) -> None:
    reduced = comm.all_reduce(torch.tensor([float(rank + 1)]))
    expected_sum = world_size * (world_size + 1) / 2
    torch.testing.assert_close(reduced, torch.tensor([expected_sum]))

    row = torch.tensor([[rank], [rank]], dtype=torch.int64)
    gathered = comm.all_gather(row, dim=1)
    expected_gather = torch.arange(world_size, dtype=torch.int64).repeat(2, 1)
    torch.testing.assert_close(gathered, expected_gather)

    width = 2 * world_size
    scatter_input = torch.arange(width, dtype=torch.float32) + rank
    scattered = comm.reduce_scatter(scatter_input, dim=0)
    fully_reduced = (
        torch.arange(width, dtype=torch.float32) * world_size
        + world_size * (world_size - 1) / 2
    )
    expected_scatter = fully_reduced.chunk(world_size)[rank]
    torch.testing.assert_close(scattered, expected_scatter)

    traced = TracingComm(comm)
    source = torch.ones(4, dtype=torch.float32)
    traced_result = traced.all_reduce(source)
    torch.testing.assert_close(traced_result, torch.full((4,), float(world_size)))
    record = traced.records[0]
    assert record.sequence == 0
    assert record.op == "all_reduce"
    assert record.input_bytes == 16
    assert record.output_bytes == 16
    assert record.input_shape == (4,)
    assert record.output_shape == (4,)
    assert record.dtype == "float32"


def _invalid_reduce_scatter_worker(
    rank: int, world_size: int, comm: TorchDistComm
) -> None:
    del rank
    if world_size == 1:
        return
    with unittest.TestCase().assertRaisesRegex(ValueError, "must be divisible"):
        comm.reduce_scatter(torch.ones(world_size + 1))


class CommunicatorTest(unittest.TestCase):
    def test_collectives_world_sizes_1_2_4(self) -> None:
        for world_size in (1, 2, 4):
            with self.subTest(world_size=world_size):
                launch(
                    _collective_worker,
                    LaunchConfig(world_size=world_size, timeout_s=30.0),
                )

    def test_reduce_scatter_rejects_nondivisible_dimension(self) -> None:
        launch(
            _invalid_reduce_scatter_worker,
            LaunchConfig(world_size=2, timeout_s=15.0),
        )


if __name__ == "__main__":
    unittest.main()
