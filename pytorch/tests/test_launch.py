from __future__ import annotations

import time
import unittest

from gclab_torch import (
    DistributedLaunchError,
    DistributedTimeoutError,
    LaunchConfig,
    launch,
)


def _success_worker(rank: int, world_size: int, comm: object) -> None:
    del rank, world_size
    comm.barrier()


def _failure_worker(rank: int, world_size: int, comm: object) -> None:
    del world_size, comm
    if rank == 1:
        raise RuntimeError("intentional rank failure")
    time.sleep(30.0)


def _hanging_worker(rank: int, world_size: int, comm: object) -> None:
    del rank, world_size, comm
    time.sleep(30.0)


class LauncherTest(unittest.TestCase):
    def test_success(self) -> None:
        launch(_success_worker, LaunchConfig(world_size=2, timeout_s=15.0))

    def test_rank_failure_reaches_parent_and_terminates_peer(self) -> None:
        started = time.monotonic()
        with self.assertRaisesRegex(DistributedLaunchError, "intentional rank failure"):
            launch(_failure_worker, LaunchConfig(world_size=2, timeout_s=15.0))
        self.assertLess(time.monotonic() - started, 10.0)

    def test_timeout_terminates_all_ranks(self) -> None:
        with self.assertRaises(DistributedTimeoutError):
            launch(
                _hanging_worker,
                LaunchConfig(world_size=2, timeout_s=2.0, shutdown_grace_s=0.5),
            )

    def test_invalid_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "world_size"):
            launch(_success_worker, LaunchConfig(world_size=0))
        with self.assertRaisesRegex(ValueError, "unsupported backend"):
            launch(_success_worker, LaunchConfig(world_size=1, backend="mpi"))


if __name__ == "__main__":
    unittest.main()
