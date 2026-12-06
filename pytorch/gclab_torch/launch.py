"""Bounded local multi-process launcher for Gloo/NCCL tests."""

from __future__ import annotations

import multiprocessing as mp
import queue
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TypeAlias

import torch.distributed as dist

from .comm import Communicator, TorchDistComm


Worker: TypeAlias = Callable[[int, int, Communicator], None]


@dataclass(frozen=True)
class LaunchConfig:
    world_size: int
    backend: str = "gloo"
    timeout_s: float = 30.0
    shutdown_grace_s: float = 1.0

    def validate(self) -> None:
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if self.backend not in {"gloo", "nccl"}:
            raise ValueError(f"unsupported backend: {self.backend}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.shutdown_grace_s < 0:
            raise ValueError("shutdown_grace_s must be non-negative")


class DistributedLaunchError(RuntimeError):
    """One or more ranks failed."""


class DistributedTimeoutError(TimeoutError):
    """The parent deadline expired before every rank completed."""


def _rank_entry(
    rank: int,
    world_size: int,
    backend: str,
    store_uri: str,
    process_group_timeout_s: float,
    worker: Worker,
    error_queue: object,
) -> None:
    try:
        dist.init_process_group(
            backend=backend,
            init_method=store_uri,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=process_group_timeout_s),
        )
        worker(rank, world_size, TorchDistComm())
    except BaseException:
        error_queue.put((rank, traceback.format_exc()))
        raise
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _stop_processes(processes: list[mp.Process], grace_s: float) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()

    deadline = time.monotonic() + grace_s
    for process in processes:
        remaining = max(0.0, deadline - time.monotonic())
        process.join(remaining)

    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        process.join()


def _drain_errors(error_queue: object) -> list[tuple[int, str]]:
    errors: list[tuple[int, str]] = []
    while True:
        try:
            errors.append(error_queue.get_nowait())
        except queue.Empty:
            return errors


def launch(worker: Worker, config: LaunchConfig) -> None:
    """Run one worker per rank and enforce a hard parent-side deadline."""

    config.validate()
    context = mp.get_context("spawn")
    error_queue = context.Queue()
    processes: list[mp.Process] = []

    with tempfile.TemporaryDirectory(prefix="gclab-dist-") as directory:
        store_uri = (Path(directory) / "store").resolve().as_uri()
        try:
            for rank in range(config.world_size):
                process = context.Process(
                    target=_rank_entry,
                    args=(
                        rank,
                        config.world_size,
                        config.backend,
                        store_uri,
                        config.timeout_s,
                        worker,
                        error_queue,
                    ),
                    name=f"gclab-rank-{rank}",
                )
                process.start()
                processes.append(process)

            deadline = time.monotonic() + config.timeout_s
            timed_out = False
            saw_failure = False
            while True:
                if all(not process.is_alive() for process in processes):
                    break
                if any(
                    process.exitcode is not None and process.exitcode != 0
                    for process in processes
                ):
                    saw_failure = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                for process in processes:
                    process.join(min(0.05, remaining))

            if timed_out or saw_failure:
                _stop_processes(processes, config.shutdown_grace_s)
            else:
                for process in processes:
                    process.join()

            errors = _drain_errors(error_queue)
            if timed_out:
                detail = "\n".join(f"rank {rank}:\n{tb}" for rank, tb in errors)
                suffix = f"\n{detail}" if detail else ""
                raise DistributedTimeoutError(
                    f"distributed launch exceeded {config.timeout_s:.3f}s{suffix}"
                )

            failed = [
                (rank, process.exitcode)
                for rank, process in enumerate(processes)
                if process.exitcode != 0
            ]
            if failed or errors:
                detail = "\n".join(f"rank {rank}:\n{tb}" for rank, tb in errors)
                raise DistributedLaunchError(
                    f"distributed ranks failed: {failed}" + (f"\n{detail}" if detail else "")
                )
        except BaseException:
            _stop_processes(processes, config.shutdown_grace_s)
            raise
        finally:
            error_queue.close()
            error_queue.join_thread()
