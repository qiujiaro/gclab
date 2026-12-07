"""Shape and partition validation shared by tensor-parallel layers."""

from __future__ import annotations

import torch


def require_divisible(value: int, divisor: int, *, name: str) -> None:
    """Require an even tensor-parallel partition."""

    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by TP size {divisor}")


def require_last_dim(tensor: torch.Tensor, expected: int, *, name: str) -> None:
    """Check the feature dimension consumed by a linear layer."""

    if tensor.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")
    if tensor.shape[-1] != expected:
        raise ValueError(
            f"{name} last dimension must be {expected}, got {tensor.shape[-1]} "
            f"for shape {tuple(tensor.shape)}"
        )


def shard_bounds(total_size: int, world_size: int, rank: int) -> tuple[int, int]:
    """Return the half-open slice owned by one rank."""

    require_divisible(total_size, world_size, name="total_size")
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is outside [0, {world_size})")
    shard_size = total_size // world_size
    start = rank * shard_size
    return start, start + shard_size
