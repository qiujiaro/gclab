"""Strict, dependency-free schema for Module-2 simulated benchmark rows."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import TypeAlias

REQUIRED_COLUMNS = (
    "mode",
    "collective",
    "algorithm",
    "topology",
    "nranks",
    "count",
    "bytes",
    "chunk_bytes",
    "latency_us",
    "algbw_GBps",
    "busbw_GBps",
)


TypedRow: TypeAlias = dict[str, str | int | float]


def _integer(value: object, column: str, row_number: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"row {row_number}: {column} must be an integer")
    if isinstance(value, int):
        return value
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"row {row_number}: {column} must be an integer")
    try:
        parsed = int(value, 10)
    except ValueError as error:
        raise ValueError(
            f"row {row_number}: {column} must be an integer"
        ) from error
    return parsed


def _number(value: object, column: str, row_number: int) -> float:
    if isinstance(value, bool):
        raise ValueError(f"row {row_number}: {column} must be a finite number")
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"row {row_number}: {column} must be a finite number"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"row {row_number}: {column} must be a finite number")
    return parsed


def validate_rows(rows: Iterable[Mapping[str, object]]) -> list[TypedRow]:
    """Validate and normalize benchmark rows for plotting.

    CSV strings become typed values. Columns are exact by design: silently
    accepting a newer or misspelled schema would make plots look plausible
    while using the wrong field.
    """
    normalized: list[TypedRow] = []
    expected = set(REQUIRED_COLUMNS)
    for row_number, row in enumerate(rows, start=2):  # CSV header is line 1.
        actual = set(row)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            details = []
            if missing:
                details.append("missing " + ",".join(missing))
            if extra:
                details.append("extra " + ",".join(extra))
            raise ValueError(f"row {row_number}: invalid columns ({'; '.join(details)})")

        mode = str(row["mode"])
        collective = str(row["collective"])
        algorithm = str(row["algorithm"])
        topology = str(row["topology"])
        if mode != "SIMULATED":
            raise ValueError(f"row {row_number}: mode must be SIMULATED")
        if collective != "allreduce":
            raise ValueError(f"row {row_number}: collective must be allreduce")
        if algorithm not in {"ring", "tree", "double_tree"}:
            raise ValueError(f"row {row_number}: unknown algorithm {algorithm!r}")
        if topology not in {"pcie_switch", "nvlink_mesh"}:
            raise ValueError(f"row {row_number}: unknown topology {topology!r}")

        nranks = _integer(row["nranks"], "nranks", row_number)
        count = _integer(row["count"], "count", row_number)
        byte_count = _integer(row["bytes"], "bytes", row_number)
        chunk_bytes = _integer(row["chunk_bytes"], "chunk_bytes", row_number)
        latency = _number(row["latency_us"], "latency_us", row_number)
        algbw = _number(row["algbw_GBps"], "algbw_GBps", row_number)
        busbw = _number(row["busbw_GBps"], "busbw_GBps", row_number)

        if nranks < 2:
            raise ValueError(f"row {row_number}: nranks must be at least 2")
        if count <= 0 or byte_count <= 0:
            raise ValueError(f"row {row_number}: count and bytes must be positive")
        if byte_count != count * 4:
            raise ValueError(f"row {row_number}: bytes must equal count * 4")
        if chunk_bytes < 0 or (chunk_bytes != 0 and chunk_bytes % 4 != 0):
            raise ValueError(
                f"row {row_number}: chunk_bytes must be zero or float-aligned"
            )
        if algorithm == "tree" and chunk_bytes != 0:
            raise ValueError(f"row {row_number}: tree does not accept chunking")
        if latency <= 0.0:
            raise ValueError(f"row {row_number}: latency_us must be positive")
        if algbw < 0.0 or busbw < 0.0:
            raise ValueError(f"row {row_number}: bandwidths must be non-negative")

        normalized.append(
            {
                "mode": mode,
                "collective": collective,
                "algorithm": algorithm,
                "topology": topology,
                "nranks": nranks,
                "count": count,
                "bytes": byte_count,
                "chunk_bytes": chunk_bytes,
                "latency_us": latency,
                "algbw_GBps": algbw,
                "busbw_GBps": busbw,
            }
        )
    if not normalized:
        raise ValueError("benchmark contains no data rows")
    return normalized
