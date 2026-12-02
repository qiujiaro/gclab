"""Unit tests for CUDA M3 baseline/current comparison."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.analyze_m3 import (
    REQUIRED_COLUMNS,
    Summary,
    compare,
    load_dataset,
    summarize,
)


def row(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "mode": "MEASURED",
        "benchmark": "memcpy_bw",
        "path": "H2D",
        "src_device": "-1",
        "dst_device": "0",
        "bytes": "67108864",
        "pinned": "1",
        "bidirectional": "0",
        "streams": "1",
        "iterations": "50",
        "latency_us": "2500",
        "bandwidth_GBps": "26.8",
        "gpu": "NVIDIA L40S",
        "driver": "13.0",
        "cuda": "12.9",
        "timestamp": "2026-12-01T00:00:00Z",
    }
    result.update(overrides)
    return result


def summary(
    latency: float,
    bandwidth: float,
    *,
    samples: int = 3,
    variation: float = 1.0,
) -> Summary:
    key = ("memcpy_bw", "H2D", -1, 0, 67108864, 1, 0, 1, 50)
    return Summary(
        key,
        samples,
        latency,
        latency,
        latency * (1.0 + variation / 100.0),
        variation,
        bandwidth,
        bandwidth,
        bandwidth * (1.0 + variation / 100.0),
        variation,
    )


class DatasetTests(unittest.TestCase):
    def test_load_and_summarize_three_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, latency in enumerate((2400, 2500, 2600), start=1):
                path = root / f"memcpy_run{index}.csv"
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=REQUIRED_COLUMNS)
                    writer.writeheader()
                    writer.writerow(row(latency_us=latency))
            dataset = load_dataset(root)
            result = next(iter(summarize(dataset).values()))
            self.assertEqual(result.sample_count, 3)
            self.assertEqual(result.median_latency_us, 2500)
            self.assertEqual(result.latency_relative_range_percent, 8.0)

    def test_duplicate_configuration_in_one_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerows((row(), row()))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_dataset(path.parent)


class ComparisonTests(unittest.TestCase):
    def test_pass_and_fail_thresholds(self) -> None:
        old = summary(100.0, 20.0)
        passing = summary(103.0, 19.5)
        failing = summary(112.0, 17.5)
        common = {
            "min_samples": 3,
            "warn_percent": 5.0,
            "fail_percent": 10.0,
            "max_variation_percent": 10.0,
        }
        self.assertEqual(
            compare({old.key: old}, {passing.key: passing}, **common)[0].status,
            "PASS",
        )
        self.assertEqual(
            compare({old.key: old}, {failing.key: failing}, **common)[0].status,
            "FAIL",
        )

    def test_noisy_or_under_sampled_result_is_invalid(self) -> None:
        old = summary(100.0, 20.0)
        current = summary(100.0, 20.0, samples=2, variation=15.0)
        result = compare(
            {old.key: old},
            {current.key: current},
            min_samples=3,
            warn_percent=5.0,
            fail_percent=10.0,
            max_variation_percent=10.0,
        )[0]
        self.assertEqual(result.status, "INVALID")
        self.assertIn("fewer than 3 samples", result.reason)
        self.assertIn("variation exceeds", result.reason)


if __name__ == "__main__":
    unittest.main()
