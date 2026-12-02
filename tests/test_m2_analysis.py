"""Unit tests for the M2 simulated AllReduce analysis pipeline."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.analyze_m2 import load_results, plot_chunk_sweep, plot_crossover
from analysis.schema import REQUIRED_COLUMNS, validate_rows


def row(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "mode": "SIMULATED",
        "collective": "allreduce",
        "algorithm": "ring",
        "topology": "pcie_switch",
        "nranks": "4",
        "count": "256",
        "bytes": "1024",
        "chunk_bytes": "0",
        "latency_us": "10.5",
        "algbw_GBps": "0.1",
        "busbw_GBps": "0.15",
    }
    result.update(overrides)
    return result


class SchemaTests(unittest.TestCase):
    def test_valid_rows_are_normalized(self) -> None:
        normalized = validate_rows([row()])
        self.assertEqual(normalized[0]["nranks"], 4)
        self.assertEqual(normalized[0]["latency_us"], 10.5)

    def test_columns_are_exact(self) -> None:
        missing = row()
        del missing["bytes"]
        with self.assertRaisesRegex(ValueError, "missing bytes"):
            validate_rows([missing])
        with self.assertRaisesRegex(ValueError, "extra surprise"):
            validate_rows([row(surprise="value")])

    def test_rejects_invalid_mode_units_and_values(self) -> None:
        for invalid in (
            row(mode="MEASURED"),
            row(bytes="1025"),
            row(latency_us="0"),
            row(busbw_GBps="nan"),
            row(algorithm="tree", chunk_bytes="4096"),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_rows([invalid])

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no data rows"):
            validate_rows([])


class PlotTests(unittest.TestCase):
    def test_csv_to_svg_pipeline(self) -> None:
        rows = [
            row(),
            row(algorithm="tree", latency_us="8"),
            row(algorithm="double_tree", latency_us="7"),
            row(chunk_bytes="256", latency_us="9", busbw_GBps="0.17"),
            row(chunk_bytes="512", latency_us="8", busbw_GBps="0.19"),
            row(
                algorithm="double_tree",
                chunk_bytes="256",
                latency_us="7.5",
                busbw_GBps="0.2",
            ),
            row(
                algorithm="double_tree",
                chunk_bytes="512",
                latency_us="7",
                busbw_GBps="0.21",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "m2.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            table = load_results(csv_path)
            crossover = root / "crossover.svg"
            chunks = root / "chunks.svg"
            plot_crossover(table, crossover)
            plot_chunk_sweep(table, chunks)
            for output in (crossover, chunks):
                content = output.read_text(encoding="utf-8")
                self.assertIn("<svg", content)
                self.assertIn("SIMULATED", content)
                self.assertIn("</svg>", content)


if __name__ == "__main__":
    unittest.main()
