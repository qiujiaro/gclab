"""Compare CUDA M3 benchmark baselines with a current measurement run.

The implementation is dependency-free so it can run on both the GPU host and
the CPU-only development machine. Input directories are searched recursively
for benchmark CSV files that use benchmark_common.h's measured-result schema.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TypeAlias


REQUIRED_COLUMNS = (
    "mode",
    "benchmark",
    "path",
    "src_device",
    "dst_device",
    "bytes",
    "pinned",
    "bidirectional",
    "streams",
    "iterations",
    "latency_us",
    "bandwidth_GBps",
    "gpu",
    "driver",
    "cuda",
    "timestamp",
)

KEY_COLUMNS = (
    "benchmark",
    "path",
    "src_device",
    "dst_device",
    "bytes",
    "pinned",
    "bidirectional",
    "streams",
    "iterations",
)

SUMMARY_COLUMNS = KEY_COLUMNS + (
    "sample_count",
    "median_latency_us",
    "min_latency_us",
    "max_latency_us",
    "latency_relative_range_percent",
    "median_bandwidth_GBps",
    "min_bandwidth_GBps",
    "max_bandwidth_GBps",
    "bandwidth_relative_range_percent",
)

COMPARISON_COLUMNS = KEY_COLUMNS + (
    "baseline_samples",
    "current_samples",
    "baseline_latency_us",
    "current_latency_us",
    "latency_change_percent",
    "baseline_bandwidth_GBps",
    "current_bandwidth_GBps",
    "bandwidth_change_percent",
    "baseline_variation_percent",
    "current_variation_percent",
    "status",
    "reason",
)

GENERATED_FILENAMES = {
    "baseline_summary.csv",
    "current_summary.csv",
    "comparison.csv",
    "summary.csv",
    "combined.csv",
}

Scalar: TypeAlias = str | int | float
Key: TypeAlias = tuple[str, str, int, int, int, int, int, int, int]


@dataclass(frozen=True)
class Measurement:
    key: Key
    latency_us: float
    bandwidth_GBps: float
    gpu: str
    driver: str
    cuda: str


@dataclass(frozen=True)
class Summary:
    key: Key
    sample_count: int
    median_latency_us: float
    min_latency_us: float
    max_latency_us: float
    latency_relative_range_percent: float
    median_bandwidth_GBps: float
    min_bandwidth_GBps: float
    max_bandwidth_GBps: float
    bandwidth_relative_range_percent: float

    @property
    def variation_percent(self) -> float:
        return max(
            self.latency_relative_range_percent,
            self.bandwidth_relative_range_percent,
        )


@dataclass(frozen=True)
class Dataset:
    files: tuple[Path, ...]
    measurements: tuple[Measurement, ...]
    gpu: str
    drivers: tuple[str, ...]
    cuda_versions: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    key: Key
    baseline: Summary | None
    current: Summary | None
    latency_change_percent: float | None
    bandwidth_change_percent: float | None
    status: str
    reason: str


def _integer(value: str, column: str, path: Path, line: int) -> int:
    try:
        return int(value, 10)
    except ValueError as error:
        raise ValueError(f"{path}:{line}: {column} must be an integer") from error


def _number(value: str, column: str, path: Path, line: int) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(
            f"{path}:{line}: {column} must be a finite number"
        ) from error
    if not math.isfinite(result):
        raise ValueError(f"{path}:{line}: {column} must be a finite number")
    return result


def _measurement(row: dict[str, str], path: Path, line: int) -> Measurement:
    if row["mode"] != "MEASURED":
        raise ValueError(f"{path}:{line}: mode must be MEASURED")
    if not row["benchmark"] or not row["path"] or not row["gpu"]:
        raise ValueError(f"{path}:{line}: benchmark, path, and gpu are required")

    src_device = _integer(row["src_device"], "src_device", path, line)
    dst_device = _integer(row["dst_device"], "dst_device", path, line)
    byte_count = _integer(row["bytes"], "bytes", path, line)
    pinned = _integer(row["pinned"], "pinned", path, line)
    bidirectional = _integer(row["bidirectional"], "bidirectional", path, line)
    streams = _integer(row["streams"], "streams", path, line)
    iterations = _integer(row["iterations"], "iterations", path, line)
    latency = _number(row["latency_us"], "latency_us", path, line)
    bandwidth = _number(row["bandwidth_GBps"], "bandwidth_GBps", path, line)
    if byte_count <= 0 or streams <= 0 or iterations <= 0:
        raise ValueError(
            f"{path}:{line}: bytes, streams, and iterations must be positive"
        )
    if pinned not in (0, 1) or bidirectional not in (0, 1):
        raise ValueError(f"{path}:{line}: flags must be 0 or 1")
    if latency <= 0.0 or bandwidth < 0.0:
        raise ValueError(
            f"{path}:{line}: latency must be positive and bandwidth non-negative"
        )

    key: Key = (
        row["benchmark"],
        row["path"],
        src_device,
        dst_device,
        byte_count,
        pinned,
        bidirectional,
        streams,
        iterations,
    )
    return Measurement(
        key,
        latency,
        bandwidth,
        row["gpu"],
        row["driver"],
        row["cuda"],
    )


def load_dataset(directory: str | Path) -> Dataset:
    """Load and validate all raw measured-result CSVs below a directory."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"input directory does not exist: {root}")

    files: list[Path] = []
    measurements: list[Measurement] = []
    for path in sorted(root.rglob("*.csv")):
        if path.name in GENERATED_FILENAMES:
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
                continue
            seen: set[Key] = set()
            file_measurements = []
            for line, row in enumerate(reader, start=2):
                measurement = _measurement(row, path, line)
                if measurement.key in seen:
                    raise ValueError(
                        f"{path}:{line}: duplicate benchmark configuration"
                    )
                seen.add(measurement.key)
                file_measurements.append(measurement)
        if file_measurements:
            files.append(path)
            measurements.extend(file_measurements)

    if not measurements:
        raise ValueError(f"no M3 benchmark CSV rows found below {root}")
    gpus = sorted({row.gpu for row in measurements})
    if len(gpus) != 1:
        raise ValueError(f"{root}: expected one GPU model, found {gpus}")
    return Dataset(
        tuple(files),
        tuple(measurements),
        gpus[0],
        tuple(sorted({row.driver for row in measurements})),
        tuple(sorted({row.cuda for row in measurements})),
    )


def _relative_range(values: list[float]) -> float:
    median = statistics.median(values)
    if median == 0.0:
        return 0.0 if min(values) == max(values) else math.inf
    return (max(values) - min(values)) / median * 100.0


def summarize(dataset: Dataset) -> dict[Key, Summary]:
    grouped: dict[Key, list[Measurement]] = defaultdict(list)
    for measurement in dataset.measurements:
        grouped[measurement.key].append(measurement)

    result = {}
    for key, rows in grouped.items():
        latencies = [row.latency_us for row in rows]
        bandwidths = [row.bandwidth_GBps for row in rows]
        result[key] = Summary(
            key,
            len(rows),
            statistics.median(latencies),
            min(latencies),
            max(latencies),
            _relative_range(latencies),
            statistics.median(bandwidths),
            min(bandwidths),
            max(bandwidths),
            _relative_range(bandwidths),
        )
    return result


def compare(
    baseline: dict[Key, Summary],
    current: dict[Key, Summary],
    *,
    min_samples: int,
    warn_percent: float,
    fail_percent: float,
    max_variation_percent: float,
    gpu_matches: bool = True,
) -> list[Comparison]:
    """Compare summaries, treating lower latency and higher bandwidth as better."""
    comparisons = []
    for key in sorted(set(baseline) | set(current)):
        old = baseline.get(key)
        new = current.get(key)
        latency_change = None
        bandwidth_change = None
        status = "PASS"
        reasons = []
        if old is None:
            status = "NEW"
            reasons.append("configuration is absent from baseline")
        elif new is None:
            status = "MISSING"
            reasons.append("configuration is absent from current results")
        else:
            latency_change = (
                new.median_latency_us / old.median_latency_us - 1.0
            ) * 100.0
            if old.median_bandwidth_GBps == 0.0:
                bandwidth_change = 0.0 if new.median_bandwidth_GBps == 0.0 else math.inf
            else:
                bandwidth_change = (
                    new.median_bandwidth_GBps / old.median_bandwidth_GBps - 1.0
                ) * 100.0

            if not gpu_matches:
                status = "INVALID"
                reasons.append("baseline and current GPU models differ")
            if old.sample_count < min_samples or new.sample_count < min_samples:
                status = "INVALID"
                reasons.append(f"fewer than {min_samples} samples")
            if old.variation_percent > max_variation_percent:
                status = "INVALID"
                reasons.append("baseline variation exceeds limit")
            if new.variation_percent > max_variation_percent:
                status = "INVALID"
                reasons.append("current variation exceeds limit")

            if status != "INVALID":
                regression = max(latency_change, -bandwidth_change)
                if regression > fail_percent:
                    status = "FAIL"
                    reasons.append(f"regression exceeds {fail_percent:g}%")
                elif regression > warn_percent:
                    status = "WARN"
                    reasons.append(f"regression exceeds {warn_percent:g}%")
        comparisons.append(
            Comparison(
                key,
                old,
                new,
                latency_change,
                bandwidth_change,
                status,
                "; ".join(reasons),
            )
        )
    return comparisons


def _key_dict(key: Key) -> dict[str, Scalar]:
    return dict(zip(KEY_COLUMNS, key, strict=True))


def _summary_dict(summary: Summary) -> dict[str, Scalar]:
    result = _key_dict(summary.key)
    for column in SUMMARY_COLUMNS[len(KEY_COLUMNS) :]:
        result[column] = getattr(summary, column)
    return result


def write_summary(path: Path, summaries: dict[Key, Summary]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for key in sorted(summaries):
            writer.writerow(_summary_dict(summaries[key]))


def _comparison_dict(comparison: Comparison) -> dict[str, Scalar]:
    old, new = comparison.baseline, comparison.current
    result = _key_dict(comparison.key)
    result.update(
        {
            "baseline_samples": old.sample_count if old else "",
            "current_samples": new.sample_count if new else "",
            "baseline_latency_us": old.median_latency_us if old else "",
            "current_latency_us": new.median_latency_us if new else "",
            "latency_change_percent": (
                comparison.latency_change_percent
                if comparison.latency_change_percent is not None
                else ""
            ),
            "baseline_bandwidth_GBps": (
                old.median_bandwidth_GBps if old else ""
            ),
            "current_bandwidth_GBps": new.median_bandwidth_GBps if new else "",
            "bandwidth_change_percent": (
                comparison.bandwidth_change_percent
                if comparison.bandwidth_change_percent is not None
                else ""
            ),
            "baseline_variation_percent": old.variation_percent if old else "",
            "current_variation_percent": new.variation_percent if new else "",
            "status": comparison.status,
            "reason": comparison.reason,
        }
    )
    return result


def write_comparisons(path: Path, comparisons: Iterable[Comparison]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        for comparison in comparisons:
            writer.writerow(_comparison_dict(comparison))


def _find(
    summaries: dict[Key, Summary],
    benchmark: str,
    path: str,
    *,
    byte_count: int | None = None,
    pinned: int | None = None,
    bidirectional: int | None = None,
    src: int | None = None,
    dst: int | None = None,
) -> Summary | None:
    matches = []
    for key, summary in summaries.items():
        values = _key_dict(key)
        if values["benchmark"] != benchmark or values["path"] != path:
            continue
        if byte_count is not None and values["bytes"] != byte_count:
            continue
        if pinned is not None and values["pinned"] != pinned:
            continue
        if bidirectional is not None and values["bidirectional"] != bidirectional:
            continue
        if src is not None and values["src_device"] != src:
            continue
        if dst is not None and values["dst_device"] != dst:
            continue
        matches.append(summary)
    return matches[0] if len(matches) == 1 else None


def _percent_ratio(numerator: float, denominator: float) -> float:
    return (numerator / denominator - 1.0) * 100.0


def _derived_metrics(summaries: dict[Key, Summary]) -> list[tuple[str, str]]:
    metrics = []
    memcpy_sizes = [key[4] for key in summaries if key[0] == "memcpy_bw"]
    if memcpy_sizes:
        largest = max(memcpy_sizes)
        for path in ("H2D", "D2H"):
            pageable = _find(
                summaries, "memcpy_bw", path, byte_count=largest, pinned=0
            )
            pinned = _find(
                summaries, "memcpy_bw", path, byte_count=largest, pinned=1
            )
            if pageable and pinned:
                uplift = _percent_ratio(
                    pinned.median_bandwidth_GBps,
                    pageable.median_bandwidth_GBps,
                )
                metrics.append(
                    (
                        f"Pinned {path} uplift at {largest} bytes",
                        f"{uplift:.2f}%",
                    )
                )

    p2p_sizes = [key[4] for key in summaries if key[0] == "p2p_bw"]
    if p2p_sizes:
        largest = max(p2p_sizes)
        forward = _find(
            summaries,
            "p2p_bw",
            "P2P",
            byte_count=largest,
            bidirectional=0,
            src=0,
            dst=1,
        )
        reverse = _find(
            summaries,
            "p2p_bw",
            "P2P",
            byte_count=largest,
            bidirectional=0,
            src=1,
            dst=0,
        )
        staged = _find(
            summaries,
            "p2p_bw",
            "HOST_STAGED",
            byte_count=largest,
            bidirectional=0,
            src=0,
            dst=1,
        )
        bidirectional = _find(
            summaries,
            "p2p_bw",
            "P2P",
            byte_count=largest,
            bidirectional=1,
            src=0,
            dst=1,
        )
        if forward and staged:
            metrics.append(
                (
                    f"P2P uplift at {largest} bytes",
                    f"{_percent_ratio(forward.median_bandwidth_GBps, staged.median_bandwidth_GBps):.2f}%",
                )
            )
        if forward and reverse:
            mean = statistics.mean(
                [forward.median_bandwidth_GBps, reverse.median_bandwidth_GBps]
            )
            asymmetry = abs(
                forward.median_bandwidth_GBps - reverse.median_bandwidth_GBps
            ) / mean * 100.0
            metrics.append(("P2P direction asymmetry", f"{asymmetry:.2f}%"))
            if bidirectional:
                scaling = bidirectional.median_bandwidth_GBps / mean
                metrics.append(("P2P bidirectional scaling", f"{scaling:.3f}x"))

    serial = _find(summaries, "stream_overlap", "SERIAL")
    independent = _find(summaries, "stream_overlap", "INDEPENDENT")
    dependent = _find(summaries, "stream_overlap", "EVENT_DEPENDENT")
    legacy = _find(summaries, "stream_overlap", "LEGACY_DEFAULT")
    if serial and independent:
        speedup = serial.median_latency_us / independent.median_latency_us
        reduction = (1.0 - independent.median_latency_us / serial.median_latency_us) * 100.0
        metrics.extend(
            [
                ("Independent overlap speedup", f"{speedup:.3f}x"),
                ("Independent latency reduction", f"{reduction:.2f}%"),
            ]
        )
    if independent and dependent:
        overhead = _percent_ratio(
            dependent.median_latency_us, independent.median_latency_us
        )
        metrics.append(("Event-dependent latency overhead", f"{overhead:.2f}%"))
    if serial and legacy:
        metrics.append(
            (
                "Legacy-default latency / serial latency",
                f"{legacy.median_latency_us / serial.median_latency_us:.3f}x",
            )
        )
    return metrics


def write_markdown(
    path: Path,
    baseline_dataset: Dataset,
    current_dataset: Dataset,
    current_summaries: dict[Key, Summary],
    comparisons: list[Comparison],
) -> None:
    counts = Counter(comparison.status for comparison in comparisons)
    lines = [
        "# CUDA M3 baseline comparison",
        "",
        "## Environment",
        "",
        "| Dataset | GPU | Driver | CUDA | Input files |",
        "|---|---|---|---|---:|",
        f"| Baseline | {baseline_dataset.gpu} | {', '.join(baseline_dataset.drivers)} | "
        f"{', '.join(baseline_dataset.cuda_versions)} | {len(baseline_dataset.files)} |",
        f"| Current | {current_dataset.gpu} | {', '.join(current_dataset.drivers)} | "
        f"{', '.join(current_dataset.cuda_versions)} | {len(current_dataset.files)} |",
        "",
        "## Status",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status in ("PASS", "WARN", "FAIL", "INVALID", "NEW", "MISSING"):
        lines.append(f"| {status} | {counts[status]} |")

    metrics = _derived_metrics(current_summaries)
    if metrics:
        lines.extend(["", "## Current derived metrics", "", "| Metric | Value |", "|---|---:|"])
        lines.extend(f"| {name} | {value} |" for name, value in metrics)

    noteworthy = [row for row in comparisons if row.status != "PASS"]
    lines.extend(["", "## Non-passing configurations", ""])
    if not noteworthy:
        lines.append("All configurations passed.")
    else:
        lines.extend(
            [
                "| Status | Benchmark | Path | Bytes | Latency change | Bandwidth change | Reason |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for row in noteworthy:
            values = _key_dict(row.key)
            latency = (
                f"{row.latency_change_percent:+.2f}%"
                if row.latency_change_percent is not None
                else "—"
            )
            bandwidth = (
                f"{row.bandwidth_change_percent:+.2f}%"
                if row.bandwidth_change_percent is not None
                else "—"
            )
            lines.append(
                f"| {row.status} | {values['benchmark']} | {values['path']} | "
                f"{values['bytes']} | {latency} | {bandwidth} | {row.reason} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_series(
    summaries: dict[Key, Summary], benchmark: str
) -> dict[str, list[tuple[int, Summary]]]:
    series: dict[str, list[tuple[int, Summary]]] = defaultdict(list)
    for key, summary in summaries.items():
        values = _key_dict(key)
        if values["benchmark"] != benchmark:
            continue
        path = str(values["path"])
        if benchmark == "memcpy_bw":
            memory = "pinned" if values["pinned"] else "pageable"
            label = path if path == "D2D" else f"{path} {memory}"
        else:
            direction = (
                "bidirectional"
                if values["bidirectional"]
                else f"{values['src_device']}→{values['dst_device']}"
            )
            label = f"{path} {direction}"
        series[label].append((int(values["bytes"]), summary))
    return series


def write_plots(
    output: Path,
    baseline: dict[Key, Summary],
    current: dict[Key, Summary],
) -> None:
    """Write optional matplotlib baseline/current comparison plots."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ValueError(
            "--plots requires matplotlib; install analysis/requirements.txt"
        ) from error

    for benchmark, filename, title in (
        ("memcpy_bw", "memcpy_bandwidth.png", "Memcpy bandwidth"),
        ("p2p_bw", "p2p_bandwidth.png", "P2P bandwidth"),
    ):
        old_series = _plot_series(baseline, benchmark)
        new_series = _plot_series(current, benchmark)
        if not old_series and not new_series:
            continue
        labels = sorted(set(old_series) | set(new_series))
        figure, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
        colors = plt.get_cmap("tab10")
        for index, label in enumerate(labels):
            color = colors(index % 10)
            for name, data, line_style, marker in (
                ("baseline", old_series.get(label, []), "--", "o"),
                ("current", new_series.get(label, []), "-", "s"),
            ):
                if not data:
                    continue
                ordered = sorted(data)
                axis.plot(
                    [byte_count for byte_count, _ in ordered],
                    [row.median_bandwidth_GBps for _, row in ordered],
                    label=f"{label} ({name})",
                    color=color,
                    linestyle=line_style,
                    marker=marker,
                    markersize=3,
                    linewidth=1.5,
                )
        axis.set_xscale("log", base=2)
        axis.set_xlabel("Transfer size (bytes)")
        axis.set_ylabel("Median bandwidth (GB/s)")
        axis.set_title(title)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8, ncols=2)
        figure.savefig(output / filename, dpi=160)
        plt.close(figure)

    order = ("SERIAL", "INDEPENDENT", "EVENT_DEPENDENT", "LEGACY_DEFAULT")
    old = {
        key[1]: row
        for key, row in baseline.items()
        if key[0] == "stream_overlap"
    }
    new = {
        key[1]: row
        for key, row in current.items()
        if key[0] == "stream_overlap"
    }
    paths = [path for path in order if path in old or path in new]
    if not paths:
        return

    positions = list(range(len(paths)))
    width = 0.38
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    axis.bar(
        [position - width / 2 for position in positions],
        [old[path].median_latency_us if path in old else math.nan for path in paths],
        width,
        label="baseline",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [new[path].median_latency_us if path in new else math.nan for path in paths],
        width,
        label="current",
    )
    axis.set_xticks(positions, [path.replace("_", "\n") for path in paths])
    axis.set_ylabel("Median latency (µs)")
    axis.set_title("Copy/compute overlap latency")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output / "stream_overlap_latency.png", dpi=160)
    plt.close(figure)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="baseline CSV directory")
    parser.add_argument("--current", required=True, help="current CSV directory")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--warn-percent", type=float, default=5.0)
    parser.add_argument("--fail-percent", type=float, default=10.0)
    parser.add_argument("--max-variation-percent", type=float, default=10.0)
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 1 for FAIL, INVALID, or MISSING results",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="generate PNG comparisons (requires matplotlib)",
    )
    args = parser.parse_args(argv)
    if args.min_samples <= 0:
        parser.error("--min-samples must be positive")
    if not 0.0 <= args.warn_percent <= args.fail_percent:
        parser.error("thresholds must satisfy 0 <= warn <= fail")
    if args.max_variation_percent < 0.0:
        parser.error("--max-variation-percent must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        baseline_dataset = load_dataset(args.baseline)
        current_dataset = load_dataset(args.current)
        baseline = summarize(baseline_dataset)
        current = summarize(current_dataset)
        comparisons = compare(
            baseline,
            current,
            min_samples=args.min_samples,
            warn_percent=args.warn_percent,
            fail_percent=args.fail_percent,
            max_variation_percent=args.max_variation_percent,
            gpu_matches=baseline_dataset.gpu == current_dataset.gpu,
        )

        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        write_summary(output / "baseline_summary.csv", baseline)
        write_summary(output / "current_summary.csv", current)
        write_comparisons(output / "comparison.csv", comparisons)
        write_markdown(
            output / "comparison.md",
            baseline_dataset,
            current_dataset,
            current,
            comparisons,
        )
        if args.plots:
            write_plots(output, baseline, current)
    except (OSError, ValueError) as error:
        print(f"analyze_m3: {error}", file=sys.stderr)
        return 2

    counts = Counter(row.status for row in comparisons)
    print(
        "wrote "
        f"{output / 'baseline_summary.csv'}, {output / 'current_summary.csv'}, "
        f"{output / 'comparison.csv'}, and {output / 'comparison.md'}"
    )
    print(
        "status: "
        + ", ".join(
            f"{status}={counts[status]}"
            for status in ("PASS", "WARN", "FAIL", "INVALID", "NEW", "MISSING")
        )
    )
    if args.fail_on_regression and any(
        row.status in {"FAIL", "INVALID", "MISSING"} for row in comparisons
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
