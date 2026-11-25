"""Plot M2 crossover and chunk sweeps as dependency-free SVG files."""

from __future__ import annotations

import argparse
import csv
import html
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

try:
    from schema import TypedRow, validate_rows
except ImportError:  # Imported as analysis.plot_allreduce.
    from analysis.schema import TypedRow, validate_rows


COLORS = {
    "ring": "#2563eb",
    "tree": "#dc2626",
    "double_tree": "#059669",
}


def load_results(csv_path: str | Path) -> list[TypedRow]:
    """Load one benchmark CSV and return strictly validated typed rows."""
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        return validate_rows(reader)


def _number(row: TypedRow, key: str) -> float:
    return float(row[key])


def _log_position(value: float, low: float, high: float) -> float:
    if low <= 0.0 or high <= 0.0 or value <= 0.0:
        raise ValueError("logarithmic plot values must be positive")
    if math.isclose(low, high):
        return 0.5
    return (math.log10(value) - math.log10(low)) / (
        math.log10(high) - math.log10(low)
    )


def _metric_label(value: float) -> str:
    units = ((1e9, "G"), (1e6, "M"), (1e3, "K"))
    for scale, suffix in units:
        if value >= scale:
            return f"{value / scale:g}{suffix}"
    return f"{value:g}"


def _polyline(points: Iterable[tuple[float, float]], color: str) -> str:
    encoded = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{encoded}" fill="none" stroke="{color}" '
        'stroke-width="2" stroke-linejoin="round"/>'
    )


def _render_panel(
    lines: list[str],
    x0: float,
    y0: float,
    width: float,
    height: float,
    title: str,
    series: dict[str, list[tuple[float, float]]],
    x_label: str,
    y_label: str,
) -> None:
    left, right, top, bottom = 58.0, 16.0, 38.0, 48.0
    plot_x = x0 + left
    plot_y = y0 + top
    plot_w = width - left - right
    plot_h = height - top - bottom
    values = [point for points in series.values() for point in points]
    if not values:
        return
    xmin = min(x for x, _ in values)
    xmax = max(x for x, _ in values)
    ymin = min(y for _, y in values)
    ymax = max(y for _, y in values)
    if math.isclose(ymin, ymax):
        ymin *= 0.8
        ymax *= 1.2

    escaped_title = html.escape(title)
    lines.append(
        f'<text x="{x0 + width / 2:.2f}" y="{y0 + 20:.2f}" '
        f'class="panel-title" text-anchor="middle">{escaped_title}</text>'
    )
    lines.append(
        f'<line x1="{plot_x:.2f}" y1="{plot_y + plot_h:.2f}" '
        f'x2="{plot_x + plot_w:.2f}" y2="{plot_y + plot_h:.2f}" class="axis"/>'
    )
    lines.append(
        f'<line x1="{plot_x:.2f}" y1="{plot_y:.2f}" x2="{plot_x:.2f}" '
        f'y2="{plot_y + plot_h:.2f}" class="axis"/>'
    )

    for fraction in (0.0, 0.5, 1.0):
        x_value = 10 ** (
            math.log10(xmin) + fraction * (math.log10(xmax) - math.log10(xmin))
        )
        x = plot_x + fraction * plot_w
        lines.append(
            f'<line x1="{x:.2f}" y1="{plot_y:.2f}" x2="{x:.2f}" '
            f'y2="{plot_y + plot_h:.2f}" class="grid"/>'
        )
        lines.append(
            f'<text x="{x:.2f}" y="{plot_y + plot_h + 17:.2f}" '
            f'class="tick" text-anchor="middle">{_metric_label(x_value)}</text>'
        )
        y_value = 10 ** (
            math.log10(ymin) + fraction * (math.log10(ymax) - math.log10(ymin))
        )
        y = plot_y + plot_h - fraction * plot_h
        lines.append(
            f'<line x1="{plot_x:.2f}" y1="{y:.2f}" '
            f'x2="{plot_x + plot_w:.2f}" y2="{y:.2f}" class="grid"/>'
        )
        lines.append(
            f'<text x="{plot_x - 7:.2f}" y="{y + 4:.2f}" '
            f'class="tick" text-anchor="end">{_metric_label(y_value)}</text>'
        )

    for name, points in sorted(series.items()):
        ordered = sorted(points)
        rendered = []
        for x_value, y_value in ordered:
            x = plot_x + _log_position(x_value, xmin, xmax) * plot_w
            y = plot_y + (1.0 - _log_position(y_value, ymin, ymax)) * plot_h
            rendered.append((x, y))
        color = COLORS.get(name, "#6b7280")
        lines.append(_polyline(rendered, color))
        for x, y in rendered:
            lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"/>')

    lines.append(
        f'<text x="{plot_x + plot_w / 2:.2f}" y="{y0 + height - 7:.2f}" '
        f'class="label" text-anchor="middle">{html.escape(x_label)}</text>'
    )
    lines.append(
        f'<text x="{x0 + 13:.2f}" y="{plot_y + plot_h / 2:.2f}" '
        f'class="label" text-anchor="middle" '
        f'transform="rotate(-90 {x0 + 13:.2f} {plot_y + plot_h / 2:.2f})">'
        f'{html.escape(y_label)}</text>'
    )


def _write_svg(
    panels: list[tuple[str, dict[str, list[tuple[float, float]]], str, str]],
    output_path: str | Path,
    title: str,
) -> None:
    if not panels:
        raise ValueError("no rows match this plot")
    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    panel_width, panel_height = 340, 280
    width = columns * panel_width
    header_height = 72
    height = header_height + rows * panel_height + 42
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:system-ui,sans-serif;fill:#111827}",
        ".title{font-size:20px;font-weight:700}.subtitle{font-size:12px;fill:#b91c1c}",
        ".panel-title{font-size:13px;font-weight:600}.tick{font-size:10px;fill:#4b5563}",
        ".label{font-size:11px;fill:#374151}.axis{stroke:#111827;stroke-width:1}",
        ".grid{stroke:#e5e7eb;stroke-width:1}",
        "</style>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.2f}" y="27" class="title" text-anchor="middle">'
        f'{html.escape(title)}</text>',
        f'<text x="{width / 2:.2f}" y="48" class="subtitle" text-anchor="middle">'
        "SIMULATED — alpha-beta/topology model, not hardware measurements</text>",
    ]
    for index, (panel_title, series, x_label, y_label) in enumerate(panels):
        column = index % columns
        row = index // columns
        _render_panel(
            lines,
            column * panel_width,
            header_height + row * panel_height,
            panel_width,
            panel_height,
            panel_title,
            series,
            x_label,
            y_label,
        )

    legend_y = height - 18
    names = sorted({name for _, series, _, _ in panels for name in series})
    legend_width = 120 * len(names)
    legend_x = (width - legend_width) / 2
    for index, name in enumerate(names):
        x = legend_x + index * 120
        color = COLORS.get(name, "#6b7280")
        lines.append(
            f'<line x1="{x:.2f}" y1="{legend_y:.2f}" x2="{x + 20:.2f}" '
            f'y2="{legend_y:.2f}" stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{x + 26:.2f}" y="{legend_y + 4:.2f}" class="label">'
            f'{html.escape(name)}</text>'
        )
    lines.append("</svg>")
    path = Path(output_path)
    if path.suffix.lower() != ".svg":
        raise ValueError("output path must end in .svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_crossover(table: list[TypedRow], output_path: str | Path) -> None:
    """Plot unchunked ring/tree latency by topology and rank count."""
    grouped: dict[tuple[str, int], dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in table:
        if int(row["chunk_bytes"]) != 0:
            continue
        context = (str(row["topology"]), int(row["nranks"]))
        grouped[context][str(row["algorithm"])].append(
            (_number(row, "bytes"), _number(row, "latency_us"))
        )
    panels = [
        (f"{topology}, p={nranks}", dict(series), "message bytes", "latency (us)")
        for (topology, nranks), series in sorted(grouped.items())
    ]
    _write_svg(panels, output_path, "M2 AllReduce algorithm crossover")


def plot_chunk_sweep(table: list[TypedRow], output_path: str | Path) -> None:
    """Plot latency and bus bandwidth against chunk size at the largest message."""
    target_bytes = max(int(row["bytes"]) for row in table)
    grouped: dict[
        tuple[str, int], dict[str, list[tuple[float, float]]]
    ] = defaultdict(lambda: defaultdict(list))
    grouped_bus: dict[
        tuple[str, int], dict[str, list[tuple[float, float]]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in table:
        if int(row["bytes"]) != target_bytes or int(row["chunk_bytes"]) <= 0:
            continue
        context = (str(row["topology"]), int(row["nranks"]))
        algorithm = str(row["algorithm"])
        grouped[context][algorithm].append(
            (_number(row, "chunk_bytes"), _number(row, "latency_us"))
        )
        grouped_bus[context][algorithm].append(
            (_number(row, "chunk_bytes"), _number(row, "busbw_GBps"))
        )
    panels: list[tuple[str, dict[str, list[tuple[float, float]]], str, str]] = []
    for topology, nranks in sorted(grouped):
        context = (topology, nranks)
        panels.append(
            (
                f"{topology}, p={nranks}, {target_bytes} B",
                dict(grouped[context]),
                "chunk bytes",
                "latency (us)",
            )
        )
        panels.append(
            (
                f"{topology}, p={nranks}, {target_bytes} B",
                dict(grouped_bus[context]),
                "chunk bytes",
                "busbw (GB/s)",
            )
        )
    _write_svg(panels, output_path, "M2 AllReduce chunk-size sweep")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="sim_allreduce_bench CSV")
    parser.add_argument("--crossover", type=Path, help="crossover SVG output")
    parser.add_argument("--chunks", type=Path, help="chunk sweep SVG output")
    args = parser.parse_args()
    table = load_results(args.csv)
    crossover = args.crossover or args.csv.with_suffix(".crossover.svg")
    chunks = args.chunks or args.csv.with_suffix(".chunks.svg")
    plot_crossover(table, crossover)
    plot_chunk_sweep(table, chunks)
    print(f"wrote {crossover}")
    print(f"wrote {chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
