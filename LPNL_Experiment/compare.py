"""Comparison helpers for LPNL and existing exposure reports."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable, List, Sequence


NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def _first_number(text: str, as_float: bool = False):
    match = NUMBER_RE.search(text)
    if not match:
        return None
    value = match.group(1)
    return float(value) if as_float else int(float(value))


def parse_legacy_exposure_report(path: str | Path) -> dict:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    header_lines = [line for line in lines if line.startswith("#")]

    threshold = _first_number(header_lines[1], as_float=True) if len(header_lines) > 1 else None
    total_samples = _first_number(header_lines[2]) if len(header_lines) > 2 else None
    mean_exposure = _first_number(header_lines[3], as_float=True) if len(header_lines) > 3 else None
    high_risk_count = _first_number(header_lines[4]) if len(header_lines) > 4 else None

    return {
        "source": str(path),
        "threshold": threshold,
        "num_samples": total_samples,
        "mean_exposure": mean_exposure,
        "high_risk_count": high_risk_count,
        "high_risk_ratio": (high_risk_count / total_samples) if total_samples else None,
        "format": "legacy_text",
    }


def load_exposure_summary(path: str | Path) -> dict:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "source": str(path),
            "threshold": data.get("threshold"),
            "num_samples": data.get("num_samples"),
            "mean_exposure": data.get("mean_exposure"),
            "high_risk_count": data.get("high_risk_count"),
            "high_risk_ratio": data.get("high_risk_ratio"),
            "format": "json",
        }
    return parse_legacy_exposure_report(path)


def write_comparison_table(rows: Sequence[dict], output_file: str | Path) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "label",
        "mean_exposure",
        "high_risk_count",
        "high_risk_ratio",
        "num_samples",
        "source",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in headers})


def write_markdown_summary(rows: Sequence[dict], output_file: str | Path) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Exposure comparison",
        "",
        "| Label | Mean exposure | High-risk | High-risk ratio | Samples |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {label} | {mean:.4f} | {high} | {ratio:.4f} | {n} |".format(
                label=row.get("label", "unknown"),
                mean=float(row.get("mean_exposure") or 0.0),
                high=int(row.get("high_risk_count") or 0),
                ratio=float(row.get("high_risk_ratio") or 0.0),
                n=int(row.get("num_samples") or 0),
            )
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

