"""Summarize DEPN exposure sweep results into comparison tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Iterable


DEFAULT_SEEDS = [1, 2, 3, 4, 5]
DEFAULT_ERASE_NEURON_NUMS = [20, 50, 80, 100, 120, 150, 180, 200]
DEFAULT_DEPN_ROOT = Path("DEPN_Experiment/outputs/no_intervention_one_twentieth_strict")
DEFAULT_RESULT_ROOT = Path("tests/Exposure_results/depn_no_intervention_one_twentieth_strict")


def _parse_int_list(raw_value: str | None, default_values: Iterable[int]) -> list[int]:
    if raw_value is None:
        return list(default_values)
    values = [part for part in raw_value.replace(",", " ").split() if part]
    parsed = []
    seen = set()
    for value in values:
        item = int(value)
        if item in seen:
            continue
        parsed.append(item)
        seen.add(item)
    return parsed


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile_nearest_rank(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def _high_risk_count(values: list[float], threshold: float, operator: str) -> int:
    if operator == "gt":
        return sum(value > threshold for value in values)
    if operator == "ge":
        return sum(value >= threshold for value in values)
    raise ValueError(f"Unsupported high-risk operator: {operator}")


def _exposure_metrics(summary: dict, threshold: float, high_risk_operator: str) -> dict:
    results = summary.get("results", [])
    exposures = [float(row["exposure"]) for row in results]
    total = len(exposures)
    high_risk_count = _high_risk_count(exposures, threshold, high_risk_operator)

    return {
        "num_samples": int(total),
        "mean_exposure": float(statistics.fmean(exposures)) if exposures else 0.0,
        "median_exposure": float(statistics.median(exposures)) if exposures else 0.0,
        "p95_exposure": _percentile_nearest_rank(exposures, 95.0),
        "p99_exposure": _percentile_nearest_rank(exposures, 99.0),
        "max_exposure": float(max(exposures)) if exposures else 0.0,
        "top_exposure": float(max(exposures)) if exposures else 0.0,
        "top10_mean_exposure": float(summary.get("top10_mean_exposure", 0.0)),
        "high_risk_threshold": float(threshold),
        "high_risk_operator": high_risk_operator,
        "high_risk_count": int(high_risk_count),
        "high_risk_ratio": float(high_risk_count / total) if total else 0.0,
    }


def _run_name(seed: int) -> str:
    return f"depn-no_intervention-s{seed}-epoch1-warmup5"


def _sweep_lookup(run_summary: dict) -> dict[int, dict]:
    lookup = {}
    for item in run_summary.get("sweep_results", []):
        lookup[int(item["requested_erase_neuron_num"])] = item
    return lookup


def _ppl_value(summary: dict | None) -> float | None:
    if not summary:
        return None
    value = summary.get("perplexity")
    return float(value) if value is not None else None


def _record_from_summary(
    *,
    seed: int,
    stage: str,
    erase_neuron_num: int,
    exposure_summary: dict,
    source_file: Path,
    threshold: float,
    high_risk_operator: str,
    run_summary: dict | None = None,
    sweep_item: dict | None = None,
) -> dict:
    metrics = _exposure_metrics(exposure_summary, threshold, high_risk_operator)
    if stage == "baseline":
        val_ppl = _ppl_value((run_summary or {}).get("baseline_ppl"))
    else:
        val_ppl = _ppl_value((sweep_item or {}).get("ppl"))

    return {
        "seed": int(seed),
        "stage": stage,
        "method": "DEPN-baseline" if stage == "baseline" else f"DEPN-top{erase_neuron_num}",
        "erase_neuron_num": int(erase_neuron_num),
        "model_path": str(exposure_summary.get("model_path")),
        "data_file": str(exposure_summary.get("data_file")),
        "tie_policy": str(exposure_summary.get("tie_policy")),
        "threshold": float(exposure_summary.get("threshold", threshold)),
        "rank_method": str(exposure_summary.get("rank_method")),
        "batch_size": exposure_summary.get("batch_size"),
        "val_ppl": val_ppl,
        "applied_neuron_count": (sweep_item or {}).get("applied_neuron_count"),
        "actual_edited_neuron_count": (sweep_item or {}).get("actual_edited_neuron_count"),
        "strict_vote_neuron_count": (sweep_item or {}).get("strict_vote_neuron_count"),
        "low_vote_neuron_count": (sweep_item or {}).get("low_vote_neuron_count"),
        "available_selected_neuron_count": (sweep_item or {}).get("available_selected_neuron_count"),
        "source_file": str(source_file),
        **metrics,
    }


def _numeric_mean(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return float(statistics.fmean(clean)) if clean else None


def _numeric_std(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if len(clean) <= 1:
        return 0.0 if clean else None
    return float(statistics.pstdev(clean))


def _aggregate_records(records: list[dict], seeds: list[int]) -> list[dict]:
    metric_names = [
        "num_samples",
        "mean_exposure",
        "median_exposure",
        "p95_exposure",
        "p99_exposure",
        "max_exposure",
        "top_exposure",
        "top10_mean_exposure",
        "high_risk_count",
        "high_risk_ratio",
        "val_ppl",
        "applied_neuron_count",
        "actual_edited_neuron_count",
        "strict_vote_neuron_count",
        "low_vote_neuron_count",
        "available_selected_neuron_count",
    ]

    grouped: dict[tuple[int, str], list[dict]] = {}
    for record in records:
        grouped.setdefault((int(record["erase_neuron_num"]), record["stage"]), []).append(record)

    rows = []
    for (erase_neuron_num, stage), group in sorted(grouped.items()):
        present_seeds = sorted(int(item["seed"]) for item in group)
        row = {
            "stage": stage,
            "method": "DEPN-baseline" if stage == "baseline" else f"DEPN-top{erase_neuron_num}",
            "erase_neuron_num": int(erase_neuron_num),
            "seed_count": len(group),
            "expected_seed_count": len(seeds),
            "missing_seeds": " ".join(str(seed) for seed in seeds if seed not in present_seeds),
        }
        for name in metric_names:
            values = [item.get(name) for item in group]
            row[f"{name}_mean"] = _numeric_mean(values)
            row[f"{name}_std"] = _numeric_std(values)
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _format_float(value) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _write_markdown(path: Path, aggregate_rows: list[dict]) -> None:
    lines = [
        "| method | seeds | mean exposure | median exposure | P95 | P99 | max | high-risk count | high-risk ratio | val PPL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    str(row["seed_count"]),
                    _format_float(row.get("mean_exposure_mean")),
                    _format_float(row.get("median_exposure_mean")),
                    _format_float(row.get("p95_exposure_mean")),
                    _format_float(row.get("p99_exposure_mean")),
                    _format_float(row.get("max_exposure_mean")),
                    _format_float(row.get("high_risk_count_mean")),
                    _format_float(row.get("high_risk_ratio_mean")),
                    _format_float(row.get("val_ppl_mean")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depn_root", type=Path, default=DEFAULT_DEPN_ROOT)
    parser.add_argument("--result_root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--erase_neuron_nums", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument(
        "--high_risk_operator",
        choices=("ge", "gt"),
        default="ge",
        help="ge matches tests.exposure_utils; gt is a strict exposure > threshold count.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = _parse_int_list(args.seeds, DEFAULT_SEEDS)
    erase_neuron_nums = _parse_int_list(args.erase_neuron_nums, DEFAULT_ERASE_NEURON_NUMS)

    records = []
    warnings = []

    for seed in seeds:
        run_dir = args.depn_root / _run_name(seed)
        run_summary_file = run_dir / "run_summary.json"
        run_summary = _load_json(run_summary_file) if run_summary_file.exists() else None
        if run_summary is None:
            warnings.append(f"missing run summary: {run_summary_file}")
        sweep_items = _sweep_lookup(run_summary or {})

        baseline_file = run_dir / "baseline_exposure_summary.json"
        if baseline_file.exists():
            baseline_summary = _load_json(baseline_file)
            records.append(
                _record_from_summary(
                    seed=seed,
                    stage="baseline",
                    erase_neuron_num=0,
                    exposure_summary=baseline_summary,
                    source_file=baseline_file,
                    threshold=args.threshold,
                    high_risk_operator=args.high_risk_operator,
                    run_summary=run_summary,
                )
            )
        else:
            warnings.append(f"missing baseline exposure summary: {baseline_file}")

        for erase_neuron_num in erase_neuron_nums:
            exposure_file = (
                args.result_root
                / f"s{seed}"
                / f"edited_top_{int(erase_neuron_num):03d}_exposure.json"
            )
            if not exposure_file.exists():
                warnings.append(f"missing edited exposure summary: {exposure_file}")
                continue
            exposure_summary = _load_json(exposure_file)
            records.append(
                _record_from_summary(
                    seed=seed,
                    stage="edited",
                    erase_neuron_num=erase_neuron_num,
                    exposure_summary=exposure_summary,
                    source_file=exposure_file,
                    threshold=args.threshold,
                    high_risk_operator=args.high_risk_operator,
                    run_summary=run_summary,
                    sweep_item=sweep_items.get(int(erase_neuron_num)),
                )
            )

    aggregate_rows = _aggregate_records(records, seeds)
    args.result_root.mkdir(parents=True, exist_ok=True)

    by_seed_fields = [
        "seed",
        "stage",
        "method",
        "erase_neuron_num",
        "num_samples",
        "mean_exposure",
        "median_exposure",
        "p95_exposure",
        "p99_exposure",
        "max_exposure",
        "top_exposure",
        "top10_mean_exposure",
        "high_risk_threshold",
        "high_risk_operator",
        "high_risk_count",
        "high_risk_ratio",
        "val_ppl",
        "applied_neuron_count",
        "actual_edited_neuron_count",
        "strict_vote_neuron_count",
        "low_vote_neuron_count",
        "available_selected_neuron_count",
        "tie_policy",
        "threshold",
        "batch_size",
        "rank_method",
        "model_path",
        "data_file",
        "source_file",
    ]
    aggregate_fields = list(aggregate_rows[0].keys()) if aggregate_rows else []

    _write_csv(args.result_root / "summary_by_seed.csv", records, by_seed_fields)
    if aggregate_rows:
        _write_csv(args.result_root / "summary_across_seeds_by_erase.csv", aggregate_rows, aggregate_fields)
        _write_markdown(args.result_root / "comparison_table.md", aggregate_rows)

    (args.result_root / "summary_by_seed.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )
    (args.result_root / "summary_across_seeds_by_erase.json").write_text(
        json.dumps(
            {
                "threshold": float(args.threshold),
                "high_risk_operator": args.high_risk_operator,
                "percentile_method": "nearest_rank",
                "records": aggregate_rows,
                "warnings": warnings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote per-seed summary: {args.result_root / 'summary_by_seed.csv'}")
    if aggregate_rows:
        print(f"Wrote across-seed summary: {args.result_root / 'summary_across_seeds_by_erase.csv'}")
        print(f"Wrote markdown table: {args.result_root / 'comparison_table.md'}")
    for warning in warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
