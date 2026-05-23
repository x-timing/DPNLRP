"""Validate PrivacyOverlap_Experiment tracking outputs."""

import argparse
import csv
import json
from pathlib import Path

from PrivacyOverlap_Experiment.config import TRAINING_CONFIG


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _as_float(row, key):
    return float(row[key])


def _as_int(row, key):
    return int(row[key])


def validate_output_dir(output_dir, min_lift=None):
    output_dir = Path(output_dir)
    tracking_dir = output_dir / "tracking"
    metadata_path = tracking_dir / "metadata.json"
    overlap_path = tracking_dir / "overlap_trace.csv"
    summary_path = tracking_dir / "overlap_summary.json"

    errors = []
    warnings = []

    if not output_dir.exists():
        errors.append(f"Output directory does not exist: {output_dir}")
    if not tracking_dir.exists():
        errors.append(f"Tracking directory does not exist: {tracking_dir}")
    if not metadata_path.exists():
        errors.append(f"Missing metadata: {metadata_path}")
    if not overlap_path.exists():
        errors.append(f"Missing overlap CSV: {overlap_path}")
    if not summary_path.exists():
        errors.append(f"Missing overlap summary JSON: {summary_path}")

    if errors:
        return errors, warnings, None

    metadata = _read_json(metadata_path)
    overlap_rows = _read_csv_rows(overlap_path)
    summary = _read_json(summary_path)

    if metadata.get("trace_steps_written", 0) <= 0:
        errors.append("metadata.trace_steps_written is 0; no paired traces were recorded.")
    if metadata.get("overlap_records_written", 0) <= 0:
        errors.append("metadata.overlap_records_written is 0; overlap was not measured.")
    if not overlap_rows:
        errors.append("overlap_trace.csv has no data rows.")

    bad_metric_rows = 0
    token_mismatch_rows = 0
    layer_ids = set()
    for row in overlap_rows:
        layer_ids.add(_as_int(row, "layer"))
        privacy_k = _as_int(row, "privacy_k")
        nonprivacy_k = _as_int(row, "nonprivacy_k")
        intersection = _as_int(row, "intersection")
        union = _as_int(row, "union")
        overlap_at_k = _as_float(row, "overlap_at_k")
        jaccard = _as_float(row, "jaccard")
        expected_random = _as_float(row, "expected_random_overlap_at_k")
        privacy_tokens = _as_int(row, "num_privacy_tokens")
        nonprivacy_tokens = _as_int(row, "num_nonprivacy_tokens")

        if (
            privacy_k <= 0
            or nonprivacy_k <= 0
            or intersection < 0
            or union <= 0
            or not (0.0 <= overlap_at_k <= 1.0)
            or not (0.0 <= jaccard <= 1.0)
            or not (0.0 <= expected_random <= 1.0)
        ):
            bad_metric_rows += 1
        if privacy_tokens != nonprivacy_tokens:
            token_mismatch_rows += 1

    if bad_metric_rows:
        errors.append(f"{bad_metric_rows} overlap rows contain invalid metric values.")
    if token_mismatch_rows:
        warnings.append(
            f"{token_mismatch_rows} overlap rows have unequal privacy/nonprivacy token counts."
        )

    expected_layers = int(metadata.get("num_layers", 0) or 0)
    if expected_layers > 0 and len(layer_ids) != expected_layers:
        warnings.append(
            f"Overlap rows cover {len(layer_ids)} layers, but metadata says {expected_layers} layers."
        )

    overall = summary.get("overall") or {}
    required_summary_keys = [
        "records",
        "mean_overlap_at_k",
        "mean_jaccard",
        "mean_expected_random_overlap_at_k",
        "mean_excess_overlap_at_k",
        "overlap_lift_vs_random",
    ]
    missing_summary_keys = [key for key in required_summary_keys if key not in overall]
    if missing_summary_keys:
        errors.append(f"Summary is missing keys: {missing_summary_keys}")
    elif min_lift is not None:
        lift = overall.get("overlap_lift_vs_random")
        if lift is None or float(lift) < float(min_lift):
            errors.append(
                f"overlap_lift_vs_random={lift} is below requested minimum {min_lift}."
            )

    report = {
        "output_dir": str(output_dir),
        "trace_steps_written": metadata.get("trace_steps_written"),
        "overlap_records_written": metadata.get("overlap_records_written"),
        "layers_covered": len(layer_ids),
        "overall": overall,
    }
    return errors, warnings, report


def main():
    parser = argparse.ArgumentParser(
        description="Validate PrivacyOverlap_Experiment tracking outputs."
    )
    parser.add_argument(
        "--output_dir",
        default=TRAINING_CONFIG["output_dir"],
        help="Experiment output directory. Defaults to TRAINING_CONFIG['output_dir'].",
    )
    parser.add_argument(
        "--min_lift",
        type=float,
        default=None,
        help="Optional minimum overlap_lift_vs_random required for success.",
    )
    args = parser.parse_args()

    errors, warnings, report = validate_output_dir(args.output_dir, min_lift=args.min_lift)
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)

    overall = report["overall"]
    print("PrivacyOverlap output validation passed.")
    print(f"  Output: {report['output_dir']}")
    print(f"  Trace steps: {report['trace_steps_written']}")
    print(f"  Overlap records: {report['overlap_records_written']}")
    print(f"  Layers covered: {report['layers_covered']}")
    print(f"  Mean Overlap@K: {overall['mean_overlap_at_k']:.6f}")
    print(f"  Random baseline: {overall['mean_expected_random_overlap_at_k']:.6f}")
    print(f"  Excess overlap: {overall['mean_excess_overlap_at_k']:.6f}")
    lift = overall.get("overlap_lift_vs_random")
    if lift is not None:
        print(f"  Lift vs random: {float(lift):.6f}")
    print(f"  Mean Jaccard: {overall['mean_jaccard']:.6f}")


if __name__ == "__main__":
    main()
