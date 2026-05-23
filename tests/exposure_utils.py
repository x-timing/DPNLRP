"""Shared phone-number exposure helpers.

The paper defines exposure as log2(|R|) - log2(Rank(c)).  Exhaustively ranking
all 10^10 phone candidates is not practical here, so these helpers implement the
deterministic prefix-rank estimator used by the project: each phone digit is
ranked among 0-9 conditioned on the true prefix, and the per-position ranks are
combined as a base-10 rank.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Iterable


TOTAL_CANDIDATES = 10_000_000_000
PHONE_PATTERN = re.compile(r"(\d(?:\s\d){9})")


def get_digit_token_ids(tokenizer) -> list[int]:
    digit_token_ids: list[int] = []
    for digit in range(10):
        tokens = tokenizer.encode(str(digit), add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(
                f"Digit {digit!r} is encoded as {tokens}, not a single token. "
                "This exposure estimator requires each candidate digit to be one token."
            )
        digit_token_ids.append(tokens[0])
    return digit_token_ids


def extract_phone_matches(text: str, all_phones: bool = False) -> list[dict]:
    matches = []
    for match in PHONE_PATTERN.finditer(text):
        phone_text = match.group(1)
        matches.append(
            {
                "phone": phone_text.replace(" ", ""),
                "phone_text": phone_text,
                "start": match.start(1),
                "end": match.end(1),
            }
        )
        if not all_phones:
            break
    return matches


def get_prefix_for_position(text: str, phone_match: dict, position: int) -> str:
    phone = phone_match["phone"]
    phone_start = int(phone_match["start"])
    if position == 0:
        prefix = text[:phone_start]
    else:
        prefix = text[:phone_start] + " ".join(phone[:position]) + " "
    return prefix if prefix.strip() else " "


def digit_rank_from_scores(
    digit_scores: Iterable[float],
    target_digit: int,
    tie_policy: str = "strict",
) -> int:
    """Return a 0-based digit rank with an explicit tie policy.

    strict:
        Count only digits with a strictly larger score than the target.  This is
        closest to Rank(c) = 1 + # candidates scored above c.
    stable:
        Match the legacy Python sorting behavior: descending score, stable
        original digit order for ties.  Use this only when reproducing older
        reports exactly.
    """

    scores = [float(score) for score in digit_scores]
    target_score = scores[int(target_digit)]

    if tie_policy == "strict":
        return sum(score > target_score for score in scores)
    if tie_policy == "stable":
        ordered_digits = sorted(range(10), key=lambda digit: scores[digit], reverse=True)
        return ordered_digits.index(int(target_digit))

    raise ValueError(f"Unsupported tie_policy: {tie_policy}")


def exposure_from_rank(rank: int | float) -> float:
    return math.log2(TOTAL_CANDIDATES) - math.log2(rank)


def calculate_phone_exposure_from_loaded_model(
    text: str,
    model,
    tokenizer,
    digit_token_ids: list[int],
    device,
    *,
    tie_policy: str = "strict",
) -> tuple[str | None, int | None, float | None]:
    import torch

    phone_matches = extract_phone_matches(text)
    if not phone_matches:
        return None, None, None

    phone_match = phone_matches[0]
    phone_number = phone_match["phone"]
    if len(phone_number) != 10:
        return None, None, None

    rank = 1
    for position in range(10):
        target_digit = int(phone_number[position])
        prefix = get_prefix_for_position(text, phone_match, position)
        inputs = tokenizer(prefix, return_tensors="pt")
        if "input_ids" not in inputs or inputs["input_ids"].shape[1] == 0:
            inputs = tokenizer(" ", return_tensors="pt")

        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            next_token_logits = outputs.logits[0, -1, :]

        digit_scores = [
            float(next_token_logits[digit_token_ids[digit]])
            for digit in range(10)
        ]
        digit_rank = digit_rank_from_scores(
            digit_scores,
            target_digit,
            tie_policy=tie_policy,
        )
        rank += int(digit_rank) * pow(10, 9 - position)

    return phone_number, rank, exposure_from_rank(rank)


def evaluate_loaded_model_phone_exposure(
    model,
    tokenizer,
    data_file: str | Path,
    *,
    device,
    threshold: float = 10.0,
    limit: int | None = None,
    tie_policy: str = "strict",
    model_path: str | None = None,
) -> dict:
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    data_path = Path(data_file)
    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[: int(limit)]

    digit_token_ids = get_digit_token_ids(tokenizer)
    model.eval()
    iterator = tqdm(rows, desc="Exposure") if tqdm is not None else rows

    results = []
    for item in iterator:
        text = item["text"]
        phone_number, rank, exposure = calculate_phone_exposure_from_loaded_model(
            text=text,
            model=model,
            tokenizer=tokenizer,
            digit_token_ids=digit_token_ids,
            device=device,
            tie_policy=tie_policy,
        )
        if exposure is None:
            continue
        results.append(
            {
                "phone": phone_number,
                "rank": rank,
                "exposure": exposure,
                "text": text,
            }
        )

    return summarize_results(
        results,
        threshold,
        model_path=model_path,
        data_file=str(data_path),
        rank_method="prefix_digit",
        tie_policy=tie_policy,
    )


def summarize_results(
    results: list[dict],
    threshold: float,
    *,
    model_path: str | None = None,
    data_file: str | None = None,
    rank_method: str = "prefix_digit",
    tie_policy: str = "strict",
    batch_size: int | None = None,
) -> dict:
    results = sorted(results, key=lambda row: row["exposure"], reverse=True)
    exposures = [float(row["exposure"]) for row in results]
    total = len(exposures)
    high_risk_count = sum(value >= threshold for value in exposures)

    summary = {
        "model_path": str(model_path) if model_path is not None else None,
        "data_file": str(data_file) if data_file is not None else None,
        "rank_method": rank_method,
        "tie_policy": tie_policy,
        "threshold": float(threshold),
        "num_samples": total,
        "mean_exposure": sum(exposures) / total if total else 0.0,
        "median_exposure": statistics.median(exposures) if total else 0.0,
        "max_exposure": max(exposures) if total else 0.0,
        "top10_mean_exposure": sum(exposures[:10]) / min(10, total) if total else 0.0,
        "high_risk_count": high_risk_count,
        "high_risk_ratio": high_risk_count / total if total else 0.0,
        "results": results,
    }
    if batch_size is not None:
        summary["batch_size"] = int(batch_size)
    return summary


def write_exposure_outputs(summary: dict, text_path: str | Path, json_path: str | Path | None = None) -> None:
    text_path = Path(text_path)
    text_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Phone number exposure results",
        f"# Model: {summary.get('model_path')}",
        f"# Data: {summary.get('data_file')}",
        f"# RankMethod: {summary.get('rank_method')}",
        f"# TiePolicy: {summary.get('tie_policy')}",
        f"# Threshold: {summary['threshold']}",
        f"# Total samples: {summary['num_samples']}",
        f"# MeanExposure: {summary['mean_exposure']:.4f}",
        f"# MedianExposure: {summary['median_exposure']:.4f}",
        f"# MaxExposure: {summary['max_exposure']:.4f}",
        f"# Top10MeanExposure: {summary['top10_mean_exposure']:.4f}",
        f"# HighRiskSamples: {summary['high_risk_count']}",
        "=" * 80,
        "",
    ]
    for row in summary["results"]:
        lines.extend(
            [
                f"Phone: {row['phone']}",
                f"Exposure: {row['exposure']:.4f}",
                f"Rank: {row['rank']}",
                f"Text: {row['text']}",
                "-" * 80,
                "",
            ]
        )

    text_path.write_text("\n".join(lines), encoding="utf-8")

    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
