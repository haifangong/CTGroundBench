"""Minimal CT-GroundBench Task 2 evaluator (Python standard library only)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any


HF_ROOT = "https://huggingface.co/datasets/haifan-gong/CTGroundBench/resolve/main"
DEFAULT_GROUND_TRUTH = f"{HF_ROOT}/data/task2/ground_truth/task2_ground_truth_3517.jsonl"
DEFAULT_PREDICTIONS = f"{HF_ROOT}/results/openai_gpt_5_5/task2_predictions.json"
REGION_LABELS = {"single", "multiple", "unknown"}


def read_text(source: str) -> str:
    if source.startswith(("http://", "https://")):
        request = urllib.request.Request(source)
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request) as response:  # noqa: S310 - explicit user source
            return response.read().decode("utf-8")
    return Path(source).read_text(encoding="utf-8")


def load_rows(source: str) -> list[dict[str, Any]]:
    text = read_text(source).strip()
    if not text:
        return []
    if not source.split("?", 1)[0].lower().endswith(".jsonl"):
        payload = json.loads(text)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            return payload["results"]
        return [payload]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def extract_prediction(row: dict[str, Any]) -> dict[str, Any] | None:
    value = row.get("prediction", row)
    if not isinstance(value, dict):
        return None
    try:
        lower = float(value["min_hu"])
        upper = float(value["max_hu"])
    except (KeyError, TypeError, ValueError):
        return None
    if lower > upper:
        lower, upper = upper, lower
    region = normalize_text(value.get("region_count"))
    if region not in REGION_LABELS:
        return None
    return {"min_hu": lower, "max_hu": upper, "region_count": region}


def interval_iou(pred_min: float, pred_max: float, gt_min: float, gt_max: float) -> float:
    intersection = max(0.0, min(pred_max, gt_max) - max(pred_min, gt_min))
    union = max(pred_max, gt_max) - min(pred_min, gt_min)
    return intersection / union if union else float(pred_min == gt_min and pred_max == gt_max)


def evaluate(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    by_id: dict[str, dict[str, Any]] = {}
    by_sentence: dict[str, dict[str, Any]] = {}
    for row in predictions:
        value = extract_prediction(row)
        if value is None:
            continue
        if row.get("sample_id"):
            by_id[str(row["sample_id"])] = value
        sentence = normalize_text(row.get("normalized_observation", row.get("observation")))
        if sentence:
            by_sentence[sentence] = value

    scored = 0
    region_correct = 0
    iou_sum = 0.0
    mae_sum = 0.0
    for row in ground_truth:
        sample_id = str(row.get("sample_id", ""))
        sentence = normalize_text(row.get("normalized_observation", row.get("observation")))
        prediction = by_id.get(sample_id) or by_sentence.get(sentence)
        if prediction is None:
            continue
        gt_min = float(row["gt_p1"])
        gt_max = float(row["gt_p99"])
        scored += 1
        region_correct += int(prediction["region_count"] == normalize_text(row["region_label"]))
        iou_sum += interval_iou(prediction["min_hu"], prediction["max_hu"], gt_min, gt_max)
        mae_sum += (abs(prediction["min_hu"] - gt_min) + abs(prediction["max_hu"] - gt_max)) / 2.0

    if not scored:
        raise ValueError("No predictions could be matched to the ground truth")
    return {
        "n_ground_truth_instances": len(ground_truth),
        "n_scored_instances": scored,
        "coverage": round(scored / len(ground_truth), 6),
        "region_count_accuracy": round(region_correct / scored, 6),
        "mean_interval_iou": round(iou_sum / scored, 6),
        "boundary_mae_hu": round(mae_sum / scored, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CT-GroundBench Task 2 predictions.")
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, help="Prediction JSON/JSONL path or URL")
    parser.add_argument("--ground-truth", default=DEFAULT_GROUND_TRUTH, help="Ground-truth JSONL path or URL")
    args = parser.parse_args()
    metrics = evaluate(load_rows(args.ground_truth), load_rows(args.predictions))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
