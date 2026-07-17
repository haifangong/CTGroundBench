"""Minimal CT-GroundBench Task 1 evaluator (Python standard library only)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Any


HF_ROOT = "https://huggingface.co/datasets/haifan-gong/CTGroundBench/resolve/main"
DEFAULT_GROUND_TRUTH = f"{HF_ROOT}/data/task1/ground_truth/task1_expert_gold_500_en.jsonl"
DEFAULT_PREDICTIONS = f"{HF_ROOT}/results/openai_gpt_5_5/task1_predictions.json"
CLASSES = ("A", "B", "C")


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


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    aliases = {
        "1": "A",
        "A": "A",
        "GOLDEN_STANDARD": "A",
        "DIRECT_SUPPORT": "A",
        "2": "B",
        "B": "B",
        "PARTLY_RELATED": "B",
        "PARTIAL_SUPPORT": "B",
        "3": "C",
        "C": "C",
        "NOT_RELATED": "C",
        "NO_SUPPORT": "C",
    }
    return aliases.get(str(value).strip().upper().replace(" ", "_"))


def prediction_label(row: dict[str, Any]) -> str | None:
    prediction = row.get("prediction")
    if isinstance(prediction, dict):
        value = prediction.get("answer", prediction.get("label"))
    else:
        value = row.get("answer", row.get("label", prediction))
    return normalize_label(value)


def evaluate(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    truth = {
        str(row["sample_id"]): normalize_label(row.get("gold_label_code", row.get("human_label_code")))
        for row in ground_truth
    }
    predicted = {str(row["sample_id"]): prediction_label(row) for row in predictions if row.get("sample_id")}
    if len(truth) != len(ground_truth):
        raise ValueError("Duplicate sample_id in ground truth")

    confusion = {actual: {guess: 0 for guess in CLASSES} for actual in CLASSES}
    missing = 0
    correct = 0
    for sample_id, actual in truth.items():
        if actual not in CLASSES:
            raise ValueError(f"Invalid gold label for {sample_id}: {actual!r}")
        guess = predicted.get(sample_id)
        if guess not in CLASSES:
            missing += 1
            continue
        confusion[actual][guess] += 1
        correct += int(actual == guess)

    per_class = {}
    f1_values = []
    for label in CLASSES:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in CLASSES if actual != label)
        fn = sum(confusion[label][guess] for guess in CLASSES if guess != label)
        fn += sum(1 for sample_id, actual in truth.items() if actual == label and predicted.get(sample_id) not in CLASSES)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": sum(actual == label for actual in truth.values()),
        }

    return {
        "n_ground_truth": len(truth),
        "n_predictions": len(predicted),
        "n_missing_or_invalid": missing,
        "accuracy": round(correct / len(truth), 6),
        "macro_f1": round(sum(f1_values) / len(f1_values), 6),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CT-GroundBench Task 1 predictions.")
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS, help="Prediction JSON/JSONL path or URL")
    parser.add_argument("--ground-truth", default=DEFAULT_GROUND_TRUTH, help="Gold JSONL path or URL")
    args = parser.parse_args()
    metrics = evaluate(load_rows(args.ground_truth), load_rows(args.predictions))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
