# CT-GroundBench evaluation

This repository contains the smallest standalone evaluators for the two
[CT-GroundBench](https://huggingface.co/datasets/haifan-gong/CTGroundBench)
tasks. Both scripts use only the Python standard library.

## Quick start

Python 3.10 or newer is recommended. Running a script without arguments
downloads the public expert gold standard and the released GPT-5.5 predictions
from Hugging Face:

```bash
python task1_test.py
python task2_test.py
```

If the Hugging Face dataset is private or gated, first set a read-enabled
`HF_TOKEN` environment variable. No token is needed when the dataset is public.

Evaluate your own files with:

```bash
python task1_test.py --predictions my_task1_predictions.json
python task2_test.py --predictions my_task2_predictions.json
```

Use `--ground-truth PATH_OR_URL` to override the default Hugging Face ground
truth.

## Task 1 prediction format

Task 1 predicts whether a report finding provides direct support (`A`), partial
support (`B`), or no support (`C`) for a phenotype. The evaluator accepts a JSON
list, JSONL, or an official result object with a top-level `results` list.

```json
[
  {"sample_id": "C50_001-01", "answer": "A"},
  {"sample_id": "C50_001-02", "answer": "B"}
]
```

Labels may also be placed in `prediction.answer` or `prediction.label`. The
script reports accuracy, macro F1, and per-class precision, recall, and F1
against the 500-case expert-confirmed gold standard.

## Task 2 prediction format

Task 2 predicts an attenuation interval and region multiplicity for each of
3,020 unique normalized report findings. Predictions are mapped to 3,517
segmentation-derived references by `normalized_observation`.

```json
[
  {
    "sample_id": "train:train_1741_b_2.nii.gz:0",
    "normalized_observation": "irregularly circumscribed nodular consolidation area adjacent to the diaphragm in the basal segment of the lower lobe of the right lung",
    "min_hu": -1000,
    "max_hu": 200,
    "region_count": "single"
  }
]
```

The three prediction fields may alternatively be nested under `prediction`.
The evaluator reports matched coverage, region-count accuracy, mean interval
intersection over union, and mean HU boundary absolute error.

## Data and citation

Benchmark inputs, expert gold labels, image-derived references, and released
model predictions are available from
[haifan-gong/CTGroundBench](https://huggingface.co/datasets/haifan-gong/CTGroundBench).
Please follow the dataset card for provenance, license, and citation details.
