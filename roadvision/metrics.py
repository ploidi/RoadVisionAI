"""Confidence-threshold metrics for axis-aligned road defect boxes."""

import contextlib
import io
from collections import defaultdict


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union else 0.0


def threshold_metrics(dataset, predictions, confidence):
    result = {}
    for category in dataset["categories"]:
        category_id = category["id"]
        matches = defaultdict(list)
        for gt in dataset["annotations"]:
            if gt["category_id"] == category_id:
                matches[gt["image_id"]].append(gt["bbox"])
        support = sum(map(len, matches.values()))
        tp = fp = 0
        for prediction in sorted(predictions, key=lambda row: -row["score"]):
            if prediction["category_id"] != category_id or prediction["score"] < confidence:
                continue
            boxes = matches[prediction["image_id"]]
            overlaps = [iou(prediction["bbox"], box) for box in boxes]
            if overlaps and max(overlaps) >= 0.5:
                boxes.pop(overlaps.index(max(overlaps)))
                tp += 1
            else:
                fp += 1
        fn = support - tp
        result[category["name"]] = {
            "tp": tp, "fp": fp, "fn": fn, "support": support,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if support else None,
        }
    return result


def select_threshold(dataset, predictions):
    trials = [(value / 100, threshold_metrics(dataset, predictions, value / 100))
              for value in range(5, 100, 5)]
    return max(trials, key=lambda trial: sum(row["f1"] or 0 for row in trial[1].values()))


def coco_metrics(dataset, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    categories = [item["id"] for item in dataset["categories"]]
    ground_truth = COCO()
    ground_truth.dataset = {"info": {}, **dataset}
    results = [row.copy() for row in predictions if row["category_id"] in categories]
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth.createIndex()
        if results:
            detections = ground_truth.loadRes(results)
        else:
            detections = COCO()
            detections.dataset = {**ground_truth.dataset, "annotations": []}
            detections.createIndex()
        evaluation = COCOeval(ground_truth, detections, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return {"map_50_95": float(evaluation.stats[0]), "map_50": float(evaluation.stats[1])}
