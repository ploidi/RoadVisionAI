"""Measure size, localization, and confidence on the frozen SSDLite pilot."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from roadvision.baseline import CocoFrames, load_checkpoint, predict
from roadvision.metrics import iou

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("training_sample", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = args.checkpoint_dir
    model, threshold = load_checkpoint(run / "model.pt", torch.device("cpu"))
    outputs = {}
    for split, manifest in (
        ("seen_training_sample", args.training_sample),
        ("phone_validation", args.validation),
    ):
        dataset = CocoFrames(args.images, manifest)
        predictions = predict(model, dataset, torch.device("cpu"), 4)
        by_image = defaultdict(list)
        for box in predictions:
            by_image[box["image_id"]].append(box)
        image_index = {frame["id"]: frame for frame in dataset.data["images"]}
        report = {}
        for category in dataset.data["categories"]:
            cid = category["id"]
            ground_truth = [box for box in dataset.data["annotations"] if box["category_id"] == cid]
            projected_short_sides = []
            overlaps = []
            for gt in ground_truth:
                frame = image_index[gt["image_id"]]
                _, _, w, h = gt["bbox"]
                projected_short_sides.append(min(w * 320 / frame["width"], h * 320 / frame["height"]))
                detections = by_image[gt["image_id"]]
                any_class = max((iou(gt["bbox"], item["bbox"]) for item in detections), default=0.0)
                same_class = max((iou(gt["bbox"], item["bbox"]) for item in detections
                                  if item["category_id"] == cid), default=0.0)
                above_threshold = max((iou(gt["bbox"], item["bbox"]) for item in detections
                                       if item["category_id"] == cid and item["score"] >= threshold), default=0.0)
                overlaps.append((any_class, same_class, above_threshold))
            report[category["name"]] = {
                "ground_truth_boxes": len(ground_truth),
                "projected_median_short_side_px": statistics.median(projected_short_sides),
                "projected_short_side_under_16px": sum(size < 16 for size in projected_short_sides),
                "any_class_iou_50_candidates": sum(values[0] >= 0.5 for values in overlaps),
                "same_class_iou_50_at_model_floor": sum(values[1] >= 0.5 for values in overlaps),
                "same_class_iou_50_at_validation_threshold": sum(values[2] >= 0.5 for values in overlaps),
                "same_class_predictions_at_validation_threshold": sum(
                    row["score"] >= threshold and row["category_id"] == cid for row in predictions
                ),
            }
        outputs[split] = {"images": len(dataset), "classes": report}
    (run / "diagnosis.json").write_text(json.dumps(outputs, indent=2))
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
