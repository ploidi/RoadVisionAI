"""Prepare the Arcioni v1 device-held-out pothole and crack pilot."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from roadvision.audit import BOX_COLUMNS, FRAME_COLUMNS
from roadvision.fingerprints import fingerprints

DEVICES = {
    "train": "gopro",
    "validation": "samsung",
}
TARGET = {"pothole": 1, "crack": 2}


def capture_partition(filename):
    if re.fullmatch(r"vlcsnap[-_].+\.jpg", filename):
        return "train"
    if re.fullmatch(r"\d{8}_\d{6}\.jpg", filename):
        return "validation"
    raise ValueError(f"Unrecognized Arcioni capture filename: {filename}")


def analyze(source, images):
    classes = {entry["id"]: entry["name"] for entry in source["categories"]}
    frames = {entry["id"]: entry for entry in source["images"]}
    raw_splits = Counter(capture_partition(frame["file_name"]) for frame in frames.values())
    if raw_splits != {"train": 1907, "validation": 102}:
        raise ValueError(f"Unexpected device composition in Arcioni v1: {dict(raw_splits)}")

    annotations = {image_id: [] for image_id in frames}
    for annotation in source["annotations"]:
        annotations[annotation["image_id"]].append(annotation)

    excluded = {}
    eligible = {"train": [], "validation": []}
    for image_id, frame in sorted(frames.items(), key=lambda item: item[1]["file_name"]):
        name = frame["file_name"]
        raw_boxes = annotations[image_id]
        if not raw_boxes:
            excluded[name] = "missing_annotations"
            continue
        exact, dhash, size = fingerprints(images / name)
        width, height = size
        if size != (frame["width"], frame["height"]):
            raise ValueError(f"Image dimensions disagree with annotation: {name}")
        targets = []
        for row in raw_boxes:
            x, y, w, h = row["bbox"]
            if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                excluded[name] = "invalid_source_box"
                break
            label = classes[row["category_id"]]
            if label in TARGET:
                targets.append({
                    "id": row["id"], "image_id": image_id, "category_id": TARGET[label],
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                })
        else:
            eligible[capture_partition(name)].append((frame, targets, exact, dhash))

    partitions = {}
    # Preserve the held-out device when a duplicate spans both acquisition modes.
    seen = set()
    validation_hashes = [item[3] for item in eligible["validation"]]
    categories = [{"id": index, "name": name} for name, index in TARGET.items()]
    for split in ("validation", "train"):
        kept_frames = []
        kept_boxes = []
        for frame, targets, exact, dhash in eligible[split]:
            name = frame["file_name"]
            if exact in seen:
                excluded[name] = "identical_pixels"
                continue
            if split == "train" and any((dhash ^ other).bit_count() <= 4 for other in validation_hashes):
                excluded[name] = "possible_cross_device_duplicate"
                continue
            seen.add(exact)
            kept_frames.append(frame)
            kept_boxes.extend(targets)
        partitions[split] = {"images": kept_frames, "annotations": kept_boxes, "categories": categories}

    return partitions, excluded, raw_splits


def write_outputs(output, partitions, excluded, raw_splits):
    output.mkdir(parents=True, exist_ok=True)
    for split, dataset in partitions.items():
        (output / f"{split}.json").write_text(json.dumps(dataset), encoding="utf-8")

    with (output / "frames.csv").open("w", newline="", encoding="utf-8") as frames, (
        output / "boxes.csv"
    ).open("w", newline="", encoding="utf-8") as boxes:
        frame_writer, box_writer = csv.writer(frames), csv.writer(boxes)
        frame_writer.writerow(FRAME_COLUMNS)
        box_writer.writerow(BOX_COLUMNS)
        category_names = {index: name for name, index in TARGET.items()}
        for split, dataset in partitions.items():
            names = {frame["id"]: frame["file_name"] for frame in dataset["images"]}
            frame_writer.writerows(
                (name, DEVICES[split], split, "complete", "cleared") for name in names.values()
            )
            for row in dataset["annotations"]:
                x, y, width, height = row["bbox"]
                box_writer.writerow((
                    names[row["image_id"]], category_names[row["category_id"]],
                    x, y, x + width, y + height,
                ))

    summary = {
        "source_images": raw_splits,
        "partitions": {
            split: {
                "images": len(dataset["images"]),
                "empty_target_frames": len(dataset["images"])
                - len({box["image_id"] for box in dataset["annotations"]}),
                "boxes": Counter(
                    category_names[box["category_id"]] for box in dataset["annotations"]
                ),
            }
            for split, dataset in partitions.items()
        },
        "exclusion_counts": Counter(excluded.values()),
        "exclusions": excluded,
    }
    (output / "preparation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {key: val for key, val in summary.items() if key != "exclusions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted Arcioni folder with images and original COCO annotations")
    parser.add_argument("output", type=Path, help="Output folder for cleaned annotations and audit manifests")
    args = parser.parse_args()
    with (args.source / "annotations_coco.json").open(encoding="utf-8") as handle:
        source = json.load(handle)
    print(json.dumps(write_outputs(args.output, *analyze(source, args.source / "images")), indent=2))


if __name__ == "__main__":
    main()
