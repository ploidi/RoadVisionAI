"""Build the Arcioni + RDD2022 Faster R-CNN experiment manifests."""

import argparse
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from roadvision.fingerprints import fingerprints

CLASSES = [{"id": 1, "name": "pothole"}, {"id": 2, "name": "crack"}]
RDD_TARGETS = {"D40": 1, "D00": 2, "D10": 2, "D20": 2}


class Partition:
    def __init__(self, output, name):
        self.output = output
        self.name = name
        self.dataset = {"images": [], "annotations": [], "categories": CLASSES}
        self.sources = Counter()
        self.excluded = Counter()
        self.hashes = []

    def add(self, archive, source, name, payload, boxes, references):
        exact, distance, (width, height) = fingerprints(io.BytesIO(payload))
        key = (exact, width, height)
        if any(key == ref[0] or (distance ^ ref[1]).bit_count() <= 4 for ref in references):
            self.excluded["reference_duplicate_candidate"] += 1
            return
        if any(key == ref[0] for ref in self.hashes):
            self.excluded["exact_duplicate"] += 1
            return
        image_id = len(self.dataset["images"]) + 1
        filename = f"{source}-{name}"
        for category, x, y, w, h in boxes:
            if not (0 <= x < x + w <= width + 1e-7 and 0 <= y < y + h <= height + 1e-7):
                self.excluded["invalid_geometry"] += 1
                return
        self.dataset["images"].append({
            "id": image_id, "file_name": filename, "width": width, "height": height,
        })
        for category, x, y, w, h in boxes:
            self.dataset["annotations"].append({
                "id": len(self.dataset["annotations"]) + 1, "image_id": image_id,
                "category_id": category, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
            })
        self.hashes.append((key, distance))
        self.sources[source] += 1
        archive.writestr(f"data/images/{filename}", payload)

    def save(self):
        path = self.output / f"{self.name}.json"
        payload = json.dumps(self.dataset).encode()
        path.write_bytes(payload)
        summary = {
            "sources": self.sources, "excluded": self.excluded,
            "images": len(self.dataset["images"]),
            "boxes": Counter(row["category_id"] for row in self.dataset["annotations"]),
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
        }
        (self.output / f"{self.name}-summary.json").write_text(json.dumps(summary, indent=2))
        print(self.name, json.dumps(summary), flush=True)


def add_arcioni(partition, archive, args, split, references=()):
    source = json.loads((args.arcioni / f"{split}.json").read_text())
    frames = source["images"]
    if split == "train":
        frames = random.Random(2400).sample(frames, 640 if args.final else 320)
    boxes = {}
    for row in source["annotations"]:
        boxes.setdefault(row["image_id"], []).append((row["category_id"], *row["bbox"]))
    with ZipFile(args.original) as original:
        for frame in frames:
            name = frame["file_name"]
            partition.add(archive, "Italy", name, original.read(f"data/images/{name}"),
                          boxes.get(frame["id"], ()), references)


def add_rdd(partition, archive, args, split, references):
    manifest = json.loads((args.rdd / f"{split}-selection.json").read_text())
    country = manifest["country"]
    names = {
        int(index): code for index, code in re.findall(
            r"^\s+(\d+):\s+([A-Za-z0-9]+)\s*$",
            (args.rdd / country / "data.yaml").read_text(), re.MULTILINE,
        )
    }
    if not RDD_TARGETS.keys() <= set(names.values()):
        raise ValueError("Missing canonical challenge label codes")
    for image, labels in manifest["pairs"]:
        payload = (args.rdd / image).read_bytes()
        _, _, (width, height) = fingerprints(io.BytesIO(payload))
        boxes = []
        for line in (args.rdd / labels).read_text().splitlines():
            index, cx, cy, w, h = line.split()
            category = RDD_TARGETS.get(names[int(index)])
            if category is None:
                continue
            cx, cy, w, h = map(float, (cx, cy, w, h))
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            # Correct subpixel overshoot from rounded normalized coordinates.
            if -1e-5 <= x1 < x2 <= 1 + 1e-5 and -1e-5 <= y1 < y2 <= 1 + 1e-5:
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
            boxes.append((category, x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height))
        partition.add(archive, country, Path(image).name, payload, boxes, references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arcioni", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("rdd", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--final", action="store_true", help="Use the portfolio-release protocol")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.test:
        refs = []
        with ZipFile(args.output / "development.zip") as archive:
            for name in archive.namelist():
                exact, distance, (w, h) = fingerprints(io.BytesIO(archive.read(name)))
                refs.append(((exact, w, h), distance))
        test = Partition(args.output, "test")
        with ZipFile(args.output / "test.zip", "w") as archive:
            add_rdd(test, archive, args, "final-test" if args.final else "test", refs)
        test.save()
        return
    validation = Partition(args.output, "validation")
    train = Partition(args.output, "train")
    with ZipFile(args.output / "development.zip", "w") as archive:
        add_arcioni(validation, archive, args, "validation")
        if args.final:
            add_rdd(validation, archive, args, "test", validation.hashes[:])
        add_arcioni(train, archive, args, "train", validation.hashes)
        add_rdd(train, archive, args, "train", validation.hashes)
        if args.final:
            add_rdd(train, archive, args, "final-train", validation.hashes)
    validation.save()
    train.save()


if __name__ == "__main__":
    main()
