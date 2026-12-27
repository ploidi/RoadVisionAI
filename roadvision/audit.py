"""Inventory road images and validate an explicitly assigned dataset split."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FRAME_COLUMNS = ("path", "group", "split", "annotation", "training_rights")
BOX_COLUMNS = ("path", "class", "x1", "y1", "x2", "y2")
SPLITS = {"train", "validation", "test"}


def read_rows(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} requires columns {', '.join(columns)}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[column] is None for column in columns):
                raise ValueError(f"{path.name}:{line} has an incorrect number of fields")
            yield {column: row[column].strip() for column in columns}


def audit(root, manifest=None, boxes=None):
    """Inspect local images and report label errors, split overlap, and duplicates."""
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")

    issues = []

    def report(code, **details):
        issues.append({"code": code, **details})

    dimensions = {}
    pixel_groups = defaultdict(list)
    file_groups = defaultdict(list)
    gps_metadata_count = 0
    for image_path in sorted(root.rglob("*")):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if image_path.is_symlink() or not image_path.is_file():
            continue
        key = image_path.relative_to(root).as_posix()
        try:
            with image_path.open("rb") as handle:
                file_digest = hashlib.file_digest(handle, "sha256").hexdigest()
                handle.seek(0)
                with Image.open(handle) as image:
                    gps = bool(image.getexif().get_ifd(34853))
                    oriented = ImageOps.exif_transpose(image).convert("RGBA")
                    size = oriented.size
                    pixel_digest = hashlib.sha256(oriented.tobytes()).hexdigest()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            report("unreadable_image", path=key)
            continue
        dimensions[key] = size
        file_groups[file_digest].append(key)
        pixel_groups[(size, pixel_digest)].append(key)
        gps_metadata_count += gps

    frames = {}
    group_splits = defaultdict(set)
    split_counts = Counter()
    if manifest is not None:
        for row in read_rows(manifest, FRAME_COLUMNS):
            key = row["path"]
            if key in frames:
                report("duplicate_manifest_row", path=key)
                continue
            frames[key] = row
            if key not in dimensions:
                report("unknown_or_unreadable_frame", path=key)
            split = row["split"]
            if not split:
                continue
            if split not in SPLITS:
                report("invalid_split", path=key, split=split)
                continue
            split_counts[split] += 1
            if row["group"]:
                group_splits[row["group"]].add(split)
            else:
                report("missing_capture_group", path=key)
            if row["annotation"] != "complete":
                report("annotation_unreviewed", path=key)
            if row["training_rights"] != "cleared":
                report("training_rights_unverified", path=key)
            if boxes is None:
                report("missing_annotation_table", path=key)

    for group, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            report("group_overlap", group=group, splits=sorted(splits))

    def duplicates(groups):
        return [paths for paths in groups.values() if len(paths) > 1]

    pixel_duplicates = duplicates(pixel_groups)
    for paths in pixel_duplicates:
        splits = {frames[path]["split"] for path in paths if path in frames} & SPLITS
        if len(splits) > 1:
            report("duplicate_overlap", paths=paths, splits=sorted(splits))

    valid_boxes = Counter()
    confirmed_boxes_by_split = defaultdict(Counter)
    if boxes is not None:
        for row in read_rows(boxes, BOX_COLUMNS):
            key = row["path"]
            if key not in dimensions:
                report("orphan_box", path=key)
                continue
            width, height = dimensions[key]
            try:
                x1, y1, x2, y2 = (float(row[field]) for field in BOX_COLUMNS[2:])
            except ValueError:
                report("invalid_box", path=key, box=row)
                continue
            if not row["class"] or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                report("invalid_box", path=key, box=row)
                continue
            valid_boxes[row["class"]] += 1
            frame = frames.get(key)
            if frame and frame["annotation"] == "complete" and frame["split"] in SPLITS:
                confirmed_boxes_by_split[frame["split"]][row["class"]] += 1

    return {
        "images": len(dimensions),
        "resolution_counts": dict(Counter(f"{w}x{h}" for w, h in dimensions.values())),
        "annotation_states": dict(Counter(
            frames.get(path, {}).get("annotation") or "unreviewed" for path in dimensions
        )),
        "gps_metadata_count": gps_metadata_count,
        "file_duplicates": duplicates(file_groups),
        "pixel_duplicates": pixel_duplicates,
        "valid_boxes": dict(valid_boxes),
        "confirmed_boxes_by_split": {
            split: dict(counts) for split, counts in confirmed_boxes_by_split.items()
        },
        "split_counts": dict(split_counts),
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local image root")
    parser.add_argument("--manifest", type=Path, help="Reviewed frame manifest CSV")
    parser.add_argument("--boxes", type=Path, help="Bounding box CSV")
    arguments = parser.parse_args()
    try:
        result = audit(arguments.directory, arguments.manifest, arguments.boxes)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
