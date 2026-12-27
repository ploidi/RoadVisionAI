"""Convert COCO detection boxes to the audit CSV format."""

import argparse
import csv
import json
import sys
from pathlib import Path, PurePosixPath

from roadvision.audit import BOX_COLUMNS


def convert_boxes(document, output):
    images = {image["id"]: image["file_name"] for image in document["images"]}
    classes = {category["id"]: category["name"] for category in document["categories"]}
    if len(images) != len(document["images"]) or len(classes) != len(document["categories"]):
        raise ValueError("COCO image and category IDs must be unique")

    rows = []
    for annotation in document["annotations"]:
        path = PurePosixPath(images[annotation["image_id"]])
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Invalid image path: {path}")
        x, y, width, height = annotation["bbox"]
        rows.append((path.as_posix(), classes[annotation["category_id"]], x, y, x + width, y + height))

    writer = csv.writer(output)
    writer.writerow(BOX_COLUMNS)
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="COCO JSON annotation file")
    args = parser.parse_args()
    try:
        with args.annotations.open(encoding="utf-8") as source:
            convert_boxes(json.load(source), sys.stdout)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
