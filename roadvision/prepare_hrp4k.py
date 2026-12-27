"""Reserve a reproducible external pothole sample from the HRP4K test split."""

import argparse
import hashlib
import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile

from roadvision.fingerprints import fingerprints

REPO = "ashmeera/hrp4k-yolo"
REVISION = "4968c1e85e8110ac9aa2ee04265ca4f4012c1d9b"
SEED = 42


def get(url, limit):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                content = response.read(limit + 1)
            break
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}):
                raise
            time.sleep(2 ** attempt)
    if len(content) > limit:
        raise ValueError(f"Source item exceeded the configured byte limit: {url}")
    return content


def copy_pair(item, output):
    filename = PurePosixPath(item).name
    prefix = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
    label = f"labels/test/{Path(filename).stem}.txt"
    image_path = output / "images" / filename
    label_path = output / "labels" / Path(label).name
    if not image_path.exists():
        image_path.write_bytes(get(f"{prefix}/{item}", 12_000_000))
    if not label_path.exists():
        label_path.write_bytes(get(f"{prefix}/{label}", 64_000))
    return image_path, label_path


def prepare(args):
    output = args.output
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    catalog = json.loads(get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}", 4_000_000))
    names = sorted({
        file["rfilename"] for file in catalog["siblings"]
        if file["rfilename"].startswith("images/test/") and file["rfilename"].endswith(".jpg")
    })
    if len(names) != 900:
        raise ValueError(f"Expected 900 HRP4K test images, got {len(names)}")
    chosen = sorted(random.Random(SEED).sample(names, args.count))
    (output / "selection.json").write_text(json.dumps({
        "repository": REPO, "revision": REVISION, "seed": SEED,
        "population": len(names), "files": chosen,
    }, indent=2), encoding="utf-8")

    arcioni_names = {
        frame["file_name"] for path in args.arcioni_annotations
        for frame in json.loads(path.read_text(encoding="utf-8"))["images"]
    }
    if args.arcioni_images.is_file():
        with ZipFile(args.arcioni_images) as archive:
            ref_hashes = [
                fingerprints(io.BytesIO(archive.read(f"data/images/{name}")))[1]
                for name in sorted(arcioni_names)
            ]
    else:
        ref_hashes = [fingerprints(args.arcioni_images / name)[1] for name in sorted(arcioni_names)]
    images, boxes, exclusions = [], [], {}
    seen = set()
    # Fail before scheduling the rest if the file CDN is unavailable.
    copy_pair(chosen[0], output)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for image_path, label_path in pool.map(lambda item: copy_pair(item, output), chosen):
            key = image_path.name
            exact, dhash, (width, height) = fingerprints(image_path)
            if exact in seen or any((dhash ^ other).bit_count() <= 4 for other in ref_hashes):
                exclusions[key] = "duplicate_or_cross_source_candidate"
                continue
            image_id = len(images) + 1
            checked = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                category, *values = line.split()
                if category != "0":
                    raise ValueError(f"Unexpected class in {label_path.name}: {category}")
                cx, cy, w, h = map(float, values)
                left, right = (cx - w / 2) * width, (cx + w / 2) * width
                top, bottom = (cy - h / 2) * height, (cy + h / 2) * height
                if not (-0.01 <= left < right <= width + 0.01 and -0.01 <= top < bottom <= height + 0.01):
                    exclusions[key] = "invalid_source_box"
                    break
                x, y = max(left, 0), max(top, 0)
                bw, bh = min(right, width) - x, min(bottom, height) - y
                if min(bw, bh) <= 0:
                    exclusions[key] = "invalid_source_box"
                    break
                checked.append({"image_id": image_id, "category_id": 1,
                                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            else:
                images.append({"id": image_id, "file_name": key, "width": width, "height": height})
                for annotation in checked:
                    annotation["id"] = len(boxes) + 1
                    boxes.append(annotation)
                seen.add(exact)
    (output / "test.json").write_text(json.dumps({
        "images": images, "annotations": boxes, "categories": [{"id": 1, "name": "pothole"}],
    }), encoding="utf-8")
    result = {
        "selected": len(chosen), "images": len(images), "boxes": len(boxes),
        "images_without_potholes": len(images) - len({row["image_id"] for row in boxes}),
        "excluded": exclusions,
        "test_manifest_sha256": hashlib.sha256((output / "test.json").read_bytes()).hexdigest(),
    }
    (output / "intake.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("arcioni_images", type=Path)
    parser.add_argument("arcioni_annotations", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()
    if not 1 <= args.count <= 900:
        parser.error("--count must be between 1 and 900")
    prepare(args)


if __name__ == "__main__":
    main()
