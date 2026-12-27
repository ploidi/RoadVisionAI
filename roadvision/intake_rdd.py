"""Download pinned, disjoint RDD2022 country samples without looking at labels."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from roadvision.prepare_hrp4k import get

REPO = "ashmeera/rdd2022-yolo"
REVISION = "6d4e1c25595a0561202e6a890df452f552b5022d"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
COHORTS = {
    "train": ("Japan", 192, 2401),
    "test": ("India", 120, 2402),
    "final-train": ("China_MotorBike", 256, 5301),
    "final-test": ("Czech", 240, 5302),
}


def download(relative, root):
    target = root / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        data = get(f"{BASE}/{relative}", 8_000_000)
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partition", choices=tuple(COHORTS), required=True)
    args = parser.parse_args()
    root = args.root
    metadata = json.loads((root / "source.json").read_text())
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    paths = {item["rfilename"] for item in metadata["siblings"]}
    country, count, seed = COHORTS[args.partition]
    eligible = []
    for image in sorted(paths):
        if not image.startswith(f"{country}/images/") or Path(image).suffix.lower() not in {".jpg", ".png", ".jpeg"}:
            continue
        if args.partition in {"train", "final-train"} and "/images/train/" not in image:
            continue
        name = Path(image)
        label = str((name.parent.parent.parent / "labels" / name.parent.name / name.name).with_suffix(".txt"))
        if label in paths:
            eligible.append((image, label))
    pairs = random.Random(seed).sample(eligible, count)
    (root / f"{args.partition}-selection.json").write_text(json.dumps({
        "revision": REVISION, "country": country, "population": len(eligible),
        "seed": seed, "pairs": pairs,
    }, indent=2))
    download(f"{country}/data.yaml", root)
    # Each worker obtains one pair, and retries transient network failures.
    def pair(files):
        for entry in files:
            download(entry, root)

    with ThreadPoolExecutor(max_workers=12) as workers:
        for index, _ in enumerate(workers.map(pair, pairs), start=1):
            if index % 24 == 0 or index == count:
                print(f"{args.partition}: {index}/{count} pairs cached", flush=True)


if __name__ == "__main__":
    main()
