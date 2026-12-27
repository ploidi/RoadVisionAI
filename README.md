# RoadVision AI

RoadVision AI is a computer vision portfolio project for reviewing road defects and grouping related captures so that one defect can be reviewed across multiple frames. The initial implementation audits dataset quality, label geometry, and leakage across proposed dataset splits.

## Run the audit

Use Python 3.12 for consistency with CI and Docker.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m roadvision.audit data/raw
```

With reviewed annotations and capture groups, run:

```sh
python -m roadvision.audit data/raw --manifest data/frames.csv --boxes data/boxes.csv
```

The report includes resolution counts, known annotation states, exact file and pixel matches, a count of images with EXIF GPS entries, split counts, and audit issues. The command exits with status 1 when it finds issues. Keep reports with private data because they can contain filenames and group IDs.

| Input | Required CSV columns |
| --- | --- |
| Frame manifest | `path,group,split,annotation,training_rights` |
| Bounding boxes | `path,class,x1,y1,x2,y2` |

Paths are case-sensitive POSIX paths relative to the image root. The split can be blank during review or set to `train`, `validation`, or `test`. Assign the same group ID to all related images from a route segment, capture session, or source sequence. Merge any groups with confirmed repeated scenes before splitting. Use `complete` and `cleared` only after annotation and usage-rights review. A reviewed negative frame has a complete manifest row and no box rows. Coordinates are pixel-edge coordinates on the EXIF-oriented image, with the right and bottom edges allowed to equal the image dimensions.

## Run with Docker

```sh
docker build -t roadvision-audit .
docker run --rm --mount "type=bind,src=$PWD/data,dst=/data,readonly" \
  roadvision-audit /data/raw --manifest /data/frames.csv --boxes /data/boxes.csv
```

## Data and evaluation

See the [discovery report](docs/data-readiness.md) for source provenance, hardware findings, and the evaluation protocol. Current duplicate checks cover exact file bytes and exact decoded pixels. Review near-duplicates, visual identifiers, and capture group assignments independently before training or sharing. An audit pass validates the supplied records. Dataset-wide split coverage and per-class sample support require a separate review.

## SSDLite pilot and dashboard

The pilot predicts potholes and cracks. Arcioni v1 uses the GoPro capture domain for training and the smartphone capture domain for validation. See [data readiness](docs/data-readiness.md) for source attribution and caveats.

```sh
python -m pip install -r requirements-model.txt
python -m roadvision.prepare_arcioni data/intake/arcioni data/processed/arcioni
python -m roadvision.baseline --device cpu train \
  data/intake/arcioni-road-damage.zip \
  data/processed/arcioni/train.json data/processed/arcioni/validation.json \
  runs/arcioni-ssdlite --epochs 3 --batch-size 8 --pretrained-backbone
python -m roadvision.dashboard runs/arcioni-ssdlite/model.pt \
  --validation runs/arcioni-ssdlite/validation.json
```

Open [RoadVision AI on loopback](http://127.0.0.1:8505). Choose an image or load a video and seek to the frame you want to inspect. Run detection and adjust the class filter or confidence threshold. The server processes selected frames in memory and binds to the local interface. Use a checkpoint you trained locally or obtained from a trusted source. The checkpoint is selected by validation mAP@0.50:0.95, and the F1 operating point is selected on validation. The optional `--external-test` report appears separately.

Set `TORCH_HOME` to a local cache directory to reuse the initial weights. Use `--device mps` after verifying Metal is available, or `--device cuda` on an NVIDIA machine. The current Dockerfile packages the audit CLI.

To reproduce the frozen external pothole test:

```sh
python -m roadvision.prepare_hrp4k data/intake/hrp4k-test \
  data/intake/arcioni-road-damage.zip \
  data/processed/arcioni/train.json data/processed/arcioni/validation.json
python -m roadvision.baseline --device cpu evaluate \
  data/intake/hrp4k-test/images data/intake/hrp4k-test/test.json \
  runs/arcioni-ssdlite/model.pt --batch-size 2 > runs/arcioni-ssdlite/external-test.json
```

Pass `--external-test runs/arcioni-ssdlite/external-test.json` when starting the dashboard to display the independent result alongside validation. See the [pilot report](docs/pilot.md) for measurements and limitations.

## Higher-resolution Faster R-CNN experiment

[Experiment design and error analysis](docs/experiment-v2.md)

The repeatable country samples use the pinned release declared in `roadvision/intake_rdd.py`. Save the Hugging Face dataset metadata at `data/intake/rdd-v2/source.json` using the dataset revision endpoint, then run:

```sh
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition train
python -m roadvision.prepare_v2 data/processed/arcioni \
  data/intake/arcioni-road-damage.zip data/intake/rdd-v2 data/processed/v2
python -m roadvision.faster_rcnn --device cpu train \
  data/processed/v2/development.zip data/processed/v2/train.json \
  data/processed/v2/validation.json runs/faster-rcnn-v2 --epochs 2
```

Freeze the selected checkpoint before preparing or scoring the independent India holdout:

```sh
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition test
python -m roadvision.prepare_v2 data/processed/arcioni \
  data/intake/arcioni-road-damage.zip data/intake/rdd-v2 data/processed/v2 --test
python -m roadvision.faster_rcnn --device cpu evaluate \
  data/processed/v2/test.zip data/processed/v2/test.json \
  runs/faster-rcnn-v2/model.pt runs/faster-rcnn-v2/external-test.json
```
