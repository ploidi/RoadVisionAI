# RoadVision AI

[![Release checks](https://github.com/ploidi/RoadVisionAI/actions/workflows/tests.yml/badge.svg)](https://github.com/ploidi/RoadVisionAI/actions/workflows/tests.yml)

**Road defect detection under domain shift.** A computer-vision case study in pothole and road-surface crack detection, from annotation intake to an independent country-held-out benchmark.

![Portfolio overview with a synthetic road diagram and reference boxes](media/overview.png)

[Watch the silent walkthrough](media/roadvision-walkthrough.mp4) · [Final evaluation](docs/final-evaluation.md) · [Reproduce the experiment](docs/reproduce.md)

## What I built

- A dataset audit for corrupt files, invalid boxes, duplicates, and split leakage, with explicit COCO and YOLO ingestion.
- A transfer-learning pipeline that compares an initial SSDLite pilot with a higher-resolution Faster R-CNN detector and records per-class precision, recall, F1, and COCO mAP.
- A local English-language inspection dashboard for images and selected video frames, with confidence filters, box overlays, and a performance panel.
- Offline inputs and Docker targets for the audit and dashboard, plus GitHub Actions coverage for a clean install and synthetic inference smoke test.

## Experimental design

The final model trains on images from **Italy, Japan, and China**. Development validation uses the Italian smartphone partition and an earlier India evaluation cohort. **The Czech Republic is held out from all checkpoint and confidence selection.** The final model reached **4.23% mAP@0.50** on 240 Czech images. The release report gives class counts and reliability limits.

The training and analysis code are public. The source archives, raw images, checkpoint weights, original filenames, and per-image predictions remain outside the release. The walkthrough uses an original synthetic road diagram and aggregate test metrics. The scope is potholes and cracks.

## Run locally

Use Python 3.12. Install the lightweight audit dependencies and run the tests:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m roadvision.audit /path/to/images
```

After [training a local checkpoint](docs/reproduce.md), install `requirements-model.txt` and start the dashboard:

```sh
python -m pip install -r requirements-model.txt
python -m roadvision.dashboard runs/final/model.pt --architecture faster_rcnn \
  --validation runs/final/validation.json --external-test runs/final/external-test.json
```

Open [the local dashboard](http://127.0.0.1:8505). Input media stays on the local machine. The detector supports two classes and is an experimental model for evaluation.

## Evidence and attribution

[Release protocol and results](docs/final-evaluation.md) · [Pilot audit](docs/pilot.md) · [Earlier error analysis](docs/experiment-v2.md) · [Dataset and weights attribution](docs/reproduce.md) · [Portfolio materials](docs/portfolio.md)
