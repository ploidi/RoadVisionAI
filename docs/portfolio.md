# Portfolio materials

## Website or GitHub project description

RoadVision AI is a computer-vision case study in pothole and crack detection across different road and camera domains. It combines annotation audit, reproducible dataset assembly, transfer learning, country-held-out evaluation, and a local image and video-frame review dashboard.

## CV bullets

- Built an end-to-end road-defect detection pipeline in Python and PyTorch, from COCO and YOLO annotation intake through geometry validation, duplicate screening, transfer learning, and COCO evaluation.
- Trained a two-class detector on road imagery from Italy, Japan, and China and evaluated it on a separate Czech country sample with class-level precision, recall, F1, and error counts.
- Developed a local inspection dashboard for confidence-filtered image and video-frame detections and packaged the audit and inference paths for repeatable testing and container execution.

## LinkedIn project summary

RoadVision AI began with a practical question: how well does a road-damage detector transfer to a country it has never seen? I built an annotation audit, compared a lightweight SSDLite pilot with a higher-resolution Faster R-CNN, and ran the final model against a held-out country sample. The project includes a local media review dashboard, a reproducible data pipeline, and a report with false positives, missed defects, and the limits of the evaluation. The experiment is a portfolio research prototype.

## Skills demonstrated

Python, Pillow, PyTorch, Torchvision, Faster R-CNN, SSDLite, COCO and YOLO annotation formats, bounding-box geometry, data deduplication, transfer learning, class imbalance, domain shift, COCO metrics, command-line tooling, HTML/CSS/JavaScript, Docker, and GitHub Actions.

## Interview preparation

**How did you separate data?** Treat capture provenance as the unit of separation. The final training set combines Italy, Japan, and China. The development validation uses the Italian phone subset and an older India cohort. Czech images were selected and reserved before the run. Exact and perceptual comparisons screen candidate overlap with development. Per-vehicle or per-route grouping within, rather than between, these country cohorts remains incomplete.

**What did the weak pilot teach you?** The combination of weak fit, small projected training boxes, and cross-device degradation made ranking and localization unreliable. The confidence threshold then suppressed the remaining plausible pothole candidates. That breakdown informed the resolution and training-data changes.

**Can you attribute any gain to input resolution?** Resolution, architecture, initialization, training mix, augmentation, and balancing changed across iterations. The evaluations compare complete configurations. An ablation with fixed data and one changed variable would isolate an effect.

**How would you improve it?** Review held-out errors by defect size, lighting and capture conditions without reusing those images for the next headline test. Expand reviewed positives and hard negatives and collect a fresh, grouped test set before comparing the next release.

**How did you handle privacy and AI assistance?** The data preparation and training run locally. The public walkthrough contains original diagrams and aggregate measurements. AI-assisted coding and debugging were used. The repository provides the experiment configuration and logs needed to inspect the result.
