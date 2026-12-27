# Final evaluation protocol

RoadVision AI predicts two categories, potholes and road-surface cracks. The case study tracks whether a detector trained on images from several countries transfers to a held-out country.

## Data and training

| Role | Acquisition source | Images | Pothole boxes | Crack boxes |
| --- | --- | ---: | ---: | ---: |
| Training | Italy GoPro (640), Japan (192), China motorcycle (256) | 1,088 | 446 | 1,693 |
| Development validation | Italy smartphone (86), India (120) | 206 | 215 | 154 |
| Final test | Czech Republic | 240 | 13 | 110 |

The Italy subset was screened for problematic label geometry and exact duplicates. RDD2022 boxes were converted from normalized coordinates using the pinned per-country class map. The preparation tool rejects invalid geometry and screens development partitions against the held-out partition using decoded-pixel hashes and 64-bit difference hashes. The final country sample was drawn using a fixed seed before training. Selection never used its images, labels, or scores. The prior India result is historical and India is now a development validation source.

The final detector uses Faster R-CNN MobileNetV3-FPN at a 640-pixel target short edge with a 960-pixel maximum long edge. It warm-starts from the v2 experiment, freezes the backbone, and updates the proposal and detection heads. Training adds a horizontal flip with corresponding box transforms and approximately 20% extra pothole-positive examples per epoch. It runs locally on CPU for three epochs with four images per batch. Checkpoint selection uses development mAP@0.50:0.95. The confidence operating point maximizes mean class F1 on development. Test scoring uses COCO mAP and one-to-one matches at IoU 0.50 for operating-point metrics.

## Interpretation

RDD2022 class conventions and capture conditions vary by country. D40 follows the release taxonomy and may include ambiguous surface defects. This study does not re-adjudicate every label visually. Country separation protects against training and test sharing the same source geography. Capture-session IDs are unavailable in the conversion, so repeated physical defects within the test set may affect the estimate. The sample and model are exploratory. No operational deployment claim is supported by this evaluation.

The public portfolio contains aggregate evaluation evidence and an original synthetic walkthrough. No real road media, face, plate, exact observation coordinates, archive files, or model weights are redistributed here. The project used AI-assisted coding and debugging.

## Frozen Czech test results

The independent set contains **240 images**. The final run selected epoch 3 and confidence 0.30 using the 206-image development validation partition. Both configurations were scored on the same Czech sample using their previously frozen thresholds.

| Configuration | mAP@0.50 | mAP@0.50:0.95 |
| --- | ---: | ---: |
| Earlier Faster R-CNN v2 | 3.49% | 1.50% |
| Final Faster R-CNN | 4.23% | 1.53% |

| Final class | Boxes | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pothole | 13 | 2 | 9 | 11 | 18.18% | 15.38% | 16.67% |
| Crack | 110 | 0 | 43 | 110 | 0.00% | 0.00% | 0.00% |

Development validation mAP@0.50 was 4.26%. Holdout intake excluded 0 candidate frames through the geometry and duplicate checks. The test result represents this fixed sample and is insufficient to validate an operational detector.

- Checkpoint SHA-256: `5ab2a0c13b642a080f225039931c6b70f4384443357582f12d5efee2f5e1f177`
- Test manifest SHA-256: `88f027c8b75e32f5f4831e2d681c1a7955e10f174b651acfbe37c0cdbebd38d2`
- [Machine-readable final result](../evidence/external-test.json) · [Same-test v2 comparison](../evidence/v2-on-same-test.json) · [Training history](../evidence/history.json)
