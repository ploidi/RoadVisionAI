# Higher-resolution detector experiment

## What the SSDLite pilot missed

The frozen SSDLite checkpoint ran on 86 known training images, selected with seed 349, and on the 86 phone validation images. The known-training sample is diagnostic only. Its mAP@0.50 was 3.228%, compared with 0.278% on phone validation and 0% on the previously used HRP4K test sample. The cross-device drop is consistent with a domain effect. The low known-training score also indicates weak fit under the pilot training setup.

| Pothole diagnostic | Known training sample | Phone validation |
| --- | ---: | ---: |
| Ground-truth boxes | 67 | 164 |
| Projected median short edge at 320 × 320 | 13.5 px | 29.3 px |
| Projected short edge below 16 px | 44 | 17 |
| Any-label candidate at IoU ≥ 0.50 | 22 | 57 |
| Correct-label candidate at model floor (0.001) | 17 | 33 |
| Correct-label candidate at deployed threshold (0.20) | 1 | 0 |

Candidate coverage permits the same prediction to cover multiple boxes. It is a diagnostic, separate from the one-to-one evaluation. On phone validation, 131 of 164 potholes already lacked a correctly labeled, sufficiently overlapping candidate at the prediction floor. The confidence threshold suppressed the remaining 33 candidates. For cracks, the selected threshold produced 1,359 predictions, of which 16 matched ground truth. Small projected boxes are frequent in the training sample. The larger boxes on validation and the candidate breakdown show why resolution alone cannot explain the failure.

## Frozen experimental design

- **Model:** COCO-initialized Faster R-CNN with a frozen MobileNetV3-Large FPN backbone and trainable proposal and box heads. The transform preserves aspect ratio, targeting a 640 px short side subject to a 960 px long-side limit. A 640 × 360 Arcioni image becomes 960 × 540. The baseline instead resizes to 320 × 320.
- **Development:** 320 Arcioni Italy training images from GoPro captures, sampled with seed 2400, and 192 RDD2022 Japan images. Validate on the same 86 Arcioni phone images used for model selection in the first experiment. The prior Chinese HRP4K test images are outside development.
- **Independent test:** 120 RDD2022 India candidate image/label pairs selected by seed 2402 before model training. All India images are excluded from development. The sample draws from the available annotated India images across the mirror's nominal folders. Independence comes from the whole-country holdout. Screen for exact and visually similar images against development before scoring. The selected checkpoint and confidence are fixed using Italy validation only.
- **Target mapping:** D40 to pothole and D00, D10, D20 to crack. Other codes are outside this benchmark. Published class conventions, cameras, and coverage differ. Compare both checkpoints on identical validation and independent sets. Changing resolution, detection architecture, initialization and data together prevents an isolated estimate of the effect of resolution.

[Arcioni source and CC BY 4.0 terms](https://zenodo.org/records/18528034) · [RDD2022 article](https://doi.org/10.1002/gdj3.260) · [Pinned RDD2022 conversion and license](https://huggingface.co/datasets/ashmeera/rdd2022-yolo/tree/6d4e1c25595a0561202e6a890df452f552b5022d) · [Torchvision model](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)

## Results

The Metal pilot was slower in this setup. The completed run used four CPU threads on the Mac, two epochs, 256 optimizer updates per epoch, and batch size two. Epoch two was selected on validation mAP@0.50:0.95, and the validation-selected confidence threshold was 0.20. Both checkpoints and their thresholds were fixed before scoring India.

| Dataset | Images | SSDLite mAP@0.50 | Faster R-CNN mAP@0.50 | SSDLite mAP@0.50:0.95 | Faster R-CNN mAP@0.50:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Italy phone validation | 86 | 0.278% | 3.395% | 0.049% | 0.925% |
| India independent holdout | 120 | 0.874% | 2.549% | 0.183% | 0.635% |

The Italy validation row uses the original saved reports. The India comparison was run on the same 120 images on CPU for both models.

| India class | Ground truth | Model | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pothole | 51 | SSDLite | 0 | 9 | 51 | 0.00% | 0.00% | 0.00% |
| Pothole | 51 | Faster R-CNN | 1 | 12 | 50 | 7.69% | 1.96% | 3.13% |
| Crack | 68 | SSDLite | 24 | 2,788 | 44 | 0.85% | 35.29% | 1.67% |
| Crack | 68 | Faster R-CNN | 9 | 200 | 59 | 4.31% | 13.24% | 6.50% |

Faster R-CNN ranked detections better and cut crack false positives at the validation-selected threshold. It missed more cracks at that operating point and found one of 51 potholes. The absolute performance is too low for a release that depends on reliable defect detection. The test is one sampled country holdout with limited class support. RDD2022 code D40 is treated as declared in the challenge taxonomy, and labels have not been visually adjudicated image by image. Capture-session IDs are unavailable in this conversion, so repeated physical defects inside India may still affect estimates. No exact or near-duplicate candidate was detected across the screened development and India sample.

Artifacts live under `runs/faster-rcnn-v2/`. The checkpoint SHA-256 is `a46eb6c7804e6e9ada96add7683c41ebc804c120e38ee2de479f541e4130ce10`. The India manifest SHA-256 is `beffb3e557a6fff8473d0be1051efeaf94e69c70fbf3df73b63cf6f95fac286f`. The initial diagnosis is saved as `runs/arcioni-ssdlite/diagnosis.json`.
