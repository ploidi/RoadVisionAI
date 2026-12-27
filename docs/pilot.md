# SSDLite pilot

## Data and separation

The Arcioni v1 pilot assigns the GoPro device to training and the Samsung phone to validation. Filename patterns matched the source paper's device totals of 1,907 GoPro frames and 102 phone frames. Each device is kept in a single partition. Route IDs are unavailable, so this is a device and acquisition-domain holdout. It is reported as validation.

The preparation run excluded 44 frames containing at least one invalid source box and five exact decoded-pixel duplicates. It screens the remaining training frames against validation with a 64-bit difference-hash distance of four. This run found no remaining cross-device candidates at that threshold. Manhole boxes are outside the two-class taxonomy. Images annotated only for manholes contribute negative examples for potholes and cracks.

| Partition | Images | Pothole boxes | Crack boxes | Frames without target boxes |
| --- | ---: | ---: | ---: | ---: |
| GoPro training | 1,874 | 1,041 | 2,344 | 348 |
| Phone validation | 86 | 164 | 86 | 1 |

[Arcioni et al. data release and attribution](https://zenodo.org/records/18528034) · [Acquisition methods](https://www.nature.com/articles/s41598-026-46679-4)

## Run and result

SSDLite320 MobileNetV3 trained locally for three epochs on Apple MPS with ImageNet backbone initialization, batch size 8, and seed 42. Training ran 235 updates per epoch. The checkpoint was selected using validation mAP@0.50:0.95. The confidence threshold of 0.20 was selected separately by mean class F1 on that validation partition. Operating-point matches use IoU 0.50.

| Epoch | Mean training loss | Validation mAP@0.50 | Validation mAP@0.50:0.95 |
| --- | ---: | ---: | ---: |
| 1 | 6.429 | 0.112% | 0.019% |
| 2 | 5.286 | 0.278% | 0.049% |
| 3 | 4.800 | 0.194% | 0.047% |

| Class at epoch 2 | Precision | Recall | F1 | Ground-truth boxes |
| --- | ---: | ---: | ---: | ---: |
| Pothole | 0.00% | 0.00% | 0.00% | 164 |
| Crack | 1.18% | 18.60% | 2.21% | 86 |

This pilot fails to generalize to the held-out phone domain. The measured crack operating point yields 16 correct matches and 1,343 false positives. Falling training loss provides little evidence about detection quality on unseen captures. Candidate follow-up experiments include higher input resolution, review of false positives and missed small defects, and an additional licensed capture source to improve domain diversity.

See `runs/arcioni-ssdlite/history.json` and `runs/arcioni-ssdlite/validation.json` for machine-readable results. The checkpoint stays local. The Kent archive endpoints returned HTTP 403. The fallback used the published HRP4K test partition from a pinned CC BY 4.0 release. The frozen model and confidence threshold were selected before this test.

## Independent pothole test

A seed-42 sample selected 80 of the 900 published HRP4K test images. Duplicate screening excluded one near-duplicate candidate against the Italian corpus. The scored partition contains 79 images from Zhejiang, China, with 72 pothole boxes and 30 images without potholes. It covers pothole detection and provides no score for cracks or uncovered manholes.

| Confidence | TP | FP | FN | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0 | 7 | 72 | 0% | 0% | 0% | 0% | 0% |

Test manifest SHA-256: `c4cc9ba106893af73e22d886f58d95d254e6d9f7acea33b307082f8f562a0129`. The model fails this independent stress test. Use a fresh, untouched external test partition to evaluate future candidates if these results inform model changes. [HRP4K authors and source](https://doi.org/10.5281/zenodo.21941931) · [Pinned YOLO conversion](https://huggingface.co/datasets/ashmeera/hrp4k-yolo/tree/4968c1e85e8110ac9aa2ee04265ca4f4012c1d9b)

Machine-readable metrics are in `runs/arcioni-ssdlite/external-test.json`.

## Local interface

The dashboard supports image upload, inference on a selected video frame, box overlays, confidence and class filters, and a validation panel. Video files stay in the browser and only the chosen frame is processed by the loopback server. The selected checkpoint is an experimental baseline. Verified uncovered-manhole annotations and an approved location source are still needed for those features.
