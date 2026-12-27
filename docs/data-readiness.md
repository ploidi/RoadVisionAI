# Dataset and hardware readiness

## Archive intake

A private archive inventory found 34 distinct image files and no accessible annotation files. Image provenance and sharing rights could not be verified for those files, so the benchmark uses documented public datasets. The project workflow first audits geometry, duplicate images, and capture groups.

## Public dataset candidate

[RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) provides pothole and road-crack categories with PASCAL VOC annotations. The official challenge lists four categories: D00 longitudinal cracks, D10 transverse cracks, D20 alligator cracks, and D40 potholes. It has no official uncovered-manhole category. Start with visually confirmed labels for potholes and road-surface cracks. Establish the uncovered-manhole class from independently sourced images with documented rights, including covered manholes as candidate hard negatives. [Challenge data and categories](https://crddc2022.sekilab.global/data/)

The [NLM catalog record](https://datasetcatalog.nlm.nih.gov/dataset?q=0002744249) lists CC BY 4.0. The official Figshare API response returned empty structured license fields during this review, so record the exact package and its terms before release. Raw images, derived examples, and model weights each need a release review. The Figshare image archive is 13,264,172,619 bytes. The maintainers link a smaller Czech package, but its download endpoint returned HTTP 403 during this review. The benchmark test images are distributed without annotations. [Maintainer release notes and country packages](https://github.com/sekilab/RoadDamageDetector#dataset)

## Split and evaluation protocol

1. Inventory sources and review the taxonomy, positives, hard negatives, bounding boxes, and usage rights. Track license and attribution with the corresponding source and image IDs.
2. Group by source video, route segment, physical defect, or capture session before assigning splits. Merge exact and confirmed near-duplicate groups across all sources. Use perceptual-hash candidates and human verification to find image variants. Leave examples with unresolved capture provenance out of the independent test.
3. Create a versioned train, validation, and test manifest at group level. Review class counts and independent group counts within each partition. Reserve a separately captured route or geography for the test when group provenance allows. Restrict augmentation to training.
4. Select the model and confidence threshold with the validation split. Use the frozen model, threshold, and split manifest for independent test evaluation. Report per-class precision, recall, F1, TP/FP/FN, ground-truth box and image counts, plus mAP@0.50 and mAP@0.50:0.95. Report absent classes as unavailable and disclose insufficient test support.
5. Review public media for visible faces, plates, sensitive landmarks, GPS metadata and overlays. Export cleaned derivative media and verify it before sharing. Enable mapping only with an approved location source and suitable precision.

No model has been trained or evaluated in this phase.

## Hardware and baseline

The development host is a MacBook Air with Apple M3, an 8-core CPU, a 10-core Metal-capable GPU, 8 GB unified memory, and approximately 12 GiB free disk space at discovery. Local auditing and CPU development are available. PyTorch is absent from the inspected Python 3.12 runtime, so MPS and detector training are unverified. Run a small smoke test before selecting a Mac training workload. [PyTorch MPS documentation](https://docs.pytorch.org/docs/stable/mps.html)

Torchvision SSDLite320 MobileNetV3 is the initial detector candidate because it offers a small input resolution and Torchvision uses a BSD-3-Clause code license. Validate performance against small and distant defects before selecting it. Check the terms for any pretrained weights independently. The Windows NVIDIA system remains an option for the full training run once its GPU model, VRAM, driver and free storage are verified. [Torchvision detector documentation](https://docs.pytorch.org/vision/stable/models/ssdlite.html)

## Audited public baseline data

Arcioni et al.’s Rome and Sacrofano dataset, version 1, is the first local baseline candidate. The 194.2 MB ZIP passed integrity validation and matched the publisher’s checksum. Its licence is CC BY 4.0. [Zenodo release](https://zenodo.org/records/18528034)

| Local check | Result |
| --- | ---: |
| Decodable JPEGs and corresponding COCO records | 2,009 |
| Resolution | 640 × 360 |
| COCO boxes | 4,737 |
| Geometrically valid crack / pothole / manhole boxes | 2,480 / 1,259 / 952 |
| Invalid geometry | 45 out of bounds, 1 zero-area |
| Images without any geometrically valid box | 7 |
| Duplicate groups, matched by file and pixel hashes | 5 |
| Near-duplicate candidate pairs | 426 |
| Images with EXIF GPS entries | 0 |

The near-duplicate screen used a 64-bit difference hash with a Hamming distance of up to four, excluding exact pixel matches. Pairs still need visual review. Check invalid boxes against the original quadrilaterals and images before correcting them. Images without valid boxes remain unreviewed. COCO image records lack route or session IDs. Timestamped filenames alone do not certify grouped partitions.

The authors distinguish moving GoPro footage near Rome from stationary smartphone captures in Sacrofano and report blurring identifiable faces and plates. Verify capture groups and review the selected media before publication. The generic manhole labels can help screen false positives on covers. An uncovered-manhole class still requires verified positive examples. [Dataset methods](https://www.nature.com/articles/s41598-026-46679-4)

Reserve the University of Kent release, version 1, as an external pothole-only test candidate. The authors report 713 UK images and 1,152 pothole annotations. Keep this release out of training and threshold selection, and audit its labels and duplicates before evaluation. [Kent dataset and CC BY 4.0 license](https://data.mendeley.com/datasets/tp95cdvgm8/1)

The local issue report is available at `reports/arcioni-intake.json`. The raw ZIP and working images are in the ignored `data/intake/` directory. To regenerate the audit after extracting the image folder and original COCO annotations:

```sh
mkdir -p reports
python -m roadvision.coco data/intake/arcioni/annotations_coco.json > data/intake/arcioni/boxes.csv
python -m roadvision.audit data/intake/arcioni/images --boxes data/intake/arcioni/boxes.csv > reports/arcioni-intake.json
```
