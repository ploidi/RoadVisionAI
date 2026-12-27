# Reproduce the final experiment

Use Python 3.12. Dependency versions are in `requirements.txt` and `requirements-model.txt`. All input images, model weights, file-level manifests, and run directories remain local.

## Data sources

- **Arcioni et al., Road Damage Dataset: Potholes, Cracks and Manholes, v1**, CC BY 4.0. Use `data.zip` from [Zenodo](https://zenodo.org/records/18528034). Its published MD5 is `317862054545467ff00be611db8ff07e`.
- **Arya et al., RDD2022**, [dataset DOI](https://doi.org/10.6084/m9.figshare.21431547.v1). Use the [pinned YOLO conversion](https://huggingface.co/datasets/ashmeera/rdd2022-yolo/tree/6d4e1c25595a0561202e6a890df452f552b5022d) under its stated CC BY-SA 4.0 terms. D40 maps to pothole and D00, D10, and D20 map to crack. Other codes are outside the benchmark.
- **Torchvision COCO initialization** is fetched by Torchvision into its normal local cache. Review [the library's weights terms](https://docs.pytorch.org/vision/stable/models.html) before redistribution.

Download Arcioni's verified ZIP to `data/intake/arcioni-road-damage.zip`. Extract the publisher's image folder and COCO JSON to `data/intake/arcioni/images` and `data/intake/arcioni/annotations_coco.json`. A local example:

```sh
mkdir -p data/intake/arcioni data/intake/rdd-v2
unzip -q data/intake/arcioni-road-damage.zip 'data/images/*' data/annotations_coco.json -d data/intake/arcioni
mv data/intake/arcioni/data/images data/intake/arcioni/images
mv data/intake/arcioni/data/annotations_coco.json data/intake/arcioni/annotations_coco.json
curl -fLsS https://huggingface.co/api/datasets/ashmeera/rdd2022-yolo/revision/6d4e1c25595a0561202e6a890df452f552b5022d -o data/intake/rdd-v2/source.json
python -m roadvision.prepare_arcioni data/intake/arcioni data/processed/arcioni
```

## Warm start and final run

The three first intake commands cache Japan training, India development, and China training samples. The older India cohort was an external test for the v2 experiment. In the final experiment it is explicitly part of development.

```sh
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition train
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition test
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition final-train
python -m roadvision.prepare_v2 data/processed/arcioni data/intake/arcioni-road-damage.zip data/intake/rdd-v2 data/processed/v2
python -m roadvision.faster_rcnn --device cpu train data/processed/v2/development.zip data/processed/v2/train.json data/processed/v2/validation.json runs/faster-rcnn-v2 --epochs 2
python -m roadvision.prepare_v2 data/processed/arcioni data/intake/arcioni-road-damage.zip data/intake/rdd-v2 data/processed/final --final
python -m roadvision.faster_rcnn --device cpu train data/processed/final/development.zip data/processed/final/train.json data/processed/final/validation.json runs/final --epochs 3 --batch-size 4 --learning-rate 0.002 --initialize runs/faster-rcnn-v2/model.pt --balance --flip
```

The country held out for final evaluation is the Czech Republic. The published sample seed is fixed in `roadvision/intake_rdd.py`. Score it once the checkpoint and confidence are frozen:

```sh
python -m roadvision.intake_rdd data/intake/rdd-v2 --partition final-test
python -m roadvision.prepare_v2 data/processed/arcioni data/intake/arcioni-road-damage.zip data/intake/rdd-v2 data/processed/final --final --test
python -m roadvision.faster_rcnn --device cpu evaluate data/processed/final/test.zip data/processed/final/test.json runs/final/model.pt runs/final/external-test.json
```

For local or container inference with the original experiment checkpoint, pass `--architecture faster_rcnn` explicitly. Retrained checkpoints also carry architecture metadata. CPU, OS, and dependency changes can cause numerical differences between training runs.

## Containers

```sh
docker build -t roadvision-audit .
docker run --rm roadvision-audit --help
docker build --target dashboard -t roadvision-dashboard .
docker run --rm -p 127.0.0.1:8505:8505 --mount "type=bind,src=$PWD/runs/final,dst=/run/roadvision,readonly" roadvision-dashboard /run/roadvision/model.pt --architecture faster_rcnn --validation /run/roadvision/validation.json --external-test /run/roadvision/external-test.json
```
