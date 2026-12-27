"""Train and evaluate the two-class SSDLite road defect pilot."""

import argparse
import io
import json
import random
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import mobilenet_v3_large
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection._utils import retrieve_out_channels
from torchvision.models.detection.ssdlite import SSDLiteHead, _mobilenet_extractor
from torchvision.transforms.functional import pil_to_tensor

from roadvision.metrics import coco_metrics, select_threshold, threshold_metrics


class CocoFrames(Dataset):
    def __init__(self, images, annotations):
        self.images = images
        self.archive = ZipFile(images) if images.is_file() else None
        self.data = json.loads(annotations.read_text(encoding="utf-8"))
        self.annotations = defaultdict(list)
        for box in self.data["annotations"]:
            self.annotations[box["image_id"]].append(box)

    def __len__(self):
        return len(self.data["images"])

    def __getitem__(self, index):
        frame = self.data["images"][index]
        name = frame["file_name"]
        source = io.BytesIO(self.archive.read(f"data/images/{name}")) if self.archive else self.images / name
        with Image.open(source) as raw:
            pixels = pil_to_tensor(ImageOps.exif_transpose(raw).convert("RGB"))
        boxes, labels = [], []
        for row in self.annotations[frame["id"]]:
            x, y, w, h = row["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(row["category_id"])
        return pixels.float().div(255), {
            "image_id": frame["id"],
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }


def collate(samples):
    return tuple(zip(*samples))


def model_for(device, pretrained_backbone=False):
    return ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone="IMAGENET1K_V1" if pretrained_backbone else None,
        trainable_backbone_layers=6 if pretrained_backbone else None,
        num_classes=3,
        score_thresh=0.001,
    ).to(device)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state"]
    model = model_for(torch.device("cpu"))
    # Torchvision uses a full-width tail when initialized from ImageNet.
    # Rebuild just those layers without requiring the initialization weights.
    if state["backbone.features.1.0.3.0.weight"].shape[0] == 160:
        norm = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
        backbone = mobilenet_v3_large(weights=None, norm_layer=norm, reduced_tail=False)
        model.backbone = _mobilenet_extractor(backbone, 6, norm)
        channels = retrieve_out_channels(model.backbone, (320, 320))
        model.head = SSDLiteHead(channels, model.anchor_generator.num_anchors_per_location(), 3, norm)
    model.load_state_dict(state)
    return model.to(device), checkpoint["confidence"]


@torch.inference_mode()
def predict(model, dataset, device, batch_size):
    model.eval()
    predictions = []
    for images, targets in DataLoader(dataset, batch_size=batch_size, collate_fn=collate):
        outputs = model([image.to(device) for image in images])
        for target, output in zip(targets, outputs):
            for box, score, label in zip(
                output["boxes"].cpu().tolist(),
                output["scores"].cpu().tolist(),
                output["labels"].cpu().tolist(),
            ):
                x1, y1, x2, y2 = box
                predictions.append({
                    "image_id": target["image_id"], "category_id": label,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score,
                })
    return predictions


def train(args, device):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_data = CocoFrames(args.images, args.train_json)
    validation_data = CocoFrames(args.images, args.validation_json)
    model = model_for(device, args.pretrained_backbone)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    count = min(args.limit or len(train_data), len(train_data))
    if count < 2 or args.batch_size < 2:
        raise ValueError("SSDLite training requires at least two images per batch")
    # Keep batch normalization away from singleton batches.
    loader = DataLoader(
        Subset(train_data, random.sample(range(len(train_data)), count)),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        drop_last=count % args.batch_size == 1,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best = -2.0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total = 0.0
        steps = 0
        for images, targets in loader:
            optimizer.zero_grad()
            losses = model(
                [image.to(device) for image in images],
                [{key: target[key].to(device) for key in ("boxes", "labels")} for target in targets],
            )
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced a non-finite loss")
            loss.backward()
            optimizer.step()
            total += loss.detach().item()
            steps += 1
            if steps == 1 or steps % 20 == 0:
                print(f"epoch {epoch}: step {steps}/{len(loader)}, loss {total / steps:.4f}", flush=True)
        predictions = predict(model, validation_data, device, args.batch_size)
        metrics = coco_metrics(validation_data.data, predictions)
        record = {
            "epoch": epoch, "updates": steps, "mean_train_loss": total / steps,
            "seconds": round(time.monotonic() - start, 2), **metrics,
        }
        history.append(record)
        if metrics["map_50_95"] > best:
            best = metrics["map_50_95"]
            threshold, per_class = select_threshold(validation_data.data, predictions)
            torch.save({"state": model.state_dict(), "confidence": threshold}, args.output / "model.pt")
            report = {
                "partition": "device_holdout_validation", "images": len(validation_data),
                "train_subset_size": count, "batch_size": args.batch_size, "device": str(device),
                "pretrained_backbone": args.pretrained_backbone, "seed": args.seed,
                "selected_epoch": epoch, "confidence": threshold, "iou": 0.5,
                "metrics": metrics, "per_class": per_class,
            }
            (args.output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(record), flush=True)


def evaluate(args, device):
    dataset = CocoFrames(args.images, args.annotations)
    model, confidence = load_checkpoint(args.weights, device)
    predictions = predict(model, dataset, device, args.batch_size)
    return {
        "images": len(dataset), "device": str(device), "confidence": confidence, "iou": 0.5,
        "metrics": coco_metrics(dataset.data, predictions),
        "per_class": threshold_metrics(dataset.data, predictions, confidence),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("images", type=Path)
    training.add_argument("train_json", type=Path)
    training.add_argument("validation_json", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--epochs", type=int, default=3)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--limit", type=int, help="Limit the training subset for a pilot")
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--pretrained-backbone", action="store_true")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("images", type=Path)
    evaluation.add_argument("annotations", type=Path)
    evaluation.add_argument("weights", type=Path)
    evaluation.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.command == "train":
        train(args, device)
    else:
        print(json.dumps(evaluate(args, device), indent=2))


if __name__ == "__main__":
    main()
