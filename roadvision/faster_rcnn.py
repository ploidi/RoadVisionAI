"""Train a higher-resolution Faster R-CNN MobileNetV3-FPN road detector."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d

from roadvision.baseline import CocoFrames, collate, predict
from roadvision.metrics import coco_metrics, select_threshold, threshold_metrics


def make_model(pretrained=False):
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None, min_size=640, max_size=960, box_score_thresh=0.001,
        rpn_pre_nms_top_n_train=600, rpn_post_nms_top_n_train=256,
        rpn_pre_nms_top_n_test=600, rpn_post_nms_top_n_test=256,
        box_batch_size_per_image=128,
    )
    if not pretrained:
        for name, module in list(model.backbone.named_modules()):
            if isinstance(module, torch.nn.BatchNorm2d):
                parent, _, child = name.rpartition(".")
                setattr(model.backbone.get_submodule(parent), child,
                        FrozenBatchNorm2d(module.num_features, eps=module.eps))
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)
    model.backbone.requires_grad_(False)
    return model


def augment(image, target):
    if torch.rand(()).item() >= 0.5:
        return image, target
    boxes = target["boxes"].clone()
    boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
    return image.flip(-1), {**target, "boxes": boxes}


def train(args, device):
    torch.manual_seed(2403)
    model = make_model(pretrained=args.initialize is None)
    if args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
        model.load_state_dict(initial["state"])
    model.to(device)
    training = CocoFrames(args.images, args.train)
    validation = CocoFrames(args.images, args.validation)
    indices = list(range(len(training)))
    if args.balance:
        pothole_indices = [
            index for index, frame in enumerate(training.data["images"])
            if any(box["category_id"] == 1 for box in training.annotations[frame["id"]])
        ]
        if not pothole_indices:
            raise ValueError("Pothole balancing requires positive training images")
        extra_indices = torch.randint(len(pothole_indices), (len(indices) // 5,)).tolist()
        indices.extend(pothole_indices[index] for index in extra_indices)
    loader = DataLoader(Subset(training, indices), batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate)
    optimizer = torch.optim.SGD(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate, momentum=0.9, weight_decay=0.0005,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        model.backbone.eval()
        total_loss = 0.0
        for step, (images, targets) in enumerate(loader, start=1):
            if epoch == 1:
                optimizer.param_groups[0]["lr"] = args.learning_rate * min(1.0, step / 40)
            elif epoch == args.epochs and args.epochs > 2:
                optimizer.param_groups[0]["lr"] = args.learning_rate * 0.35
            if args.flip:
                images, targets = zip(*(augment(image, target) for image, target in zip(images, targets)))
            optimizer.zero_grad()
            loss = sum(model(
                [image.to(device) for image in images],
                [{key: target[key].to(device) for key in ("boxes", "labels")} for target in targets],
            ).values())
            if not torch.isfinite(loss):
                raise RuntimeError("Faster R-CNN produced non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total_loss += loss.detach().item()
            if step == 1 or step % 25 == 0:
                print(f"Epoch {epoch}, step {step}/{len(loader)}, loss {total_loss / step:.4f}", flush=True)
        predictions = predict(model, validation, device, 2)
        scores = coco_metrics(validation.data, predictions)
        record = {"epoch": epoch, "updates": len(loader), "mean_train_loss": total_loss / len(loader),
                  "seconds": round(time.monotonic() - start, 2), **scores}
        history.append(record)
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(record), flush=True)
        if scores["map_50_95"] > best:
            best = scores["map_50_95"]
            confidence, per_class = select_threshold(validation.data, predictions)
            torch.save({"state": model.state_dict(), "confidence": confidence, "architecture": "faster_rcnn"},
                       args.output / "model.pt")
            result = {
                "partition": "device_holdout_validation", "images": len(validation),
                "train_images": len(training), "device": str(device), "selected_epoch": epoch,
                "training_items_per_epoch": len(indices), "batch_size": args.batch_size,
                "horizontal_flip": args.flip, "pothole_oversampling": args.balance,
                "confidence": confidence, "iou": 0.5, "metrics": scores, "per_class": per_class,
            }
            (args.output / "validation.json").write_text(json.dumps(result, indent=2))


def restore(checkpoint, device):
    model = make_model()
    model.load_state_dict(checkpoint["state"])
    return model.to(device), checkpoint["confidence"]


def evaluate(args, device):
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model, confidence = restore(checkpoint, device)
    data = CocoFrames(args.images, args.annotations)
    predictions = predict(model, data, device, 2)
    report = {
        "images": len(data), "confidence": confidence, "iou": 0.5,
        "metrics": coco_metrics(data.data, predictions),
        "per_class": threshold_metrics(data.data, predictions, confidence),
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    for name in ("images", "train", "validation", "output"):
        training.add_argument(name, type=Path)
    training.add_argument("--epochs", type=int, default=2)
    training.add_argument("--batch-size", type=int, default=2)
    training.add_argument("--learning-rate", type=float, default=0.004)
    training.add_argument("--initialize", type=Path)
    training.add_argument("--balance", action="store_true")
    training.add_argument("--flip", action="store_true")
    evaluation = sub.add_parser("evaluate")
    for name in ("images", "annotations", "weights", "output"):
        evaluation.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.command == "train":
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
