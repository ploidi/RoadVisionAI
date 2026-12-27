"""Run the RoadVision dashboard on this machine."""

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from roadvision.baseline import load_checkpoint
from roadvision.faster_rcnn import restore

STATIC = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
CLASSES = {1: "Pothole", 2: "Crack"}
MAX_UPLOAD = 12 * 1024 * 1024
MAX_PIXELS = 32_000_000


class Detector:
    def __init__(self, weights, architecture=None):
        torch.set_num_threads(4)
        device = torch.device("cpu")
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
        selected = architecture or checkpoint.get("architecture", "ssdlite")
        if selected == "faster_rcnn":
            self.model, self.confidence = restore(checkpoint, device)
        elif selected == "ssdlite":
            self.model, self.confidence = load_checkpoint(weights, device)
        else:
            raise ValueError(f"Unsupported checkpoint architecture: {selected}")
        self.model.eval()
        self.lock = threading.Lock()

    @torch.inference_mode()
    def __call__(self, payload):
        with Image.open(io.BytesIO(payload)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Image dimensions exceed 32 megapixels.")
            frame = ImageOps.exif_transpose(source).convert("RGB")
        image = pil_to_tensor(frame).float().div(255)
        with self.lock:
            prediction = self.model([image])[0]
        return {
            "width": frame.width,
            "height": frame.height,
            "detections": [
                {"box": box, "score": score, "label": CLASSES[label]}
                for box, score, label in zip(
                    prediction["boxes"].tolist(),
                    prediction["scores"].tolist(),
                    prediction["labels"].tolist(),
                )
            ],
        }


class DashboardHandler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json_reply(self, status, data):
        self.reply(status, "application/json; charset=utf-8", json.dumps(data).encode())

    def local_host(self):
        if self.headers.get("Host") == self.server.local_address:
            return True
        self.json_reply(403, {"error": "Open RoadVision from its loopback address."})
        return False

    def do_GET(self):
        if not self.local_host():
            return
        if self.path == "/api/state":
            self.json_reply(200, self.server.state)
            return
        asset = ASSETS.get(self.path)
        if asset is None:
            self.json_reply(404, {"error": "Page not found."})
            return
        filename, content_type = asset
        self.reply(200, content_type, (STATIC / filename).read_bytes())

    def do_POST(self):
        if not self.local_host():
            return
        if self.path != "/api/detect":
            self.json_reply(404, {"error": "Page not found."})
            return
        if self.headers.get("Origin") not in {None, f"http://{self.server.local_address}"}:
            self.json_reply(403, {"error": "Request originated outside RoadVision."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD:
            self.json_reply(413, {"error": "Choose an image smaller than 12 MiB."})
            return
        try:
            result = self.server.detector(self.rfile.read(size))
        except (OSError, ValueError, Image.DecompressionBombError):
            self.json_reply(422, {"error": "Could not read this image, or its dimensions exceed 32 megapixels."})
            return
        self.json_reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Local RoadVision checkpoint")
    parser.add_argument("--validation", type=Path, help="Validation report generated during training")
    parser.add_argument("--external-test", type=Path, help="Independent test report, when available")
    parser.add_argument("--port", type=int, default=8505)
    parser.add_argument("--architecture", choices=("ssdlite", "faster_rcnn"),
                        help="Select architecture for a legacy checkpoint")
    parser.add_argument("--bind", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    args = parser.parse_args()
    detector = Detector(args.weights, args.architecture)

    def load_optional(path):
        return json.loads(path.read_text(encoding="utf-8")) if path else None

    with ThreadingHTTPServer((args.bind, args.port), DashboardHandler) as server:
        server.local_address = f"127.0.0.1:{server.server_port}"
        server.detector = detector
        server.state = {
            "confidence": detector.confidence,
            "validation": load_optional(args.validation),
            "external_test": load_optional(args.external_test),
        }
        print(f"RoadVision AI is running at http://{server.local_address}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
