"""Render the silent portfolio walkthrough from aggregate metrics and original diagrams."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#e9f4f2"
MUTED = "#a9bfbb"
DARK = "#102122"
BORDER = "#496763"
MINT = "#a8e2cc"
GOLD = "#f4cb84"


def font(size, bold=False):
    names = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def draw_text(draw, x, y, value, size, color=INK, bold=False):
    draw.text((x, y), value, font=font(size, bold), fill=color)


def panel(draw, box, color="#172d2d"):
    draw.rounded_rectangle(box, radius=18, fill=color, outline=BORDER, width=2)


def base(section, title):
    image = Image.new("RGB", (1280, 720), DARK)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 7), fill=MINT)
    draw_text(draw, 56, 30, "ROADVISION AI", 24, MINT, True)
    draw_text(draw, 940, 33, "PORTFOLIO CASE STUDY", 21, MUTED, True)
    draw_text(draw, 56, 102, title, 52, INK, True)
    draw.line((56, 641, 1224, 641), fill=BORDER, width=2)
    draw_text(draw, 56, 662, section, 21, MUTED)
    return image, draw


def road_diagram(draw):
    x, y = 633, 203
    panel(draw, (x, y, 1223, 600))
    draw.rectangle((650, 224, 1205, 547), fill="#354b4f")
    draw.polygon([(888, 271), (976, 271), (1195, 546), (665, 546)], fill="#536369")
    draw.line([(888, 272), (665, 544)], fill="#9caea9", width=4)
    draw.line([(976, 272), (1195, 544)], fill="#9caea9", width=4)
    for top, bottom in [(280, 290), (301, 320), (335, 365), (389, 431), (465, 530)]:
        draw.line((934, top, 934, bottom), fill="#e5d3a3", width=max(3, (top - 250) // 25))
    draw.ellipse((1011, 448, 1081, 472), fill="#1a272b")
    draw.line([(818, 482), (846, 479), (868, 488), (889, 478)], fill="#223137", width=5)
    for (a, b, c, d), label, color in [
        ((1003, 440, 1089, 480), "Pothole", MINT),
        ((806, 470, 898, 499), "Crack", GOLD),
    ]:
        draw.rectangle((a, b, c, d), outline=color, width=3)
        draw_text(draw, a, b - 27, label, 20, color, True)
    draw_text(draw, 655, 560, "Synthetic diagram · reference annotations", 19, MUTED)


def build_scenes(result):
    intro, draw = base("01  /  THE TASK", "Road defect detection under domain shift")
    draw_text(draw, 58, 225, "Two classes. One question.", 34, MINT, True)
    draw_text(draw, 58, 291, "How well does a detector transfer", 25)
    draw_text(draw, 58, 330, "to roads in a country it has", 25)
    draw_text(draw, 58, 369, "never seen during development?", 25)
    road_diagram(draw)

    workflow, draw = base("02  /  DATA & VALIDATION", "Separate the countries before testing")
    for start, role, regions, detail in [
        (56, "TRAIN", "Italy · Japan · China", "Reviewed geometry and duplicate screening"),
        (56, "VALIDATE", "Italy phone · India", "Checkpoint and confidence selection"),
        (56, "TEST", "Czech Republic", "Selected once and scored after model freeze"),
    ]:
        row = {"TRAIN": 199, "VALIDATE": 332, "TEST": 465}[role]
        panel(draw, (start, row, 1224, row + 98))
        draw_text(draw, start + 24, row + 30, role, 24, MINT, True)
        draw_text(draw, start + 240, row + 19, regions, 27, INK, True)
        draw_text(draw, start + 240, row + 57, detail, 20, MUTED)

    score, draw = base("03  /  HELD-OUT RESULTS", "What the detector actually found")
    metrics = result["metrics"]
    draw_text(draw, 56, 193, f'{result["images"]} held-out images · mAP@0.50 {metrics["map_50"]:.2%}', 30, MINT, True)
    for index, (name, values) in enumerate(result["per_class"].items()):
        left = 56 + 588 * index
        panel(draw, (left, 276, left + 556, 575))
        draw_text(draw, left + 24, 305, name.title(), 35, MINT if index == 0 else GOLD, True)
        draw_text(draw, left + 24, 374, f'{values["tp"]} / {values["support"]} boxes matched', 26, INK, True)
        draw_text(draw, left + 24, 435, f'Precision {values["precision"]:.1%}    Recall {values["recall"]:.1%}', 24)
        draw_text(draw, left + 24, 485, f'F1 {values["f1"]:.1%}    False positives {values["fp"]}', 24, MUTED)

    close, draw = base("04  /  REPRODUCIBILITY", "Trace the result to the split and the code")
    for y, label, description in [
        (219, "Rebuild", "Pinned datasets, selection seeds, and preprocessing"),
        (348, "Review", "Local image and selected-video-frame dashboard"),
        (477, "Inspect", "Saved reports, CI checks, and known model limitations"),
    ]:
        draw_text(draw, 56, y, label, 31, MINT, True)
        draw_text(draw, 245, y + 3, description, 28)
    return intro, workflow, score, close


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.metrics.read_text())
    scenes = build_scenes(result)
    args.output.mkdir(parents=True, exist_ok=True)
    scenes[0].save(args.output / "overview.png")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="roadvision-demo-") as temp:
        directory = Path(temp)
        arguments = []
        for index, scene in enumerate(scenes):
            frame = directory / f"scene-{index}.png"
            scene.save(frame)
            arguments.extend(["-loop", "1", "-framerate", "15", "-t", "9", "-i", str(frame)])
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *arguments,
            "-filter_complex", "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-preset", "fast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(args.output / "roadvision-walkthrough.mp4"),
        ], check=True)


if __name__ == "__main__":
    main()
