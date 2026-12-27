"""Generate fingerprints used to screen road images for duplicates."""

import hashlib

from PIL import Image, ImageOps


def fingerprints(source):
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    exact = hashlib.sha256(image.tobytes()).digest()
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    dhash = 0
    for row in range(0, 72, 9):
        for column in range(8):
            dhash = (dhash << 1) | (pixels[row + column] > pixels[row + column + 1])
    return exact, dhash, image.size
