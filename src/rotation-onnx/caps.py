"""The Jägermeister test caps and how each image is prepared before it reaches the ONNX model.

Camera frame (640 x 480) -> find the cap (as V5's Circle Finder) -> 351 px square around it (as the step's mask)
-> V5's model input: scaled to 320 px, outer 5 px black, RGB 0-1, [1, 3, 320, 320] (Neuron2RuntimeWorkspace).
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data" / "printed-metalic-caps" / "print-jagermeister"
CAMERA = DATA / "NOT-ROTATED" / "OK"          # camera frames, cap at a random angle
UPRIGHT = DATA / "ROTATED" / "OK"             # the same parts, turned upright by V5 (Pattern Matcher + Rotate)
REFERENCE = UPRIGHT / "0002_newest_261006_good_1791280907500_Part.MzBSB.ivi_1.png"
MODEL = HERE / "models" / "fft_rotation.onnx"
RESULTS = HERE / "results"

CROP = 351          # size of V5's upright crops
MODEL_SIZE = 320    # V5 scales the crop to the model's image_size
MARGIN = 5          # black border V5 puts around every model input


def part_key(path):
    """'0002_11111_261015_good_1791280907500_Part.MzBSB.ivi_1.png' -> '1791280907500_Part.MzBSB.ivi_1'."""
    return re.search(r"good_(.+)\.png$", Path(path).name).group(1)


def test_caps():
    """[(id, camera frame path, V5 upright path)] for every camera frame that has its upright twin."""
    upright = {part_key(p): p for p in UPRIGHT.glob("*.png")}
    caps = []
    for p in sorted(CAMERA.glob("*.png")):
        key = part_key(p)
        if key in upright:
            caps.append((p.name[:4], p, upright[key]))
    return caps


def load(path):
    """RGB PIL image; the upright files are BMPs with a .png name, PIL reads both."""
    return Image.open(path).convert("RGB")


def find_cap(frame):
    """(cx, cy, r) of the cap in a camera frame: the largest bright disc (Otsu threshold, holes filled)."""
    gray = np.asarray(frame, np.float32).mean(2)
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * levels)
    w1 = w0[-1] - w0
    between = (m0[-1] * w0 / w0[-1] - m0) ** 2 / np.maximum(w0 * w1, 1)
    mask = ndimage.binary_fill_holes(gray > np.argmax(between))
    labels, n = ndimage.label(mask)
    biggest = 1 + np.argmax(ndimage.sum(mask, labels, range(1, n + 1)))
    blob = labels == biggest
    cy, cx = ndimage.center_of_mass(blob)
    return float(cx), float(cy), float(np.sqrt(blob.sum() / np.pi))


def crop_cap(frame, cx, cy, size=CROP):
    """size x size square centred on the cap, black where it leaves the frame."""
    x0, y0 = round(cx - size / 2), round(cy - size / 2)
    return frame.crop((x0, y0, x0 + size, y0 + size))


def model_input(img, size=MODEL_SIZE, margin=MARGIN):
    """PIL image -> float32 [1, 3, size, size] as V5 sends it (production-deployable/build_model.py, line_image)."""
    scaling = size / max(img.size)
    if scaling != 1:
        img = img.resize((round(img.width * scaling), round(img.height * scaling)), Image.BILINEAR)
    a = np.asarray(img)[margin:-margin, margin:-margin]
    canvas = np.zeros((3, size, size), np.float32)
    canvas[:, margin:margin + a.shape[0], margin:margin + a.shape[1]] = a.transpose(2, 0, 1) / 255
    return canvas[None]


def turn(img, deg):
    """Turn a PIL image counter-clockwise by deg about its centre, black corners (V5 convention: + = CCW)."""
    return img.rotate(deg, Image.BILINEAR)


def angdiff(a, b):
    """a - b in degrees, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0
