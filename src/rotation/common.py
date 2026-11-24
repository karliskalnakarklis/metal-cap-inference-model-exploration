"""Shared helpers for the plastic-cap rotation experiments."""
import glob, os
import numpy as np
from PIL import Image

DATA = r"C:/metal-cap-inference-model-exploration/data/printed-plastic-caps"
RAW = sorted(glob.glob(DATA + "/Unrotated_*/*.png"))
ROT = sorted(glob.glob(DATA + "/Rotate_*/*.png"))
REF = ROT[0]          # the one taught, upright cap (V5 Pattern Matcher + Rotate output)


def load(p, size=None):
    im = Image.open(p).convert("RGB")
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    return im


def rot(im, deg):
    """Rotate a PIL image counter-clockwise by deg about its centre (black corners)."""
    return im.rotate(deg, Image.BILINEAR)


def disc(size, frac=0.42):
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    return (np.hypot(xx, yy) < frac * size).astype(np.float32)


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0
