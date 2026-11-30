"""Draws the stored disc/cup masks on the stored photo. Works from the database/storage alone (no model needed)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy import ndimage

DISC, CUP = (0, 255, 0), (255, 220, 0)


def labels_png(disc: np.ndarray | None, cup: np.ndarray | None) -> bytes | None:
    if disc is None:
        return None
    lab = np.zeros(disc.shape, np.uint8)
    lab[disc.astype(bool)] = 1
    if cup is not None:
        lab[cup.astype(bool)] = 2
    buf = io.BytesIO()
    Image.fromarray(lab).save(buf, "PNG")
    return buf.getvalue()


def render(photo: Image.Image, label_png: bytes, scale: float, box, crop: bool = True, max_side: int | None = None, width: int = 2) -> bytes:
    """Returns JPEG bytes: photo with the disc outline (green) and cup outline (yellow)."""
    lab = np.asarray(Image.open(io.BytesIO(label_png)))
    im = photo.convert("RGB")
    if im.size != (lab.shape[1], lab.shape[0]):
        im = im.resize((lab.shape[1], lab.shape[0]), Image.BILINEAR)
    a = np.asarray(im).copy()
    for value, colour in ((1, DISC), (2, CUP)):
        m = (lab >= value) if value == 1 else (lab == 2)
        if m.any():
            a[m & ~ndimage.binary_erosion(m, iterations=width)] = colour
    out = Image.fromarray(a)
    if crop and box:
        x0, y0, side = box
        out = out.crop((round(x0 * scale), round(y0 * scale), round((x0 + side) * scale), round((y0 + side) * scale)))
    if max_side:
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=90)
    return buf.getvalue()
