"""Optic disc / optic cup segmentation and vertical cup-to-disc ratio (VCDR).

One file, used by BOTH the Kaggle training notebook and the backend, so training and serving cannot drift apart.
Dependencies: torch, torchvision, numpy, pillow, scipy.

Pipeline (two small U-Nets, ResNet encoders):
  1. localiser : whole photo (padded square, LOC size)  -> optic-disc blob -> centre and size
  2. segmenter : square crop around the disc (SEG size)  -> disc and cup probability maps
  3. masks are pasted back into the photo's coordinates, cleaned (largest blob, cup inside disc), and
     VCDR = vertical height of the cup / vertical height of the disc.
Every result carries a status (ok / review / fail) with plain-language reasons. THE QUALITY RULES ARE PROVISIONAL until
they are calibrated on validation predictions (see the training notebook). Research prototype, not a diagnosis.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy import ndimage

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DEFAULT_CONFIG: dict = {
    "model_tag": "glaucoma_unet_v1",
    "normalization": {"mean": list(MEAN), "std": list(STD)},
    "localiser": {"backbone": "resnet18", "size": 384, "threshold": 0.5, "min_pixels": 30},
    "segmenter": {"backbone": "resnet34", "size": 320, "crop_factor": 2.2, "threshold": 0.5},
    "tta_hflip": True,
    # PROVISIONAL: to be recalibrated on validation predictions. 'fail' = no usable result, 'review' = show it, flag it.
    "quality_rules": {
        "fail_disc_diameter_frac": [0.03, 0.45],     # disc height as a fraction of the photo's long side
        "review_loc_conf": 0.92,                      # mean localiser probability inside the disc blob
        "review_disc_conf": 0.965,                    # mean segmenter probability inside the predicted disc
        "review_cup_conf": 0.95,                      # same for the cup
        "review_cup_uncertain_frac": 0.15,            # share of cup-like pixels (p > 0.25) that are not confident (p < 0.75)
        "review_disc_diameter_frac_min": 0.07,        # a disc this small relative to the photo is outlined less reliably
        "review_cup_outside_disc_frac": 0.10,         # share of the cup mask that lies outside the disc mask
        "review_vcdr_range": [0.15, 0.95],            # VCDR outside this range is implausible
        # Thresholds were set from validation predictions (152 images) and sanity-checked on the test set (336): about 8% of cases
        # are flagged and about half of the clearly wrong ones are caught. Provisional; not clinically validated.
    },
}


# ------------------------------------------------------------------ architecture

class _Block(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net with a torchvision ResNet-18/34 encoder. Input sides must be divisible by 32. Output: logits, one channel per class."""

    def __init__(self, backbone: str = "resnet34", n_classes: int = 2, pretrained: bool = False):
        super().__init__()
        enc = getattr(torchvision.models, backbone)(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)      # /2,  64 ch
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4   # /4 64, /8 128, /16 256, /32 512
        self.d3, self.d2 = _Block(512 + 256, 256), _Block(256 + 128, 128)
        self.d1, self.d0 = _Block(128 + 64, 64), _Block(64 + 64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        d = self.d3(torch.cat([self._up(s4, s3), s3], 1))
        d = self.d2(torch.cat([self._up(d, s2), s2], 1))
        d = self.d1(torch.cat([self._up(d, s1), s1], 1))
        d = self.d0(torch.cat([self._up(d, s0), s0], 1))
        return F.interpolate(self.head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)


def load_encoder_weights(model: UNet, state: dict) -> None:
    """Load a torchvision ResNet state dict (e.g. resnet18-f37072fd.pth) into the U-Net's encoder. Used for offline training."""
    new = {}
    for k, v in state.items():
        if k.startswith("conv1."):
            new["stem.0." + k[6:]] = v
        elif k.startswith("bn1."):
            new["stem.1." + k[4:]] = v
        elif k.startswith("layer"):
            new[f"l{k[5]}." + k[7:]] = v
    missing, unexpected = model.load_state_dict(new, strict=False)
    enc_missing = [k for k in missing if k.split(".")[0] in ("stem", "l1", "l2", "l3", "l4")]
    if enc_missing or unexpected:
        raise ValueError(f"Pretrained file does not match this encoder (missing {enc_missing[:3]}, unexpected {list(unexpected)[:3]}).")


# ------------------------------------------------------------------ geometry / masks

def largest_blob(m: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep only the largest 8-connected region. Returns (cleaned mask, number of regions found)."""
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n <= 1:
        return m.astype(bool), n
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(sizes.argmax())), n


def vertical_extent(m: np.ndarray) -> int:
    rows = np.flatnonzero(m.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def bbox(m: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if xs.size else None


def pad_square(im: Image.Image) -> tuple[Image.Image, int, int]:
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    ox, oy = (side - w) // 2, (side - h) // 2
    canvas.paste(im, (ox, oy))
    return canvas, ox, oy


def crop_box(cx: float, cy: float, size: float, factor: float) -> tuple[int, int, int]:
    """Square crop (x0, y0, side) centred on (cx, cy), side = factor * disc size. May extend past the image (black fill)."""
    side = max(8, int(round(factor * size)))
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def to_tensor(im: Image.Image, cfg: dict) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(cfg["normalization"]["mean"]).view(3, 1, 1)
    std = torch.tensor(cfg["normalization"]["std"]).view(3, 1, 1)
    return (x - mean) / std


# ------------------------------------------------------------------ models

@dataclass
class Models:
    loc: UNet
    seg: UNet
    cfg: dict
    device: str
    weights_sha256: dict = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return self.cfg["model_tag"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models(model_dir: str | Path, device: str | None = None) -> Models:
    d = Path(model_dir)
    cfg = json.loads((d / "preprocess_config.json").read_text())
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loc = UNet(cfg["localiser"]["backbone"], 1)
    seg = UNet(cfg["segmenter"]["backbone"], 2)
    loc.load_state_dict(torch.load(d / "localiser.pt", map_location="cpu", weights_only=True))
    seg.load_state_dict(torch.load(d / "segmenter.pt", map_location="cpu", weights_only=True))
    return Models(loc.to(device).eval(), seg.to(device).eval(), cfg, device,
                  {"localiser.pt": _sha256(d / "localiser.pt"), "segmenter.pt": _sha256(d / "segmenter.pt")})


@torch.no_grad()
def _probs(model: UNet, x: torch.Tensor, device: str, tta: bool) -> torch.Tensor:
    x = x.unsqueeze(0).to(device)
    p = torch.sigmoid(model(x))
    if tta:
        p = (p + torch.sigmoid(model(x.flip(-1))).flip(-1)) / 2
    return p[0].float().cpu()


# ------------------------------------------------------------------ inference

def locate_disc(im: Image.Image, m: Models) -> dict | None:
    """Stage 1. Returns {cx, cy, size, conf} in the photo's pixel coordinates, or None if no disc is found."""
    c = m.cfg["localiser"]
    S = c["size"]
    sq, ox, oy = pad_square(im)
    side = sq.size[0]
    p = _probs(m.loc, to_tensor(sq.resize((S, S), Image.BILINEAR), m.cfg), m.device, m.cfg["tta_hflip"])[0].numpy()
    blob, _ = largest_blob(p > c["threshold"])
    if blob.sum() < c["min_pixels"]:
        return None
    x0, y0, x1, y1 = bbox(blob)
    k = side / S
    return {"cx": (x0 + x1) / 2 * k - ox, "cy": (y0 + y1) / 2 * k - oy, "size": max(x1 - x0, y1 - y0) * k, "conf": float(p[blob].mean())}


def segment_crop(im: Image.Image, box: tuple[int, int, int], m: Models) -> np.ndarray:
    """Stage 2. Returns probabilities (2, S, S): [disc, cup] for the crop."""
    x0, y0, side = box
    S = m.cfg["segmenter"]["size"]
    crop = im.crop((x0, y0, x0 + side, y0 + side)).resize((S, S), Image.BILINEAR)
    return _probs(m.seg, to_tensor(crop, m.cfg), m.device, m.cfg["tta_hflip"]).numpy()


def paste_back(p: np.ndarray, box: tuple[int, int, int], img_wh: tuple[int, int], scale: float) -> np.ndarray:
    """Resample crop probabilities into a canvas of the photo's size * scale. Returns (2, H, W) float32."""
    x0, y0, side = box
    ow, oh = max(1, round(img_wh[0] * scale)), max(1, round(img_wh[1] * scale))
    so = max(1, round(side * scale))
    px, py = round(x0 * scale), round(y0 * scale)
    up = F.interpolate(torch.from_numpy(p)[None], size=(so, so), mode="bilinear", align_corners=False)[0].numpy()
    canvas = np.zeros((2, oh, ow), np.float32)
    sx, sy, dx, dy = max(0, -px), max(0, -py), max(0, px), max(0, py)
    ex, ey = min(ow, px + so), min(oh, py + so)
    if ex > dx and ey > dy:
        canvas[:, dy:ey, dx:ex] = up[:, sy:sy + (ey - dy), sx:sx + (ex - dx)]
    return canvas


@dataclass
class GlaucomaResult:
    status: str                       # ok | review | fail
    reasons: list[str]
    vcdr: float | None = None
    disc_mask: np.ndarray | None = None    # uint8 0/1, canvas size
    cup_mask: np.ndarray | None = None
    features: dict = field(default_factory=dict)   # numbers behind the status, stored for calibration and audit
    box: tuple[int, int, int] | None = None        # crop (x0, y0, side) in ORIGINAL photo pixels
    scale: float = 1.0                             # canvas pixels per original pixel


def predict(im: Image.Image, m: Models, out_long_side: int = 1024) -> GlaucomaResult:
    im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, out_long_side / max(w, h))
    loc = locate_disc(im, m)
    if loc is None:
        return GlaucomaResult("fail", ["Optic disc not found: retake the photo or measure by hand."], scale=scale)
    cfg_s = m.cfg["segmenter"]
    box = crop_box(loc["cx"], loc["cy"], loc["size"], cfg_s["crop_factor"])
    p_crop = segment_crop(im, box, m)
    thr = cfg_s["threshold"]
    canvas = paste_back(p_crop, box, (w, h), scale)
    disc, n_disc = largest_blob(canvas[0] > thr)
    cup_raw, n_cup = largest_blob(canvas[1] > thr)
    cup_outside = float((cup_raw & ~disc).sum() / max(1, cup_raw.sum()))
    cup = cup_raw & disc
    f = {"loc_conf": round(loc["conf"], 4), "disc_blobs": n_disc, "cup_blobs": n_cup, "cup_outside_disc_frac": round(cup_outside, 4)}
    if not disc.any():
        return GlaucomaResult("fail", ["Optic disc could not be outlined."], features=f, box=box, scale=scale)
    if not cup.any():
        return GlaucomaResult("fail", ["Optic cup could not be outlined."], disc_mask=disc.astype(np.uint8), features=f, box=box, scale=scale)
    dh, ch = vertical_extent(disc), vertical_extent(cup)
    vcdr = ch / dh
    pd, pc = canvas[0][disc], canvas[1][cup]
    cupish = canvas[1][canvas[1] > 0.25]       # pixels that are at least somewhat cup-like
    border = bool((p_crop[0] > thr)[[0, -1], :].any() or (p_crop[0] > thr)[:, [0, -1]].any())
    f.update(disc_conf=round(float(pd.mean()), 4), cup_conf=round(float(pc.mean()), 4),
             cup_uncertain_frac=round(float((cupish < 0.75).sum() / max(1, cupish.size)), 4),   # share of cup-like pixels that are not confident
             disc_touches_crop_border=border, disc_diameter_frac=round(dh / (max(w, h) * scale), 4), vcdr=round(vcdr, 4))
    status, reasons = assess(f, m.cfg["quality_rules"])
    return GlaucomaResult(status, reasons, round(vcdr, 4), disc.astype(np.uint8), cup.astype(np.uint8), f, box, scale)


def assess(f: dict, r: dict) -> tuple[str, list[str]]:
    """Turns the stored numbers into a status and plain-language reasons. Pure and deterministic, so stored features can be re-judged."""
    lo, hi = r["fail_disc_diameter_frac"]
    if not lo <= f["disc_diameter_frac"] <= hi:
        return "fail", ["The outlined disc has an implausible size: the result cannot be used."]
    why = []
    if f["loc_conf"] < r["review_loc_conf"]:
        why.append("The disc was hard to locate.")
    if f["disc_diameter_frac"] < r.get("review_disc_diameter_frac_min", 0):
        why.append("The disc is small in the photo, so the outline is less reliable.")
    if f["disc_conf"] < r["review_disc_conf"]:
        why.append("The disc outline is uncertain.")
    if f["cup_conf"] < r["review_cup_conf"] or f["cup_uncertain_frac"] > r["review_cup_uncertain_frac"]:
        why.append("The cup outline is uncertain.")
    if f["disc_touches_crop_border"]:
        why.append("The disc touches the edge of the analysed area.")
    if f["disc_blobs"] > 1 or f["cup_blobs"] > 1:
        why.append("Stray fragments were found in the outline (removed).")
    if f["cup_outside_disc_frac"] > r["review_cup_outside_disc_frac"]:
        why.append("Part of the cup lies outside the disc.")
    vlo, vhi = r["review_vcdr_range"]
    if not vlo <= f["vcdr"] <= vhi:
        why.append("The cup-to-disc ratio is outside the plausible range.")
    return ("review" if why else "ok"), why


def overlay(im: Image.Image, res: GlaucomaResult, crop: bool = True, width: int = 2) -> Image.Image:
    """Photo with disc (green) and cup (yellow) outlines; cropped to the analysed area by default."""
    im = im.convert("RGB")
    if res.scale != 1.0:
        im = im.resize((max(1, round(im.width * res.scale)), max(1, round(im.height * res.scale))), Image.BILINEAR)
    a = np.asarray(im).copy()
    for mask, colour in ((res.disc_mask, (0, 255, 0)), (res.cup_mask, (255, 220, 0))):
        if mask is None:
            continue
        edge = mask.astype(bool) & ~ndimage.binary_erosion(mask.astype(bool), iterations=width)
        a[edge] = colour
    out = Image.fromarray(a)
    if crop and res.box is not None:
        x0, y0, side = res.box
        s = res.scale
        out = out.crop((round(x0 * s), round(y0 * s), round((x0 + side) * s), round((y0 + side) * s)))
    return out


def default_config() -> dict:
    return copy.deepcopy(DEFAULT_CONFIG)
