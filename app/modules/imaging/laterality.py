# """Left/right eye check: which eye does the picture look like, and does it match the label the uploader chose?

# Rule used by ophthalmologists for a standard fundus photograph (viewed as the examiner sees it): the optic disc lies on the
# NASAL side of the retina, and the macula on the temporal side. So a RIGHT eye (OD) has its disc on the RIGHT of the picture and
# the macula to its left; a LEFT eye (OS) has its disc on the LEFT of the picture and the macula to its right.

# Method (classical image processing, no learned model, no extra dependency):
#   1. find the circular fundus field and its centre,
#   2. the optic disc is the brightest compact blob in the green channel (smoothed so that thin bright vessels and tiny glare spots lose),
#   3. the macula is the darkest smooth patch near the centre; it must lie on the opposite side from the disc, otherwise the
#      picture is ambiguous and no estimate is made,
#   4. side of the disc relative to the field centre -> eye. A disc near the centre (disc-centred photos) gives no estimate.

# LIMITS (say these in the report/viva): heuristic, unvalidated on real data until you run it on images with known eye labels
# (see scripts/check_laterality.py). Mirrored or rotated images, photos with the disc outside the frame, and strong glare can mislead
# it. A mismatch is therefore only a WARNING that asks the uploader/doctor to check the labels; it never blocks the analysis.
# """
# from __future__ import annotations

# import numpy as np
# from PIL import Image, ImageFilter

# from app.core.config import QualityThresholds


# def estimate_laterality(img: Image.Image, t: QualityThresholds, work: int = 256) -> dict:
#     """Returns {"eye": "left"|"right"|None, "confidence": 0..1, "disc_offset": float|None, "reason": str}.
#     disc_offset = (disc_x - field_centre_x) / field_radius: positive = disc on the right of the picture."""
#     out = {"eye": None, "confidence": 0.0, "disc_offset": None, "macula_offset": None, "reason": ""}
#     im = img.convert("RGB")
#     im.thumbnail((work, work), Image.Resampling.LANCZOS)
#     a = np.asarray(im, dtype=np.float32)
#     mask = a.max(axis=2) > t.bg_threshold
#     ys, xs = np.where(mask)
#     if len(xs) < 100:
#         out["reason"] = "no fundus field"
#         return out
#     x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
#     cx, cy = float(x0 + x1) / 2.0, float(y0 + y1) / 2.0
#     radius = float(max((x1 - x0), (y1 - y0))) / 2.0
#     if radius < 20:
#         out["reason"] = "field too small"
#         return out

#     # green channel, smoothed with a kernel about the size of an optic disc (~ 8% of the field diameter)
#     g = Image.fromarray(a[..., 1].clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(float(max(2.0, radius * 0.16))))
#     gs = np.asarray(g, dtype=np.float32)

#     yy, xx = np.mgrid[:gs.shape[0], :gs.shape[1]]
#     dist = np.hypot(xx - cx, yy - cy) / radius
#     usable = mask & (dist < 0.85)                      # keep away from the rim: glare, eyelashes and the black border bleed in there
#     if usable.sum() < 100:
#         out["reason"] = "field too small"
#         return out

#     flat = np.where(usable, gs, -1.0)
#     dy, dx = np.unravel_index(int(flat.argmax()), flat.shape)
#     disc_off = float((dx - cx) / radius)
#     contrast = float(gs[dy, dx] - np.median(gs[usable]))     # a real disc stands out clearly from the retina around it
#     out["disc_offset"] = round(disc_off, 3)
#     out["disc_contrast"] = round(contrast, 1)
#     if contrast < t.laterality_min_disc_contrast:
#         out["reason"] = "no clearly brighter optic-disc-like region found"
#         return out

#     # macula: darkest smooth patch in the central region (should be on the opposite side of the field centre from the disc)
#     central = mask & (dist < 0.55)
#     if central.sum() > 50:
#         dark = np.where(central, gs, 1e9)
#         my, mx = np.unravel_index(int(dark.argmin()), dark.shape)
#         mac_off = float((mx - cx) / radius)
#         out["macula_offset"] = round(mac_off, 3)
#     else:
#         mac_off = None

#     if abs(disc_off) < t.laterality_min_offset:
#         out["reason"] = "optic disc is near the centre of the picture; side cannot be told"
#         return out
#     if mac_off is not None and abs(mac_off) > 0.15 and np.sign(mac_off) == np.sign(disc_off):
#         out["reason"] = "disc and macula estimates disagree"
#         return out

#     out["eye"] = "right" if disc_off > 0 else "left"
#     conf = min(1.0, abs(disc_off) / 0.6)               # 0.2 offset -> ~0.33, 0.6+ -> 1.0
#     if mac_off is not None and abs(mac_off) > 0.15:    # macula on the opposite side confirms it
#         conf = min(1.0, conf + 0.25)
#     out["confidence"] = round(float(conf), 2)
#     out["reason"] = "optic disc on the %s of the picture" % ("right" if disc_off > 0 else "left")
#     return out


# def mismatch_issue(labelled: str, est: dict, t: QualityThresholds) -> dict | None:
#     """A WARN issue dict when the picture confidently looks like the other eye, else None."""
#     if est["eye"] is None or est["eye"] == labelled or est["confidence"] < t.laterality_min_confidence:
#         return None
#     side = "right" if est["disc_offset"] > 0 else "left"
#     return {"code": "possible_eye_mismatch", "severity": "warn",
#             "message": (f"This looks like a {est['eye'].upper()} eye (optic disc on the {side} of the picture) but it is labelled "
#                         f"{labelled.upper()}. Check the left/right labels; a doctor should confirm before the result is used.")}




"""Left/right eye check: which eye does the picture look like, and does it match the label the uploader chose?

Rule used by ophthalmologists for a standard fundus photograph (viewed as the examiner sees it): the optic disc lies on the
NASAL side of the retina, and the macula on the temporal side. So a RIGHT eye (OD) has its disc on the RIGHT of the picture and
the macula to its left; a LEFT eye (OS) has its disc on the LEFT of the picture and the macula to its right.

Method (classical image processing, no learned model, no extra dependency):
  1. find the circular fundus field and its centre,
  2. the optic disc is the brightest compact blob in the green channel (smoothed so that thin bright vessels and tiny glare spots lose),
  3. the macula is the darkest smooth patch near the centre; it must lie on the opposite side from the disc, otherwise the
     picture is ambiguous and no estimate is made,
  4. side of the disc relative to the field centre -> eye. A disc near the centre (disc-centred photos) gives no estimate.

LIMITS (say these in the report/viva): heuristic, unvalidated on real data until you run it on images with known eye labels
(see scripts/check_laterality.py). Mirrored or rotated images, photos with the disc outside the frame, and strong glare can mislead
it. A mismatch is therefore only a WARNING that asks the uploader/doctor to check the labels; it never blocks the analysis.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from app.core.config import QualityThresholds


def estimate_laterality(img: Image.Image, t: QualityThresholds, work: int = 256) -> dict:
    """Returns {"eye": "left"|"right"|None, "confidence": 0..1, "disc_offset": float|None, "reason": str}.
    disc_offset = (disc_x - field_centre_x) / field_radius: positive = disc on the right of the picture."""
    out = {"eye": None, "confidence": 0.0, "disc_offset": None, "macula_offset": None, "reason": ""}
    im = img.convert("RGB")
    im.thumbnail((work, work), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    mask = a.max(axis=2) > t.bg_threshold
    ys, xs = np.where(mask)
    if len(xs) < 100:
        out["reason"] = "no fundus field"
        return out
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = float(x0 + x1) / 2.0, float(y0 + y1) / 2.0
    radius = float(max((x1 - x0), (y1 - y0))) / 2.0
    if radius < 20:
        out["reason"] = "field too small"
        return out

    # green channel. Disc search: smoothed with a kernel about the size of an optic disc (a disc is ~0.15 of the field radius, so a
    # kernel much wider than ~0.1 blurs it away and the 'brightest blob' lands on the wrong place). Macula search: much wider kernel.
    g8 = Image.fromarray(a[..., 1].clip(0, 255).astype(np.uint8))
    gs = np.asarray(g8.filter(ImageFilter.GaussianBlur(float(max(2.0, radius * t.laterality_disc_blur)))), dtype=np.float32)
    gm = np.asarray(g8.filter(ImageFilter.GaussianBlur(float(max(2.0, radius * 0.16)))), dtype=np.float32)

    yy, xx = np.mgrid[:gs.shape[0], :gs.shape[1]]
    dist = np.hypot(xx - cx, yy - cy) / radius
    usable = mask & (dist < 0.85)                      # keep away from the rim: glare, eyelashes and the black border bleed in there
    if usable.sum() < 100:
        out["reason"] = "field too small"
        return out

    flat = np.where(usable, gs, -1.0)
    dy, dx = np.unravel_index(int(flat.argmax()), flat.shape)
    disc_off = float((dx - cx) / radius)
    contrast = float(gs[dy, dx] - np.median(gs[usable]))     # a real disc stands out clearly from the retina around it
    out["disc_offset"] = round(disc_off, 3)
    out["disc_contrast"] = round(contrast, 1)
    if contrast < t.laterality_min_disc_contrast:
        out["reason"] = "no clearly brighter optic-disc-like region found"
        return out

    # macula: darkest smooth patch in the central region (should be on the opposite side of the field centre from the disc)
    central = mask & (dist < 0.55)
    if central.sum() > 50:
        dark = np.where(central, gm, 1e9)
        my, mx = np.unravel_index(int(dark.argmin()), dark.shape)
        mac_off = float((mx - cx) / radius)
        out["macula_offset"] = round(mac_off, 3)
    else:
        mac_off = None

    if abs(disc_off) < t.laterality_min_offset:
        out["reason"] = "optic disc is near the centre of the picture; side cannot be told"
        return out
    # a macula estimate on the SAME side as the disc is suspicious, but the macula search is the noisier of the two: it only
    # vetoes the answer when the disc is not clearly off-centre
    if mac_off is not None and abs(mac_off) > 0.25 and abs(disc_off) < 0.45 and np.sign(mac_off) == np.sign(disc_off):
        out["reason"] = "disc and macula estimates disagree"
        return out

    out["eye"] = "right" if disc_off > 0 else "left"
    conf = min(1.0, abs(disc_off) / 0.6)               # 0.2 offset -> ~0.33, 0.6+ -> 1.0
    if mac_off is not None and abs(mac_off) > 0.15:    # macula on the opposite side confirms it
        conf = min(1.0, conf + 0.25)
    out["confidence"] = round(float(conf), 2)
    out["reason"] = "optic disc on the %s of the picture" % ("right" if disc_off > 0 else "left")
    return out


def laterality_from_disc_mask(disc_mask: np.ndarray, scale: float, image_path, t: QualityThresholds) -> dict:
    """Same rule, but the optic disc position comes from the trained optic-disc model (glaucoma module) instead of brightness.
    disc_mask: the model's disc outline on a canvas that is `scale` x the photo size. Much more reliable on diseased retinas
    (pale scars, haemorrhages and vignetting fool a brightness search, not a trained disc detector)."""
    out = {"eye": None, "confidence": 0.0, "disc_offset": None, "source": "optic-disc model", "reason": ""}
    ys, xs = np.where(disc_mask > 0)
    if len(xs) < 20:
        out["reason"] = "no optic disc outline"
        return out
    with Image.open(image_path) as im0:
        im = im0.convert("RGB")
        ow = im.size[0]
        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
    k = ow / im.size[0]                                          # original px per thumbnail px
    a = np.asarray(im, dtype=np.float32)
    m = a.max(axis=2) > t.bg_threshold
    fy, fx = np.where(m)
    if len(fx) < 100:
        out["reason"] = "no fundus field"
        return out
    field_cx = (fx.min() + fx.max()) / 2.0 * k
    field_r = max(fx.max() - fx.min(), fy.max() - fy.min()) / 2.0 * k
    disc_x = float(xs.mean()) / max(scale, 1e-6)                 # canvas -> original pixels
    off = float((disc_x - field_cx) / max(field_r, 1.0))
    out["disc_offset"] = round(off, 3)
    if abs(off) < t.laterality_min_offset:
        out["reason"] = "optic disc is near the centre of the picture; side cannot be told"
        return out
    out["eye"] = "right" if off > 0 else "left"
    out["confidence"] = round(float(min(1.0, abs(off) / 0.5)), 2)
    out["reason"] = "optic disc on the %s of the picture" % out["eye"]
    return out


def mismatch_issue(labelled: str, est: dict, t: QualityThresholds) -> dict | None:
    """A WARN issue dict when the picture confidently looks like the other eye, else None."""
    if est["eye"] is None or est["eye"] == labelled or est["confidence"] < t.laterality_min_confidence:
        return None
    side = "right" if est["disc_offset"] > 0 else "left"
    src = est.get("source", "image heuristic")
    return {"code": "possible_eye_mismatch", "severity": "warn",
            "message": (f"This looks like a {est['eye'].upper()} eye (optic disc on the {side} of the picture, found by the {src}) but it is "
                        f"labelled {labelled.upper()}. Check the left/right labels; a doctor should confirm before the result is used.")}
