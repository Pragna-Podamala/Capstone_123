"""Prepare the Chakshu glaucoma database for training (run on your laptop, CPU only).

Reads, for the official Train and Test folders:
    1.0_Original_Fundus_Images/<Camera>/<id>.jpg
    5.0_OD_OC_Mean_Median_Majority_STAPLE/<Camera>/{Disc,Cup}/STAPLE/<id>.png
    6.0_Glaucoma_Decision/Majority/<Camera>.csv          (measurements + decision; preferred)
    6.0_Glaucoma_Decision/<camera>_majority.csv          (decision only; fallback)
and writes a SMALL dataset (resized images + binary masks + manifest.csv) that you upload to Kaggle.

    python -m scripts.prepare_chaksu --train "D:/chaksu/Train" --test "D:/chaksu/Test" --out data/chaksu_prepared

Nothing in the input folders is modified. Images are never loaded as "ground truth" of anything else: the only labels
used are the STAPLE masks (segmentation) and the doctors' majority decision (glaucoma suspect, for a sanity check of VCDR).
Folder names are matched case-insensitively, so small spelling differences in your copy do not matter.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None  # trusted local dataset; the Remidio photos are 8 MP

CAMERAS = {"bosch": {"bosch"}, "remidio": {"remidio", "remedio", "ramidio"}, "forus": {"forus"}}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VAL_FRACTION = 0.15
SEED = 42


# ---------- discovery ----------

def _camera_of(parts: tuple[str, ...]) -> str | None:
    low = {p.lower() for p in parts}
    for cam, aliases in CAMERAS.items():
        if low & aliases:
            return cam
    return None


def _has_prefix(parts: tuple[str, ...], prefix: str) -> bool:
    return any(p.lower().startswith(prefix) for p in parts)


def discover(split_dir: Path) -> dict:
    """Returns {'images': {(cam, stem): path}, 'disc': {...}, 'cup': {...}, 'csv': {cam: path}, 'csv_fallback': {cam: path}}."""
    out = {"images": {}, "disc": {}, "cup": {}, "csv": {}, "csv_fallback": {}}
    dupes: list[str] = []
    for p in split_dir.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(split_dir).parts[:-1]
        if p.name.startswith("._") or p.name == ".DS_Store" or "__MACOSX" in parts:
            continue  # macOS zip/Finder junk, never data
        low = [x.lower() for x in parts]
        cam = _camera_of(parts)
        suffix = p.suffix.lower()
        if suffix in IMG_EXT and cam and _has_prefix(parts, "1.0"):
            key = (cam, p.stem.lower())
            if key in out["images"]:
                dupes.append(str(p))
            out["images"][key] = p
        elif suffix in IMG_EXT and cam and _has_prefix(parts, "5.0") and "staple" in low and ("disc" in low or "cup" in low):
            kind = "disc" if "disc" in low else "cup"
            out[kind][(cam, p.stem.lower())] = p
        elif suffix == ".csv" and _has_prefix(parts, "6.0"):
            stem = p.stem.lower()
            for c, aliases in CAMERAS.items():
                if stem in aliases and "majority" in low:
                    out["csv"][c] = p
                elif stem in {f"{a}_majority" for a in aliases}:
                    out["csv_fallback"][c] = p
    out["duplicate_image_names"] = dupes
    return out


# ---------- labels ----------

def csv_stem(name: str) -> str:
    """'17521.tif-17521-1.tif' -> '17521';  'IMG_2431.tif-IMG_2431-1.tif' -> 'img_2431'."""
    name = name.strip()
    m = re.match(r"^(.*?)\.tif", name, flags=re.IGNORECASE)
    return (m.group(1) if m else Path(name).stem).lower()


def norm_decision(raw: str) -> int | None:
    """1 = glaucoma suspect, 0 = normal, None = unrecognised. Tolerates the dataset's own typos ('SUSUPECT', double spaces)."""
    s = re.sub(r"\s+", " ", (raw or "").strip().upper())
    if s.startswith("NORMAL"):
        return 0
    if s.startswith("GLAUCOMA") or "SUS" in s:
        return 1
    return None


def read_labels(path: Path | None, diag: dict | None = None) -> dict[str, dict]:
    labels: dict[str, dict] = {}
    if path is None:
        return labels
    unknown: Counter = Counter()
    n_rows = n_ok = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = [(c or "").strip() for c in (reader.fieldnames or [])]
        dec_cols = [c for c in cols if "decision" in c.lower()]
        dec_col = next((c for c in dec_cols if "majority" in c.lower()), dec_cols[0] if dec_cols else None)
        for row in reader:
            row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            name = row.get("Images") or row.get("Image") or ""
            raw = row.get(dec_col, "") if dec_col else ""
            rec = {"label_raw": raw, "label": norm_decision(raw)}
            n_rows += 1
            n_ok += rec["label"] is not None
            if raw and rec["label"] is None:
                unknown[raw] += 1
            low = {k.lower(): v for k, v in row.items()}
            for k, out_k in (("vcdr", "vcdr_csv"), ("cup height", "cup_h_csv"), ("disc height", "disc_h_csv")):
                try:
                    rec[out_k] = float(low[k])
                except (KeyError, ValueError):
                    rec[out_k] = None
            if name:
                labels[csv_stem(name)] = rec
    if diag is not None:
        diag[path.name] = {"columns": cols, "decision_column": dec_col, "rows": n_rows, "recognised_decisions": n_ok,
                           "unrecognised_values": dict(unknown.most_common(5))}
    return labels


def merged_labels(primary: Path | None, fallback: Path | None, diag: dict) -> dict[str, dict]:
    """Measurements (VCDR, heights) come from the primary CSV; the glaucoma decision comes from the primary CSV when it has
    one, otherwise from the per-expert '*_majority.csv' file. The two files are merged by image, never guessed."""
    labels = read_labels(primary, diag)
    for stem, rec in read_labels(fallback, diag).items():
        cur = labels.get(stem)
        if cur is None:
            labels[stem] = rec
        elif cur["label"] is None and rec["label"] is not None:
            cur["label"], cur["label_raw"] = rec["label"], rec["label_raw"]
    return labels


# ---------- masks ----------

def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def largest_blob(m: np.ndarray) -> tuple[np.ndarray, int]:
    """Keeps only the largest 8-connected region (drops stray specks that would inflate the vertical extent).
    Returns (cleaned mask, number of regions found)."""
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n <= 1:
        return m, n
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(sizes.argmax())), n


def vertical_extent(m: np.ndarray) -> int:
    rows = np.flatnonzero(m.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


# ---------- main ----------

def process_split(split: str, split_dir: Path, out: Path, long_side: int, report: dict) -> list[dict]:
    found = discover(split_dir)
    rep = report["splits"].setdefault(split, {})
    rep.update(n_images=len(found["images"]), n_disc=len(found["disc"]), n_cup=len(found["cup"]),
               csv_used={c: str(p.name) for c, p in found["csv"].items()},
               csv_fallback_used={c: str(p.name) for c, p in found["csv_fallback"].items() if c not in found["csv"]},
               duplicate_image_names=found["duplicate_image_names"][:20])
    rep["csv_diagnostics"] = {}
    labels = {c: merged_labels(found["csv"].get(c), found["csv_fallback"].get(c), rep["csv_diagnostics"].setdefault(c, {})) for c in CAMERAS}
    skipped: list[dict] = rep.setdefault("skipped", [])
    keys = sorted(found["images"])
    rows: list[dict] = []
    for i, key in enumerate(keys, 1):
        cam, stem = key
        if i % 100 == 0:
            print(f"  {split}: {i}/{len(keys)}", flush=True)
        if key not in found["disc"] or key not in found["cup"]:
            skipped.append({"id": f"{cam}_{stem}", "reason": "no STAPLE disc/cup mask"})
            continue
        try:
            im = Image.open(found["images"][key]).convert("RGB")
            disc, cup = load_mask(found["disc"][key]), load_mask(found["cup"][key])
        except Exception as e:  # noqa: BLE001 - report and carry on, never crash on one bad file
            skipped.append({"id": f"{cam}_{stem}", "reason": f"unreadable: {type(e).__name__}"})
            continue
        w, h = im.size
        mh, mw = disc.shape
        if cup.shape != disc.shape or abs(mw / mh - w / h) > 0.01:
            skipped.append({"id": f"{cam}_{stem}", "reason": f"size/aspect mismatch image {w}x{h} vs mask {mw}x{mh}"})
            continue
        if not disc.any() or not cup.any():
            skipped.append({"id": f"{cam}_{stem}", "reason": "empty disc or cup mask"})
            continue
        disc, n_disc_blobs = largest_blob(disc)
        cup, n_cup_blobs = largest_blob(cup)
        fixed = int((cup & ~disc).sum())          # cup pixels outside the disc: make the disc contain the cup
        disc = disc | cup
        if not (disc.any() and cup.any()) or vertical_extent(disc) == 0:
            skipped.append({"id": f"{cam}_{stem}", "reason": "degenerate mask"})
            continue
        scale = min(1.0, long_side / max(w, h))
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        if (tw, th) != (w, h):
            im = im.resize((tw, th), Image.LANCZOS)
        d_img = Image.fromarray((disc * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
        c_img = Image.fromarray((cup * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
        dm, cm = np.asarray(d_img) > 127, np.asarray(c_img) > 127
        dh, ch = vertical_extent(dm), vertical_extent(cm)
        if dh == 0 or ch == 0:
            skipped.append({"id": f"{cam}_{stem}", "reason": "mask vanished after resize"})
            continue
        uid = f"{cam}_{stem}"
        im.save(out / "images" / f"{uid}.jpg", quality=95)
        d_img.save(out / "masks_disc" / f"{uid}.png", optimize=True)
        c_img.save(out / "masks_cup" / f"{uid}.png", optimize=True)
        lab = labels[cam].get(stem, {})
        rows.append({"id": uid, "camera": cam, "orig_split": split, "split": split, "orig_w": w, "orig_h": h, "w": tw, "h": th,
                     "vcdr_mask": round(ch / dh, 4), "vcdr_csv": lab.get("vcdr_csv"),
                     "label": lab.get("label"), "label_raw": lab.get("label_raw"),
                     "cup_outside_disc_px": fixed,
                     "disc_blobs": n_disc_blobs, "cup_blobs": n_cup_blobs})
    rep["n_kept"] = len(rows)
    rep["n_images_without_label"] = sum(1 for r in rows if r["label"] is None)
    rep["unlabelled_by_camera"] = dict(Counter(r["camera"] for r in rows if r["label"] is None))
    return rows


def assign_val(rows: list[dict]) -> None:
    """Hold out part of the official Train for validation, stratified by camera and label. The official Test is untouched.
    The dataset has no patient IDs, so the two eyes of one person may fall on both sides: treat validation numbers as optimistic."""
    rng = random.Random(SEED)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["orig_split"] == "train":
            groups[(r["camera"], r["label"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["id"])
        rng.shuffle(g)
        n_val = round(len(g) * VAL_FRACTION)
        for r in g[:n_val]:
            r["split"] = "val"


def sanity(rows: list[dict]) -> dict:
    def stats(sub):
        pairs = [(r["vcdr_mask"], r["vcdr_csv"]) for r in sub if r["vcdr_csv"]]
        if len(pairs) < 3:
            return {"n": len(pairs)}
        a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        d = np.abs(a - b)
        return {"n": len(pairs), "mean_abs_diff": round(float(d.mean()), 4), "median_abs_diff": round(float(np.median(d)), 4),
                "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4), "share_diff_gt_0.1": round(float((d > 0.1).mean()), 3)}
    res: dict = {"all": stats(rows), "by_camera": {c: stats([r for r in rows if r["camera"] == c]) for c in CAMERAS},
                 "note": "STAPLE-mask VCDR (ours) vs CSV VCDR (authors, from the majority masks). Look at the worst cases before trusting either."}
    withcsv = [r for r in rows if r["vcdr_csv"]]
    worst = sorted(withcsv, key=lambda r: -abs(r["vcdr_mask"] - r["vcdr_csv"]))[:10]
    res["worst_10"] = [{"id": r["id"], "ours": r["vcdr_mask"], "csv": r["vcdr_csv"]} for r in worst]
    by_label = defaultdict(list)
    for r in rows:
        if r["label"] is not None:
            by_label[r["label"]].append(r["vcdr_mask"])
    res["mean_vcdr_by_label"] = {("suspect" if k else "normal"): {"n": len(v), "mean": round(float(np.mean(v)), 3)} for k, v in by_label.items()}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, type=Path, help="the official Train folder (contains 1.0_..., 5.0_..., 6.0_...)")
    ap.add_argument("--test", required=True, type=Path, help="the official Test folder")
    ap.add_argument("--out", required=True, type=Path, help="output folder (created; must be empty or new)")
    ap.add_argument("--long-side", type=int, default=1536, help="longest image side in pixels after resizing (default 1536; never upscales)")
    ap.add_argument("--dry-run", action="store_true", help="only report what was found; write nothing")
    args = ap.parse_args(argv)

    for name, d in (("--train", args.train), ("--test", args.test)):
        if not d.is_dir():
            print(f"{name} folder not found: {d}", file=sys.stderr)
            return 2
    if args.out.exists() and any(args.out.iterdir()) and not args.dry_run:
        print(f"{args.out} is not empty. Choose a new folder so nothing is mixed up.", file=sys.stderr)
        return 2

    report: dict = {"long_side": args.long_side, "seed": SEED, "val_fraction": VAL_FRACTION, "splits": {}}
    if args.dry_run:
        for split, d in (("train", args.train), ("test", args.test)):
            f = discover(d)
            print(split, {k: (len(v) if hasattr(v, "__len__") else v) for k, v in f.items()},
                  "csv:", {c: p.name for c, p in f["csv"].items()}, "fallback:", {c: p.name for c, p in f["csv_fallback"].items()})
        return 0

    for sub in ("images", "masks_disc", "masks_cup"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    rows = process_split("train", args.train, args.out, args.long_side, report)
    rows += process_split("test", args.test, args.out, args.long_side, report)
    if not rows:
        print("Nothing was prepared. Run with --dry-run to see what was found, and send me that output.", file=sys.stderr)
        return 1
    assign_val(rows)

    cols = list(rows[0].keys())
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["id"])))

    report["counts"] = {s: dict(Counter(r["camera"] for r in rows if r["split"] == s)) for s in ("train", "val", "test")}
    report["labels"] = {s: dict(Counter(("suspect" if r["label"] else "normal") if r["label"] is not None else "unlabelled"
                                        for r in rows if r["split"] == s)) for s in ("train", "val", "test")}
    report["vcdr_sanity"] = sanity(rows)
    report["masks_with_stray_blobs"] = {"disc": sum(r["disc_blobs"] > 1 for r in rows), "cup": sum(r["cup_blobs"] > 1 for r in rows)}
    print("masks that had stray extra blobs (removed):", report["masks_with_stray_blobs"])
    report["cup_outside_disc_images"] = sum(1 for r in rows if r["cup_outside_disc_px"] > 0)
    (args.out / "prep_report.json").write_text(json.dumps(report, indent=2, default=str))

    print("\n=== Summary ===")
    print("kept per split/camera:", json.dumps(report["counts"]))
    print("labels:", json.dumps(report["labels"]))
    print("VCDR check:", json.dumps(report["vcdr_sanity"]))
    for s, r in report["splits"].items():
        print(f"   unlabelled by camera: {r.get('unlabelled_by_camera')}")
        for cam, files in r.get("csv_diagnostics", {}).items():
            for fn, d in files.items():
                print(f"   {cam}/{fn}: label column={d['decision_column']!r}, rows={d['rows']}, recognised={d['recognised_decisions']}, unrecognised={d['unrecognised_values']}")
        print(f"{s}: images found {r['n_images']}, kept {r['n_kept']}, skipped {len(r['skipped'])}, without label {r['n_images_without_label']}")
        for item in r["skipped"][:5]:
            print("   skipped:", item)
    size_mb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 1e6
    print(f"Output size: {size_mb:.0f} MB in {args.out}. Upload this folder to Kaggle as a private dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
