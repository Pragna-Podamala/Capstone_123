"""Measure how well the left/right estimator works on YOUR images (needed for the report: accuracy on real data).

    python -m scripts.check_laterality  data/left_eyes  data/right_eyes
    python -m scripts.check_laterality  --left folder_of_left --right folder_of_right [--csv out.csv]

Give it a folder of images you KNOW are left eyes and a folder you KNOW are right eyes (e.g. from the Chaksu/RFMiD metadata).
Prints: correct / wrong / undecided counts and the confusion matrix. 'Undecided' = the estimator declined (disc near the centre,
no clear disc, disc/macula disagree). Wrong answers here are what would raise a false 'possible_eye_mismatch' warning.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

from app.core.config import QualityThresholds
from app.modules.imaging.laterality import estimate_laterality

EXT = {".jpg", ".jpeg", ".png"}


def files(folder: Path) -> list[Path]:
    return sorted(f for f in folder.rglob("*") if f.suffix.lower() in EXT)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=Path, required=True, help="folder of images known to be LEFT eyes")
    ap.add_argument("--right", type=Path, required=True, help="folder of images known to be RIGHT eyes")
    ap.add_argument("--csv", type=Path, default=None)
    a = ap.parse_args()
    t = QualityThresholds()
    rows, conf = [], {("left", "left"): 0, ("left", "right"): 0, ("left", None): 0, ("right", "right"): 0, ("right", "left"): 0, ("right", None): 0}
    for truth, folder in (("left", a.left), ("right", a.right)):
        for f in files(folder):
            with Image.open(f) as im:
                est = estimate_laterality(im, t)
            conf[(truth, est["eye"])] += 1
            rows.append([str(f), truth, est["eye"], est["confidence"], est["disc_offset"], est["reason"]])
    n = len(rows)
    decided = sum(v for (tr, pr), v in conf.items() if pr)
    correct = conf[("left", "left")] + conf[("right", "right")]
    print(f"images: {n}   decided: {decided} ({decided / max(n, 1):.0%})   correct when decided: {correct}/{max(decided, 1)} ({correct / max(decided, 1):.0%})")
    print("                predicted left   predicted right   undecided")
    for tr in ("left", "right"):
        print(f"true {tr:<6}      {conf[(tr, 'left')]:>10}   {conf[(tr, 'right')]:>14}   {conf[(tr, None)]:>8}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "truth", "estimate", "confidence", "disc_offset", "reason"]); w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
