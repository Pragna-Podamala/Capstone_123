"""Remove images that were saved BEFORE the upload gate existed but are not fundus photographs (charts, screenshots, posters...).

    python -m scripts.purge_non_fundus            # dry run: only lists what would be removed
    python -m scripts.purge_non_fundus --apply    # actually delete (database rows + the image files)

Every stored image is re-checked with the CURRENT fundus gate. An image is removed only when it is judged "not a fundus photograph"
AND no doctor has reviewed it (a doctor's review is clinical work and is never deleted here - those are listed for manual handling).
Its predictions / optic-disc analyses are removed with it. Visits left without any image are only reported, never deleted.
Back up data/app.db and data/images first. Afterwards use "Recompute risk" on affected visits (or upload a new image) so the
risk summary no longer counts the removed image.
"""
from __future__ import annotations

import argparse

from PIL import Image
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import make_engine
from app.modules.glaucoma.models import GlaucomaAnalysis, GlaucomaReview
from app.modules.imaging.quality import assess_quality, non_fundus_reason
from app.modules.imaging.storage import LocalStorage
from app.modules.reviews.models import DoctorReview
from app.modules.screenings.models import FundusImage, Prediction, Screening


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete for real (default is a dry run)")
    args = ap.parse_args()

    settings = Settings()
    storage = LocalStorage(settings.storage_dir)
    removed = kept = missing = 0
    touched: set[str] = set()
    with Session(make_engine(settings.database_url)) as db:
        for img in db.scalars(select(FundusImage).order_by(FundusImage.uploaded_at)).all():
            try:
                with Image.open(storage.path(img.storage_key)) as im:
                    reason = non_fundus_reason(assess_quality(im, settings.quality))
            except FileNotFoundError:
                missing += 1
                print(f"  ? file missing on disk, skipped: {img.original_filename} ({img.id[:8]})")
                continue
            if not reason:
                kept += 1
                continue
            pred_ids = list(db.scalars(select(Prediction.id).where(Prediction.image_id == img.id)))
            ana_ids = list(db.scalars(select(GlaucomaAnalysis.id).where(GlaucomaAnalysis.image_id == img.id)))
            n_rev = (db.scalar(select(func.count()).select_from(DoctorReview).where(DoctorReview.prediction_id.in_(pred_ids))) if pred_ids else 0) + \
                    (db.scalar(select(func.count()).select_from(GlaucomaReview).where(GlaucomaReview.analysis_id.in_(ana_ids))) if ana_ids else 0)
            tag = f"{img.eye.value:5} {img.original_filename!r} (screening {img.screening_id[:8]}, image {img.id[:8]})"
            if n_rev:
                kept += 1
                print(f"  ! NOT FUNDUS but reviewed by a doctor ({n_rev} review(s)) - left in place: {tag}")
                continue
            print(f"  {'DELETE' if args.apply else 'would delete'}: {tag}\n      {reason}")
            removed += 1
            touched.add(img.screening_id)
            if args.apply:
                if ana_ids:
                    db.execute(delete(GlaucomaAnalysis).where(GlaucomaAnalysis.id.in_(ana_ids)))
                if pred_ids:
                    db.execute(delete(Prediction).where(Prediction.id.in_(pred_ids)))
                db.delete(img)
                db.flush()
                storage.delete(img.storage_key)
        if args.apply:
            db.commit()
        empty = [s.id for s in db.scalars(select(Screening).where(Screening.id.in_(touched))) if not s.images] if touched else []
    print(f"\n{'Removed' if args.apply else 'Would remove'} {removed} image(s); {kept} kept; {missing} with a missing file.")
    if empty:
        print(f"{len(empty)} visit(s) now have no image at all (not deleted): " + ", ".join(e[:8] for e in empty))
    if not args.apply and removed:
        print("Dry run only. Re-run with --apply to delete.")


if __name__ == "__main__":
    main()
