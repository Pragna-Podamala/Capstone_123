"""Loads the optic disc/cup U-Nets. The code lives next to the weights (models/glaucoma_unet_v1/glaucoma_seg.py) so a model
version is one self-contained folder. Returns None when the folder is incomplete or the weights fail the integrity check:
the rest of the app keeps working without it."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from app.core.config import Settings

log = logging.getLogger(__name__)
REQUIRED = ("glaucoma_seg.py", "preprocess_config.json", "localiser.pt", "segmenter.pt")


@dataclass
class GlaucomaInfo:
    tag: str
    weights_sha256: str
    config_sha256: str


class GlaucomaEngine:
    """analyse(path) -> (glaucoma_seg.GlaucomaResult, elapsed ms).

    Inference is serialised with a lock: the two U-Nets are shared in-process objects, requests run in a thread pool, and
    two simultaneous forward passes would double peak memory and contend for the same CPU/GPU. Image decoding happens
    outside the lock; only the model call is serialised. (The ConvNeXt engine does the same.)"""

    def __init__(self, seg_module, models, config_path: Path):
        self._seg, self._models = seg_module, models
        self._lock = threading.Lock()
        w = models.weights_sha256
        combined = hashlib.sha256((w["localiser.pt"] + w["segmenter.pt"]).encode()).hexdigest()   # one id for the weight pair
        self.info = GlaucomaInfo(tag=models.tag, weights_sha256=combined,
                                 config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())

    def analyse(self, path: Path):
        with Image.open(path) as im:
            im.load()
        with self._lock:
            t0 = time.perf_counter()
            res = self._seg.predict(im, self._models)
            ms = int((time.perf_counter() - t0) * 1000)
        return res, ms


def _manifest_mismatch(d: Path, models) -> str | None:
    """If the folder ships an export_manifest.json, the loaded weight hashes must match it."""
    mf = d / "export_manifest.json"
    if not mf.exists():
        return None
    expected = json.loads(mf.read_text()).get("weights_sha256", {})
    for name, want in expected.items():
        got = models.weights_sha256.get(name)
        if got != want:
            return f"{name}: expected sha256 {want[:12]}…, found {str(got)[:12]}…"
    return None


def load_glaucoma_engine(settings: Settings) -> GlaucomaEngine | None:
    d = Path(settings.glaucoma_model_dir)
    missing = [f for f in REQUIRED if not (d / f).exists()]
    if missing:
        log.warning("Glaucoma measurement model not loaded: missing %s in %s", ", ".join(missing), d)
        if settings.require_glaucoma_model:
            raise RuntimeError(f"Glaucoma model files missing: {missing}")
        return None
    try:
        spec = importlib.util.spec_from_file_location("glaucoma_seg", d / "glaucoma_seg.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod            # dataclasses resolve their annotations through sys.modules
        spec.loader.exec_module(mod)
        models = mod.load_models(d, settings.glaucoma_device)
        bad = _manifest_mismatch(d, models)
        if bad:
            raise RuntimeError(f"weights do not match export_manifest.json ({bad})")
        return GlaucomaEngine(mod, models, d / "preprocess_config.json")
    except Exception:
        log.exception("Glaucoma measurement model failed to load from %s", d)
        if settings.require_glaucoma_model:
            raise
        return None
