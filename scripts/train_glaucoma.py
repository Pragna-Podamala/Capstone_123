# %% [markdown]
# # Glaucoma: optic disc / cup segmentation (Kaggle training notebook)
# Trains two small U-Nets on the prepared Chakshu data, evaluates them on the held-out test split, and writes every artifact
# (weights, config, metrics, predictions, figures) to `/kaggle/working/glaucoma_unet_v1/` and a zip of it.
#
# **Before running:** Internet must be ON once (it fetches the ImageNet encoder weights). With a GPU the full setup is used; with no GPU
# it switches to a lighter CPU setup automatically (small ResNet-18 U-Nets, cached images, fewer epochs).
# Add your prepared dataset with "Add Input" (Kaggle), or set GLAUCOMA_DATA / GLAUCOMA_OUT when running as a script on your computer.
# Research prototype. Not a medical device.

# %%
import csv, hashlib, json, os, random, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()))
import glaucoma_seg as gs

QUICK = bool(os.environ.get("GLAUCOMA_QUICK"))          # tiny smoke test (used only for development)
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_MODE = DEVICE == "cpu" or os.environ.get("GLAUCOMA_MODE") == "cpu"   # no GPU found -> lighter settings automatically
if CPU_MODE:
    DEVICE = "cpu"
    torch.set_num_threads(os.cpu_count() or 2)
cfg = gs.default_config()
if CPU_MODE:   # lighter model and smaller inputs: roughly 4x cheaper per image, a little less detail
    cfg["localiser"].update(backbone="resnet18", size=192)
    cfg["segmenter"].update(backbone="resnet18", size=256)
    LOC_EPOCHS, SEG_EPOCHS, BATCH, WORKERS, CACHE_SIDE = 6, 15, 8, 0, 1024
else:
    LOC_EPOCHS, SEG_EPOCHS, BATCH, WORKERS, CACHE_SIDE = 12, 30, 16, 4, None
if QUICK:
    LOC_EPOCHS = SEG_EPOCHS = int(os.environ.get("GLAUCOMA_EPOCHS", 1)); BATCH = 4; WORKERS = 0
    cfg["localiser"]["size"], cfg["segmenter"]["size"] = 128, 128
PRETRAINED = not QUICK

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if os.environ.get("GLAUCOMA_DATA"):
    MANIFEST = Path(os.environ["GLAUCOMA_DATA"]) / "manifest.csv"
else:
    MANIFEST = next(Path("/kaggle/input").rglob("manifest.csv"), None) if Path("/kaggle/input").exists() else None
if MANIFEST is None or not MANIFEST.exists():
    raise SystemExit("Dataset not found. On Kaggle: add your dataset with 'Add Input'. On your computer: set GLAUCOMA_DATA to the folder that contains manifest.csv.")
DATA = MANIFEST.parent
OUT = Path(os.environ.get("GLAUCOMA_OUT") or ("/kaggle/working/glaucoma_unet_v1" if Path("/kaggle/working").exists() else "glaucoma_unet_v1"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
print("device", DEVICE, "| cpu_mode", CPU_MODE, "| threads", torch.get_num_threads(), "| data", DATA, "| out", OUT)

# %% [markdown]
# ## Data

# %%
df = pd.read_csv(MANIFEST)
print(df.groupby(["split", "camera"]).size().unstack(fill_value=0))
rows = {s: df[df.split == s].to_dict("records") for s in ("train", "val", "test")}
if QUICK:
    rows = {s: r[:8] for s, r in rows.items()}


def load_img(r): return Image.open(DATA / "images" / f"{r['id']}.jpg").convert("RGB")
def load_mask(r, kind): return Image.open(DATA / f"masks_{kind}" / f"{r['id']}.png").convert("L")

_CACHE: dict = {}


def fetch(r):
    """(image, disc mask, cup mask) for TRAINING. On CPU the photos are decoded once, shrunk to CACHE_SIDE and kept in memory,
    so the CPU is spent on the network and not on re-reading JPEGs every epoch. Evaluation always reads the full-size files."""
    if CACHE_SIDE and r["id"] in _CACHE:
        return _CACHE[r["id"]]
    im, d, c = load_img(r), load_mask(r, "disc"), load_mask(r, "cup")
    if CACHE_SIDE and max(im.size) > CACHE_SIDE:
        k = CACHE_SIDE / max(im.size); size = (round(im.width * k), round(im.height * k))
        im, d, c = im.resize(size, Image.LANCZOS), d.resize(size, Image.NEAREST), c.resize(size, Image.NEAREST)
    if CACHE_SIDE:
        _CACHE[r["id"]] = (im, d, c)
    return im, d, c


def augment(im, masks, rng):
    """Small, label-preserving changes. Applied identically to the image and its masks."""
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT); masks = [m.transpose(Image.FLIP_LEFT_RIGHT) for m in masks]
    a = rng.uniform(-20, 20)
    im = im.rotate(a, Image.BILINEAR); masks = [m.rotate(a, Image.NEAREST) for m in masks]
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.25))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.25))
    g = np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    im = Image.fromarray(np.clip(np.asarray(im, np.float32) * g, 0, 255).astype(np.uint8))
    return im, masks


def to_mask_tensor(m, size):
    return torch.from_numpy((np.asarray(m.resize((size, size), Image.NEAREST)) > 127).astype(np.float32))


class LocDataset(Dataset):
    """Stage 1: whole photo (padded square) -> disc mask."""
    def __init__(self, items, train): self.items, self.train, self.S = items, train, cfg["localiser"]["size"]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        r = self.items[i]; rng = random.Random(SEED * 7919 + i + (int(time.time() * 1000) if self.train else 0))
        im0, d0, _ = fetch(r)
        im, ox, oy = gs.pad_square(im0); d = gs.pad_square(d0.convert("RGB"))[0].convert("L")
        if self.train: im, (d,) = augment(im, [d], rng)
        return gs.to_tensor(im.resize((self.S, self.S), Image.BILINEAR), cfg), to_mask_tensor(d, self.S)[None]


class CropDataset(Dataset):
    """Stage 2: crop around the disc (ground-truth box with jitter, so the model tolerates localiser error) -> disc + cup masks."""
    def __init__(self, items, train):
        self.items, self.train, self.S, self.f = items, train, cfg["segmenter"]["size"], cfg["segmenter"]["crop_factor"]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        r = self.items[i]; rng = random.Random(SEED * 104729 + i + (int(time.time() * 1000) if self.train else 0))
        im0, d0, c0 = fetch(r)
        x0, y0, x1, y1 = gs.bbox(np.asarray(d0) > 127)
        cx, cy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        if self.train:
            cx += rng.uniform(-0.12, 0.12) * size; cy += rng.uniform(-0.12, 0.12) * size; size *= rng.uniform(0.85, 1.15)
        bx, by, side = gs.crop_box(cx, cy, size, self.f)
        win = (bx, by, bx + side, by + side)
        im, d, c = im0.crop(win), d0.crop(win), c0.crop(win)
        if self.train: im, (d, c) = augment(im, [d, c], rng)
        x = gs.to_tensor(im.resize((self.S, self.S), Image.BILINEAR), cfg)
        return x, torch.stack([to_mask_tensor(d, self.S), to_mask_tensor(c, self.S)])


def loader(ds, shuffle): return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=WORKERS, drop_last=shuffle and len(ds) > BATCH, pin_memory=DEVICE == "cuda")


# %% [markdown]
# ## Training (shared loop)

# %%
def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter, tot = (p * y).sum((2, 3)), p.sum((2, 3)) + y.sum((2, 3))
    return bce + (1 - (2 * inter + 1) / (tot + 1)).mean()


@torch.no_grad()
def val_dice(model, dl):
    model.eval(); inter = tot = 0
    for x, y in dl:
        pr = (torch.sigmoid(model(x.to(DEVICE))) > 0.5).float().cpu()
        inter = inter + (pr * y).sum((2, 3)).sum(0); tot = tot + (pr.sum((2, 3)) + y.sum((2, 3))).sum(0)
    return ((2 * inter + 1e-6) / (tot + 1e-6)).tolist()      # Dice per output channel, pooled over the split


def train_model(name, model, train_dl, val_dl, epochs, lr, log):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(train_dl)), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, best_state = -1, None
    for ep in range(1, epochs + 1):
        t0 = time.time(); model.train(); tl = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        d = val_dice(model, val_dl); score = float(np.mean(d))
        log.append({"stage": name, "epoch": ep, "train_loss": round(tl / len(train_dl), 4), "val_dice": [round(v, 4) for v in d], "seconds": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


def make_unet(backbone, n_out):
    """Pretrained ImageNet encoder. Order: a file you put in the dataset (pretrained/resnet18-*.pth, no internet needed), else a download."""
    if PRETRAINED:
        files = sorted(DATA.rglob(f"{backbone}*.pth"))
        if files:
            m = gs.UNet(backbone, n_out, pretrained=False)
            gs.load_encoder_weights(m, torch.load(files[0], map_location="cpu", weights_only=True))
            print(f"{backbone}: pretrained weights loaded from {files[0].name}")
            return m
    try:
        return gs.UNet(backbone, n_out, pretrained=PRETRAINED)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Could not get the pretrained {backbone} weights ({type(e).__name__}). Either turn Internet on, or put the file "
                         f"(e.g. {backbone}-xxxx.pth) in a 'pretrained' folder inside your dataset. Training from scratch would be much worse, so it is not done silently.")


log: list[dict] = []
t_start = time.time()
# Stage 1: disc localiser
loc = make_unet(cfg["localiser"]["backbone"], 1)
best_loc = train_model("localiser", loc, loader(LocDataset(rows["train"], True), True), loader(LocDataset(rows["val"], False), False), LOC_EPOCHS, 5e-4, log)
# Stage 2: disc + cup segmenter
seg = make_unet(cfg["segmenter"]["backbone"], 2)
best_seg = train_model("segmenter", seg, loader(CropDataset(rows["train"], True), True), loader(CropDataset(rows["val"], False), False), SEG_EPOCHS, 3e-4, log)
train_minutes = round((time.time() - t_start) / 60, 1)
print("best val Dice  localiser:", round(best_loc, 4), " segmenter (disc, cup mean):", round(best_seg, 4), "| minutes:", train_minutes)

torch.save(loc.state_dict(), OUT / "localiser.pt"); torch.save(seg.state_dict(), OUT / "segmenter.pt")
(OUT / "preprocess_config.json").write_text(json.dumps(cfg, indent=2))
pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)
models = gs.load_models(OUT, DEVICE)            # reload from disk exactly as the backend will

# %% [markdown]
# ## End-to-end evaluation (localiser -> crop -> segmenter), against the doctors' STAPLE masks

# %%
def dice_iou(p, g):
    i, u, s = (p & g).sum(), (p | g).sum(), p.sum() + g.sum()
    return (2 * i / s if s else 1.0), (i / u if u else 1.0)


def evaluate(items):
    out = []
    for r in items:
        im = load_img(r); w, h = im.size
        res = gs.predict(im, models, out_long_side=max(w, h))
        gd, gc = np.asarray(load_mask(r, "disc")) > 127, np.asarray(load_mask(r, "cup")) > 127
        rec = {"id": r["id"], "camera": r["camera"], "status": res.status, "reasons": " | ".join(res.reasons), "vcdr_gt": r["vcdr_mask"],
               "vcdr_csv": r.get("vcdr_csv"), "label": r.get("label"), **res.features}
        if res.disc_mask is not None and res.disc_mask.shape == gd.shape:
            rec["disc_dice"], rec["disc_iou"] = dice_iou(res.disc_mask.astype(bool), gd)
        else:
            rec["disc_dice"] = rec["disc_iou"] = 0.0           # a failure counts as zero overlap, never dropped
        if res.cup_mask is not None and res.cup_mask.shape == gc.shape:
            rec["cup_dice"], rec["cup_iou"] = dice_iou(res.cup_mask.astype(bool), gc)
        else:
            rec["cup_dice"] = rec["cup_iou"] = 0.0
        rec["vcdr_pred"] = res.vcdr
        out.append(rec)
    return pd.DataFrame(out)


def summarize(p):
    ok = p[p.vcdr_pred.notna()]
    e = ok.vcdr_pred - ok.vcdr_gt
    s = {"n": len(p), "fail_rate": round(float((p.status == "fail").mean()), 4), "review_rate": round(float((p.status == "review").mean()), 4),
         "disc_dice": round(float(p.disc_dice.mean()), 4), "disc_iou": round(float(p.disc_iou.mean()), 4),
         "cup_dice": round(float(p.cup_dice.mean()), 4), "cup_iou": round(float(p.cup_iou.mean()), 4)}
    if len(ok) >= 3:
        s.update(vcdr_mae=round(float(e.abs().mean()), 4), vcdr_rmse=round(float(np.sqrt((e ** 2).mean())), 4), vcdr_bias=round(float(e.mean()), 4),
                 vcdr_pearson_r=round(float(np.corrcoef(ok.vcdr_pred, ok.vcdr_gt)[0, 1]), 4) if ok.vcdr_pred.nunique() > 1 else None)
        good = ok[ok.status == "ok"]
        if len(good):
            s["vcdr_mae_status_ok_only"] = round(float((good.vcdr_pred - good.vcdr_gt).abs().mean()), 4); s["n_status_ok"] = len(good)
    return s


metrics = {"config": cfg, "train_minutes": train_minutes, "best_val_dice": {"localiser": round(best_loc, 4), "segmenter": round(best_seg, 4)},
           "seed": SEED, "epochs": {"localiser": LOC_EPOCHS, "segmenter": SEG_EPOCHS}, "device": DEVICE, "torch": torch.__version__, "quick_smoke_test": QUICK}
preds = {}
for split in ("val", "test"):
    p = evaluate(rows[split]); preds[split] = p
    p.to_csv(OUT / f"{split}_predictions.csv", index=False)
    metrics[split] = {"all": summarize(p), **{f"camera_{c}": summarize(g) for c, g in p.groupby("camera")}}
    print(split, json.dumps(metrics[split]["all"]))

# glaucoma-suspect check (labelled images only): does the VCDR separate suspects from normals?
try:
    from sklearn.metrics import roc_auc_score
    t = preds["test"]; t = t[t.label.notna() & t.vcdr_pred.notna()]
    if t.label.nunique() == 2:
        metrics["test"]["suspect_auc"] = {"n_labelled": len(t), "predicted_vcdr": round(float(roc_auc_score(t.label, t.vcdr_pred)), 4),
                                          "ground_truth_mask_vcdr": round(float(roc_auc_score(t.label, t.vcdr_gt)), 4)}
        print("suspect AUC", metrics["test"]["suspect_auc"])
except Exception as e:  # noqa: BLE001
    print("AUC skipped:", e)

# %% [markdown]
# ## Figures and export

# %%
def outlines(im, d, c):
    a = np.asarray(im.convert("RGB")).copy()
    from scipy import ndimage
    for m, col in ((d, (0, 255, 0)), (c, (255, 220, 0))):
        m = m.astype(bool); a[m & ~ndimage.binary_erosion(m, iterations=2)] = col
    return Image.fromarray(a)


t = preds["test"].copy(); t["err"] = (t.vcdr_pred - t.vcdr_gt).abs().fillna(9)
pick = list(t.sort_values("err", ascending=False).id[:4]) + list(t.sample(min(4, len(t)), random_state=SEED).id)
byid = {r["id"]: r for r in rows["test"]}
for k in dict.fromkeys(pick):
    r = byid[k]; im = load_img(r); w, h = im.size
    res = gs.predict(im, models, out_long_side=max(w, h))
    if res.box is None: continue
    x0, y0, side = res.box; win = (x0, y0, x0 + side, y0 + side)
    gt = outlines(im, np.asarray(load_mask(r, "disc")) > 127, np.asarray(load_mask(r, "cup")) > 127).crop(win).resize((320, 320))
    pr = (gs.overlay(im, res, crop=True) if res.disc_mask is not None else im.crop(win)).resize((320, 320))
    sheet = Image.new("RGB", (640, 350), (20, 20, 20)); sheet.paste(gt, (0, 30)); sheet.paste(pr, (320, 30))
    ImageDraw.Draw(sheet).text((6, 8), f"{k}  doctors VCDR {r['vcdr_mask']}   |   model VCDR {res.vcdr}  status {res.status}", fill=(255, 255, 255))
    sheet.save(OUT / "figures" / f"{k}.jpg", quality=90)

manifest_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
(OUT / "export_manifest.json").write_text(json.dumps({
    "model_tag": cfg["model_tag"], "weights_sha256": models.weights_sha256, "data_manifest_sha256": manifest_sha,
    "n_images": {s: len(r) for s, r in rows.items()}, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "torch": torch.__version__, "note": "Trained on Chakshu (STAPLE consensus masks). Research prototype; not clinically validated."}, indent=2))
shutil.copy(Path(gs.__file__), OUT / "glaucoma_seg.py")
zip_path = shutil.make_archive(str(OUT.parent / OUT.name), "zip", OUT)
print("DONE. Download:", zip_path)
print(json.dumps({s: metrics[s]["all"] for s in ("val", "test")}, indent=1))
