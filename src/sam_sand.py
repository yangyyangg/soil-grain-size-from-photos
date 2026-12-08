"""SAM grain measurement on sands at native resolution (19.5 px/mm).

Crops of CROP px (~20 mm) are upsampled to 1024 px for SAM, so a 0.2 mm
grain is ~10 px and a 0.63 mm grain ~32 px. Area-weighted cumulative
fractions at 0.2 / 0.63 / 2 mm (sieve size ~ K * equivalent diameter);
unsegmented area counts as finer than the smallest resolved grain.
Runs on the iPhone 16 test sands and on Deep Granulometry fine images
(resampled to the same px/mm) whose curves are known, to measure the bias.

usage: sam_sand.py [n_dg_curves]
"""
import io
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, central_crop, dg_target, image_index  # noqa: E402

PPM = 19.525
CROP = 400
UP = 1024 / CROP
N_DG = int(sys.argv[1]) if len(sys.argv) > 1 else 12
gen = pipeline("mask-generation", model="facebook/sam-vit-large", device=0)


def measure(a):
    """a: RGB crop at PPM px/mm (CROP x CROP). Returns list of equivalent diameters (mm) and areas (mm2)."""
    im = Image.fromarray(cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_CUBIC))
    res = gen(im, points_per_side=48, points_per_batch=64, pred_iou_thresh=0.86, stability_score_thresh=0.90)
    masks = [np.asarray(m, bool) for m in res["masks"]]
    scores = np.asarray(res.get("scores", np.ones(len(masks))), float)
    taken = np.zeros((1024, 1024), bool)
    out = []
    for i in np.argsort(-scores):
        m = masks[i]; ar = int(m.sum())
        if ar < 20 or ar > 0.1 * m.size or (m & taken).sum() > 0.2 * ar:
            continue
        taken |= m
        a_mm2 = ar / (UP * PPM) ** 2
        out.append((2 * np.sqrt(a_mm2 / np.pi), a_mm2))
    return out


def cum(grains, total_mm2, K=1.0):
    g = np.array(grains).reshape(-1, 2)
    res = {}
    for s in [0.2, 0.63, 2.0]:
        res[f"sam_{s:g}"] = 100 * (1 - g[K * g[:, 0] > s, 1].sum() / total_mm2)
    res["coverage"] = 100 * g[:, 1].sum() / total_mm2
    return res


def crops(a, n=2, seed=0):
    rng = np.random.default_rng(seed)
    h, w = a.shape[:2]
    return [a[y:y + CROP, x:x + CROP] for y, x in zip(rng.integers(0, h - CROP, n), rng.integers(0, w - CROP, n))]


rows = []
t0 = time.time()
total = CROP * CROP / PPM ** 2
# --- test sands (iPhone 16, native 19.5 px/mm)
idx = image_index()
sands = idx[(idx.split == "test") & (idx.camera == "iPhone 16")]
for r in sands.itertuples():
    a = np.asarray(central_crop(ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"), 0.7))
    for j, c in enumerate(crops(a, 2, seed=hash(r.path.name) % 1000)):
        rows.append(dict(src="test", group=r.sample_id, **cum(measure(c), total)))
    print(f"test {r.sample_id} {time.time()-t0:.0f}s", flush=True)
# --- Deep Granulometry fine (35.1 -> 19.5 px/mm), known curves
z = zipfile.ZipFile(DATA / "external" / "deep_granulometry" / "FineAggregateData.zip")
names = z.namelist()
labels = {Path(n).stem: n for n in names if "/Label/" in n and n.endswith(".txt")}
by_curve = {}
for n in names:
    if "/Images/" in n and n.lower().endswith(".jpg"):
        by_curve.setdefault(n.split("/")[-2], []).append(n)
curves = sorted(by_curve)[:: max(1, len(by_curve) // N_DG)][:N_DG]
for cv in curves:
    n = by_curve[cv][0]
    fr = [float(v) for v in z.read(labels[Path(n).stem]).decode().split()]
    y, _ = dg_target("fine", fr)
    im = central_crop(Image.open(io.BytesIO(z.read(n))).convert("RGB"), 0.88)
    a = np.asarray(im)
    a = cv2.resize(a, (round(a.shape[1] * PPM / 35.09), round(a.shape[0] * PPM / 35.09)), interpolation=cv2.INTER_AREA)
    for c in crops(a, 2, seed=1):
        rows.append(dict(src="dg_fine", group=cv, **cum(measure(c), total),
                         true_0p2=y[COLS.index("0.2")], true_0p63=y[COLS.index("0.63")], true_0p063=y[COLS.index("0.063")]))
    print(f"dg {cv} {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "runs" / "sam_sand.csv", index=False)
print(df.groupby(["src", "group"]).mean(numeric_only=True).round(1).to_string())
