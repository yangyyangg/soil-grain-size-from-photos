"""Quick EDA: index check, label-only LOSO baselines, contact sheets."""
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import COLS, ROOT, emd, image_index, load_labels, repair  # noqa: E402

out = ROOT / "notebooks" / "eda"
out.mkdir(parents=True, exist_ok=True)

idx = image_index()
lab = load_labels()
sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
print(idx.groupby(["split", "camera"]).size())
test_ids = set(idx.loc[idx.split == "test", "sample_id"])
print("test ids match sample_submission:", test_ids == set(sub.sample_id))
print("train ids match labels:", set(idx.loc[idx.split == "train", "sample_id"]) == set(lab.index))

# Label-only baselines, leave-one-sample-out
Y = lab[COLS].to_numpy()
n = len(Y)
uniform = np.array([9.09, 18.18, 27.27, 36.36, 45.45, 54.55, 63.64, 72.73, 81.82, 90.91, 100.0])
res = {"uniform (host baseline)": emd(Y, np.tile(uniform, (n, 1))).mean()}
for name, fn in [("mean", np.mean), ("median", np.median)]:
    pred = np.stack([fn(np.delete(Y, i, 0), axis=0) for i in range(n)])
    res[f"LOSO {name}"] = emd(Y, repair(pred)).mean()
# Oracle-ish: best single constant curve in-sample (L1 -> per-point median)
res["in-sample median (floor for constants)"] = emd(Y, np.tile(np.median(Y, 0), (n, 1))).mean()
for k, v in res.items():
    print(f"{k:40s} {v:7.2f}")

# Contact sheet: one photo per sample, centre crop at true scale (~40 mm field)
def tile(path, ppm, label, mm=40, px=360):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = int(mm * ppm)
    cx, cy = im.width // 2, im.height // 2
    crop = im.crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)).resize((px, px))
    full = im.copy()
    full.thumbnail((px, px))
    canvas = Image.new("RGB", (px * 2, px + 22), "white")
    canvas.paste(full, (0, 22))
    canvas.paste(crop, (px, 22))
    ImageDraw.Draw(canvas).text((4, 4), label, fill="black")
    return canvas


def sheet(rows, fname, ncol=3):
    tiles = [tile(r.path, r.ppm, r.label) for r in rows]
    w, h = tiles[0].size
    nrow = (len(tiles) + ncol - 1) // ncol
    S = Image.new("RGB", (w * ncol, h * nrow), "white")
    for i, t in enumerate(tiles):
        S.paste(t, ((i % ncol) * w, (i // ncol) * h))
    S.save(out / fname, quality=85)
    print("wrote", out / fname)


first = idx.groupby("sample_id").head(1).copy()
def lbl(r):
    if r.split == "train":
        y = lab.loc[r.sample_id]
        return f"{r.sample_id} {r.camera} | <0.063:{y['0.063']:.0f}% <2:{y['2']:.0f}% <20:{y['20']:.0f}%"
    return f"{r.sample_id} {r.camera}"
first["label"] = first.apply(lbl, axis=1)
tr = first[first.split == "train"].copy()
tr["fines"] = tr.sample_id.map(lab["0.063"])
sheet(list(tr.sort_values("fines").itertuples()), "train_sheet.jpg")
sheet(list(first[first.split == "test"].itertuples()), "test_sheet.jpg")
