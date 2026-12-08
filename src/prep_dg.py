"""Resample Deep Granulometry images (read straight from the zips) to GSD px/mm.

usage: prep_dg.py <fine|coarse> [GSD]
Writes data/proc/g{GSD}/dg_<kind>/<curve>__<k>.jpg and dg_<kind>_index.csv
with the 11-point target and mask for each image.
"""
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, central_crop, dg_target  # noqa: E402

kind = sys.argv[1]
GSD = float(sys.argv[2]) if len(sys.argv) > 2 else 4.5
NATIVE = {"fine": 1 / 0.0285, "coarse": 1 / 0.125}[kind]  # px/mm stated by the dataset
CROP = {"fine": 0.88, "coarse": float(sys.argv[3]) if len(sys.argv) > 3 else 0.9}[kind]  # drop vessel edges
zpath = DATA / "external" / "deep_granulometry" / f"{kind.capitalize()}AggregateData.zip"
out = DATA / "proc" / f"g{GSD:g}" / f"dg_{kind}"
out.mkdir(parents=True, exist_ok=True)

z = zipfile.ZipFile(zpath)
names = z.namelist()
labels = {Path(n).stem: n for n in names if "/Label/" in n and n.endswith(".txt")}
imgs = [n for n in names if "/Images/" in n and n.lower().endswith((".jpg", ".jpeg", ".png"))]
rows, sizes = [], []
for n in imgs:
    curve = n.split("/")[-2]
    stem = Path(n).stem
    if stem not in labels:
        print("no label for", n)
        continue
    fr = [float(v) for v in z.read(labels[stem]).decode().split()]
    y, m = dg_target(kind, fr)
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(n)))).convert("RGB")
    sizes.append(im.size)
    im = central_crop(im, CROP)
    a = np.asarray(im)
    s = GSD / NATIVE
    a = cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    k = sum(r["group"] == f"dg_{kind}:{curve}" for r in rows)
    f = out / f"{curve}__{k}.jpg"
    Image.fromarray(a).save(f, quality=95)
    rows.append(dict(file=str(f.relative_to(DATA)), source=f"dg_{kind}", group=f"dg_{kind}:{curve}",
                     h=a.shape[0], w=a.shape[1], **{c: v for c, v in zip(COLS, y)},
                     **{f"m_{c}": b for c, b in zip(COLS, m)}, raw=" ".join(map(str, fr))))
df = pd.DataFrame(rows)
df.to_csv(out.parent / f"dg_{kind}_index.csv", index=False)
print(kind, "images:", len(df), "curves:", df.group.nunique())
print("native sizes:", pd.Series(sizes).value_counts().head())
print("resized h,w median:", df.h.median(), df.w.median())
print("labels constant within curve:", (df.groupby("group").raw.nunique() == 1).all())
print(df.groupby("group")[COLS].first().round(1).head(8))
