"""Photogranulometry (Plante St-Cyr et al. 2025, CC BY 4.0; Kaggle 4.5 px/mm subset
thunderdizzle/photogranulometry-soil-images-psd) -> training index for train.py.

usage: prep_pg.py [GSD]
Reads data/external/photogranulometry/raw/{samples.csv, images.csv, images/}; crops the tray walls,
resamples from the stated px/mm to GSD and writes data/proc/g{GSD}/pg/*.jpg + pg_index.csv.
Targets: the dataset's grid_* columns (log-linear interpolation of the lab curve, NaN outside the
measured range -> masked).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, central_crop  # noqa: E402

GSD = float(sys.argv[1]) if len(sys.argv) > 1 else 4.5
CROP = 0.92  # tray walls take ~3 % of each side
RAW = DATA / "external" / "photogranulometry" / "raw"
out = DATA / "proc" / f"g{GSD:g}" / "pg"
out.mkdir(parents=True, exist_ok=True)

smp = pd.read_csv(RAW / "samples.csv", dtype={"sample_id": str}).set_index("sample_id")
img = pd.read_csv(RAW / "images.csv", dtype={"sample_id": str})
grid = {c: f"grid_{c}mm" for c in COLS}
rows = []
for r in img.itertuples():
    y = smp.loc[r.sample_id, list(grid.values())].to_numpy(float)
    if np.isnan(y[COLS.index("2")]):
        continue  # no sieve curve
    im = central_crop(Image.open(RAW / "images" / r.file).convert("RGB"), CROP)
    a = np.asarray(im)
    s = GSD / float(r.px_per_mm)
    if abs(s - 1) > 1e-6:
        a = cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    f = out / r.file
    Image.fromarray(a).save(f, quality=95)
    rows.append(dict(file=str(f.relative_to(DATA)), source="pg", group=f"pg:{r.sample_id}",
                     h=a.shape[0], w=a.shape[1], state=r.state,
                     **{c: (0.0 if np.isnan(v) else v) for c, v in zip(COLS, y)},
                     **{f"m_{c}": not np.isnan(v) for c, v in zip(COLS, y)}))
df = pd.DataFrame(rows)
df.to_csv(out.parent / "pg_index.csv", index=False)
print("pg images:", len(df), "soils:", df.group.nunique(), "h,w median:", df.h.median(), df.w.median())
print("label coverage:", {c: int(df.groupby("group")[f"m_{c}"].first().sum()) for c in COLS})
