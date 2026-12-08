"""Resample competition photos to a common ground sampling distance.

Central crop (drops tray walls), then INTER_AREA resize to GSD px/mm.
Writes data/proc/g{GSD}/comp_{split}/<sample_id>__<k>.png and an index CSV.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, central_crop, image_index  # noqa: E402

GSD = float(sys.argv[1]) if len(sys.argv) > 1 else 4.5
out_root = DATA / "proc" / f"g{GSD:g}"
rows = []
idx = image_index()
for sid, g in idx.groupby("sample_id", sort=False):
    for k, r in enumerate(g.itertuples()):
        if GSD / r.ppm > 1.15:
            continue
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB")
        im = central_crop(im)
        a = np.asarray(im)
        s = GSD / r.ppm
        if s > 1.15:  # skip photos that would need real upsampling
            continue
        if s > 1.02:
            print(f"note: upsampling {r.path.name} x{s:.2f}")
        a = cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
        d = out_root / f"comp_{r.split}"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{sid}__{k}.png"
        Image.fromarray(a).save(f)
        rows.append(dict(file=str(f.relative_to(DATA)), source=f"comp_{r.split}", sample_id=sid,
                         camera=r.camera, h=a.shape[0], w=a.shape[1]))
pd.DataFrame(rows).to_csv(out_root / "comp_index.csv", index=False)
print(pd.DataFrame(rows).groupby(["source", "camera"])[["h", "w"]].median())
