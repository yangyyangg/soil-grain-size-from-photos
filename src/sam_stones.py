"""Segment stones with SAM (automatic masks) on 4.5 px/mm photos.

Saves data/proc/g4.5/sam_stones.pkl: one row per accepted mask with the image
file, sample group, area (px), equivalent diameter (mm), predicted IoU and
stability, plus each image's total area. Masks are de-duplicated greedily
(best score first, < 20 % overlap with already accepted masks) and masks
covering > 25 % of the image (matrix / background) are dropped.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import pipeline

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA  # noqa: E402

PPM = 4.5
PROC = DATA / "proc" / "g4.5"
out_f = PROC / "sam_stones.pkl"
gen = pipeline("mask-generation", model="facebook/sam-vit-large", device=0)

ci = pd.read_csv(PROC / "comp_index.csv")
ci["group"] = np.where(ci.source == "comp_train", "comp:", "test:") + ci.sample_id
done = pd.read_pickle(out_f) if out_f.exists() else None
rows, img_rows = ([], []) if done is None else (done.attrs["rows"], done.attrs["imgs"])
seen = {r["file"] for r in img_rows}
t0 = time.time()
for k, r in enumerate(ci.itertuples()):
    if r.file in seen:
        continue
    im = Image.open(DATA / r.file).convert("RGB")
    W, H = im.size
    res = gen(im, points_per_batch=64, pred_iou_thresh=0.86, stability_score_thresh=0.90,
              output_bboxes_mask=False)
    masks = [np.asarray(m, bool) for m in res["masks"]]
    scores = np.asarray(res["scores"], float) if "scores" in res else np.ones(len(masks))
    order = np.argsort(-scores)
    taken = np.zeros((H, W), bool)
    for i in order:
        m = masks[i]
        a = int(m.sum())
        if a < 12 or a > 0.25 * H * W:
            continue
        if (m & taken).sum() > 0.2 * a:
            continue
        taken |= m
        rows.append(dict(file=r.file, group=r.group, area=a, d_eq=2 * np.sqrt(a / np.pi) / PPM, score=float(scores[i])))
    img_rows.append(dict(file=r.file, group=r.group, area_total=H * W, n_masks=len(masks)))
    print(f"{k+1}/{len(ci)} {r.group} masks {len(masks)} kept {sum(1 for x in rows if x['file']==r.file)} "
          f"{time.time()-t0:.0f}s", flush=True)
    if (k + 1) % 10 == 0 or k == len(ci) - 1:
        df = pd.DataFrame(rows)
        df.attrs["rows"], df.attrs["imgs"] = rows, img_rows
        df.to_pickle(out_f)
df = pd.DataFrame(rows)
df.attrs["rows"], df.attrs["imgs"] = rows, img_rows
df.to_pickle(out_f)
print("done", len(df), "masks over", len(img_rows), "images")
