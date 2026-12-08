"""Frozen-backbone tile features, averaged per image.

usage: feats.py <timm_arch> [tile=168]
Saves data/proc/g4.5/feats/<arch>.parquet: one row per image (file, source,
group, feature columns f0..fN = mean over tiles, then std over tiles).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, load_labels  # noqa: E402

arch = sys.argv[1]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 168
PROC = DATA / "proc" / "g4.5"
dev = "cuda"

lab = load_labels()
ci = pd.read_csv(PROC / "comp_index.csv")
ci["group"] = np.where(ci.source == "comp_train", "comp:", "test:") + ci.sample_id
ci["source"] = ci.source.map({"comp_train": "comp", "comp_test": "test"})
parts = [ci]
for s in ["dg_fine", "dg_coarse"]:
    d = pd.read_csv(PROC / f"{s}_index.csv")
    parts.append(d[d.groupby("group").cumcount() < 12])  # 12 photos per curve is plenty
items = pd.concat(parts, ignore_index=True)

kw = dict(pretrained=True, num_classes=0)
if "vit" in arch or "dinov2" in arch:
    kw["dynamic_img_size"] = True
net = timm.create_model(arch, **kw).to(dev).eval()
cfg = timm.data.resolve_data_config({}, model=net)
mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)


def grayworld(a):
    a = a.astype(np.float32)
    ch = a.reshape(-1, 3).mean(0)
    a = a * (ch.mean() / ch)
    # per-image brightness/contrast to a fixed mid-grey distribution
    a = (a - a.mean()) / (a.std() + 1e-6) * 0.18 + 0.45
    return np.clip(a, 0, 1)


@torch.no_grad()
def embed(path):
    a = grayworld(np.asarray(Image.open(DATA / path).convert("RGB")))
    h, w = a.shape[:2]
    if h < T or w < T:
        a = np.pad(a, ((0, max(0, T - h)), (0, max(0, T - w)), (0, 0)), mode="reflect"); h, w = a.shape[:2]
    ys = np.linspace(0, h - T, max(1, math.ceil((h - T) / T) + 1)).round().astype(int)
    xs = np.linspace(0, w - T, max(1, math.ceil((w - T) / T) + 1)).round().astype(int)
    tiles = np.stack([a[y:y + T, x:x + T] for y in np.unique(ys) for x in np.unique(xs)])
    x = (torch.from_numpy(tiles).permute(0, 3, 1, 2).to(dev) - mean) / std
    fs = []
    for v in [x, x.flip(3), x.flip(2), x.transpose(2, 3)]:
        for i in range(0, len(v), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fs.append(net(v[i:i + 128]).float().cpu())
    f = torch.cat(fs).reshape(4, len(x), -1).mean(0)
    return torch.cat([f.mean(0), f.std(0)]).numpy()


F = np.stack([embed(p) for p in items.file])
out = pd.DataFrame(F, columns=[f"f{i}" for i in range(F.shape[1])])
out.insert(0, "group", items.group.to_numpy())
out.insert(0, "source", items.source.to_numpy())
out.insert(0, "file", items.file.to_numpy())
for c in COLS:  # targets (NaN for test)
    out[c] = items[c].to_numpy() if c in items else np.nan
comp_rows = out.source == "comp"
for c in COLS:
    out.loc[comp_rows, c] = out.loc[comp_rows, "group"].str.removeprefix("comp:").map(lab[c]).to_numpy()
    mcol = f"m_{c}"
    out[mcol] = items[mcol].to_numpy() if mcol in items else True
    out.loc[comp_rows, mcol] = True
(PROC / "feats").mkdir(exist_ok=True)
fn = PROC / "feats" / f"{arch.replace('/', '_')}_t{T}.pkl"
out.to_pickle(fn)
print(fn, out.shape)
