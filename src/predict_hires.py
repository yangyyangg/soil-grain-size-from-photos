"""Apply a saved full-fit model to processed images of given samples.

usage: predict_hires.py <run name> <sample_id> [sample_id ...]
Uses the run's args.json (gsd, arch, crop, color). Prints the curve per sample
and the within-2 mm split r(x) = F(x)/F(2).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, load_labels  # noqa: E402

run = sys.argv[1]
ids = sys.argv[2:]
A = json.load(open(ROOT / "runs" / run / "args.json"))
dev = "cuda"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = timm.create_model(A["arch"], pretrained=False, num_classes=0)
        self.h = nn.Linear(self.b.num_features, 11)

    def forward(self, x):
        return 100 * torch.cumsum(torch.softmax(self.h(self.b(x)).float(), 1), 1)


net = Net()
net.load_state_dict(torch.load(ROOT / "runs" / run / "full.pt", map_location="cpu"))
net = net.to(dev).eval()


def normalise(a):
    a = a.astype(np.float32)
    sub = a[::4, ::4].reshape(-1, 3)
    ch = sub.mean(0)
    if A["color"] == "grayworld":
        a = a * (ch.mean() / ch); v = sub * (ch.mean() / ch)
    elif A["color"] == "gray":
        a = np.repeat(a.mean(2, keepdims=True), 3, 2); v = np.repeat(sub.mean(1, keepdims=True), 3, 1)
    else:
        v = sub
    return (a - v.mean()) / (v.std() + 1e-6)


@torch.no_grad()
def predict(path):
    a = normalise(np.asarray(Image.open(path).convert("RGB")))
    c = A["crop"]; h, w = a.shape[:2]
    ys = np.unique(np.linspace(0, h - c, max(1, math.ceil((h - c) / (c / 2)) + 1)).round().astype(int))
    xs = np.unique(np.linspace(0, w - c, max(1, math.ceil((w - c) / (c / 2)) + 1)).round().astype(int))
    x = torch.from_numpy(np.stack([a[y:y + c, q:q + c] for y in ys for q in xs])).permute(0, 3, 1, 2).to(dev)
    outs = []
    for v in [x, x.flip(3), x.flip(2), x.transpose(2, 3)]:
        for i in range(0, len(v), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(net(v[i:i + 64]).float().cpu())
    return torch.cat(outs).mean(0).numpy()


ci = pd.read_csv(DATA / "proc" / f"g{A['gsd']:g}" / "comp_index.csv")
lab = load_labels()
for sid in ids:
    files = ci[ci.sample_id == sid].file
    p = np.mean([predict(DATA / f) for f in files], 0)
    print(f"{sid} ({len(files)} photos)")
    print("  pred F :", " ".join(f"{v:5.1f}" for v in p[:10]))
    print("  pred r :", " ".join(f"{100 * v / p[6]:5.1f}" for v in p[3:6]), "  (0.063, 0.2, 0.63 within <2mm)")
    if sid in lab.index:
        y = lab.loc[sid, COLS].to_numpy()
        print("  true r :", " ".join(f"{100 * v / y[6]:5.1f}" for v in y[3:6]))
