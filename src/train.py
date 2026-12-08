"""Crop-level CNN -> cumulative grain-size curve, trained with the EMD metric.

Sources (all pre-resampled to the same px/mm by prep_comp.py / prep_dg.py):
  comp_train (24 soils), dg_fine (34 curves), dg_coarse (33 curves).
Grouped K-fold: every photo of a soil/curve stays in one fold.

usage: train.py --name v1 [--sources comp,dg_fine,dg_coarse] [--folds 5] [--full]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, W, load_labels  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--gsd", type=float, default=4.5)
p.add_argument("--sources", default="comp,dg_fine,dg_coarse")
p.add_argument("--src_weight", default="comp:0.5,dg_fine:0.25,dg_coarse:0.25")
p.add_argument("--arch", default="convnext_tiny.fb_in22k_ft_in1k")
p.add_argument("--crop", type=int, default=176)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--steps", type=int, default=2500)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--color", default="grayworld", choices=["rgb", "grayworld", "gray"])
p.add_argument("--folds", type=int, default=5)
p.add_argument("--only_fold", type=int, default=-1)
p.add_argument("--full", action="store_true", help="also fit on all data and predict test")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--full_only", action="store_true", help="skip CV, only the full fit (implies --full)")
args = p.parse_args()

dev = "cuda"
torch.backends.cudnn.benchmark = True
out_dir = ROOT / "runs" / args.name
out_dir.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(out_dir / "args.json", "w"), indent=1)
PROC = DATA / "proc" / f"g{args.gsd:g}"
W_T = torch.tensor(W, dtype=torch.float32, device=dev)


# ---------------------------------------------------------------- data
def load_items():
    lab = load_labels()
    ci = pd.read_csv(PROC / "comp_index.csv")
    tr = ci[ci.source == "comp_train"].copy()
    tr["group"] = "comp:" + tr.sample_id
    tr["source"] = "comp"
    for c in COLS:
        tr[c] = tr.sample_id.map(lab[c])
        tr[f"m_{c}"] = True
    te = ci[ci.source == "comp_test"].copy()
    te["group"] = "test:" + te.sample_id
    parts = [tr] if "comp" in args.sources.split(",") else []
    for s in args.sources.split(","):
        if s != "comp":  # external sources: data/proc/g{gsd}/<source>_index.csv (prep_dg.py, prep_pg.py)
            parts.append(pd.read_csv(PROC / f"{s}_index.csv"))
    items = pd.concat(parts, ignore_index=True)
    return items, te


CACHE = PROC / "npy"


def cache_image(rel):
    """uint8 .npy copy of each processed image (memory-mapped at use) + colour stats."""
    f = CACHE / (rel.replace("/", "__").replace("\\", "__").rsplit(".", 1)[0] + ".npy")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.asarray(Image.open(DATA / rel).convert("RGB")))
    a = np.load(f, mmap_mode="r")
    sub = np.asarray(a[::4, ::4], dtype=np.float32).reshape(-1, 3)
    ch = sub.mean(0)
    gw = ch.mean() / (ch + 1e-6)  # grey-world gains
    if args.color == "grayworld":
        v = sub * gw
    elif args.color == "gray":
        v = np.repeat(sub.mean(1, keepdims=True), 3, 1)
    else:
        v = sub
    return a, dict(gw=gw.astype(np.float32), mu=float(v.mean()), sd=float(v.std() + 1e-6))


def normalise(cr, st):
    """Per-image colour handling + brightness/contrast standardisation of a crop."""
    cr = cr.astype(np.float32)
    if args.color == "grayworld":
        cr = cr * st["gw"]
    elif args.color == "gray":
        cr = np.repeat(cr.mean(2, keepdims=True), 3, 2)
    return (cr - st["mu"]) / st["sd"]


items, test_items = load_items()
t0 = time.time()
IM, ST = {}, {}
for r in pd.concat([items.file, test_items.file]).unique():
    IM[r], ST[r] = cache_image(r)
print(f"indexed {len(IM)} images in {time.time()-t0:.0f}s", flush=True)
Y = items[COLS].to_numpy(np.float32)
M = items[[f"m_{c}" for c in COLS]].to_numpy(bool)
src_w = dict(kv.split(":") for kv in args.src_weight.split(","))
src_w = {k: float(v) for k, v in src_w.items()}


def rand_crop(f, rng, c):
    a, st = IM[f], ST[f]
    s = math.exp(rng.uniform(math.log(0.87), math.log(1.06)))  # scale jitter (fits 186px fine-set images)
    cs = max(8, int(round(c * s)))
    h, w = a.shape[:2]
    if h < cs or w < cs:  # reflect-pad small images
        a = np.pad(np.asarray(a), ((0, max(0, cs - h)), (0, max(0, cs - w)), (0, 0)), mode="reflect")
        h, w = a.shape[:2]
    y, x = rng.integers(0, h - cs + 1), rng.integers(0, w - cs + 1)
    cr = normalise(np.asarray(a[y:y + cs, x:x + cs]), st)
    if cs != c:
        cr = cv2.resize(cr, (c, c), interpolation=cv2.INTER_AREA if cs > c else cv2.INTER_LINEAR)
    k = rng.integers(4)
    cr = np.rot90(cr, k)
    if rng.random() < 0.5:
        cr = cr[:, ::-1]
    return np.ascontiguousarray(cr)


def batch_iter(idx, rng):
    """Sample source by weight, then group uniformly, then image, then crop."""
    sub = items.iloc[idx]
    by_src = {s: {g: gi.index.to_numpy() for g, gi in d.groupby("group")} for s, d in sub.groupby("source")}
    srcs = [s for s in by_src if src_w.get(s, 0) > 0]
    pw = np.array([src_w[s] for s in srcs]); pw /= pw.sum()
    while True:
        xs, ys, ms, sw = [], [], [], []
        for _ in range(args.bs):
            s = srcs[rng.choice(len(srcs), p=pw)]
            groups = list(by_src[s])
            g = groups[rng.integers(len(groups))]
            i = by_src[s][g][rng.integers(len(by_src[s][g]))]
            xs.append(rand_crop(items.file[i], rng, args.crop))
            ys.append(Y[i]); ms.append(M[i])
        x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2)
        yield x, torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))


def gpu_aug(x):
    """Photometric jitter on GPU (x already per-image standardised)."""
    b = x.shape[0]
    x = x * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.75, 1.3) + torch.empty(b, 1, 1, 1, device=dev).uniform_(-0.3, 0.3)
    x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.92, 1.08)  # residual white-balance
    if torch.rand(1).item() < 0.3:  # mild blur (camera/resampling differences)
        k = torch.tensor([1., 2., 1.], device=dev); k = (k[:, None] * k[None]) / 16
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k.expand(3, 1, 3, 3).contiguous(), groups=3)
    return x + 0.03 * torch.randn_like(x)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = timm.create_model(args.arch, pretrained=True, num_classes=0)
        self.h = nn.Linear(self.b.num_features, 11)

    def forward(self, x):
        p = torch.softmax(self.h(self.b(x)).float(), 1)
        return 100 * torch.cumsum(p, 1)  # cumulative %, last point == 100


def emd_loss(pred, y, m):
    d = (pred[:, :10] - y[:, :10]).abs() * W_T * m[:, :10]
    return d.sum(1).mean()


def train(idx, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{"params": net.b.parameters(), "lr": args.lr},
                             {"params": net.h.parameters(), "lr": args.lr * 10}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], total_steps=args.steps, pct_start=0.06)
    it = batch_iter(idx, rng)
    net.train()
    run = 0.0
    t_start = time.time()
    for step in range(args.steps):
        x, y, m = next(it)
        x = gpu_aug(x.to(dev, non_blocking=True).float()).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x)
        loss = emd_loss(pred, y.to(dev), m.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if step % 250 == 0 or step == args.steps - 1:
            print(f"  step {step:5d} loss {run:7.2f}  {time.time()-t_start:5.0f}s", flush=True)
    return net


@torch.no_grad()
def predict_image(net, f, c=None, tta=True, overlap=True):
    """Average the cumulative curve over a grid of crops (+ flips)."""
    c = c or args.crop
    a = normalise(np.asarray(IM[f]), ST[f])
    h, w = a.shape[:2]
    stride = c / 2 if overlap else c
    if h < c or w < c:
        a = np.pad(a, ((0, max(0, c - h)), (0, max(0, c - w)), (0, 0)), mode="reflect"); h, w = a.shape[:2]
    ys = np.unique(np.linspace(0, h - c, max(1, math.ceil((h - c) / stride) + 1)).round().astype(int))
    xs = np.unique(np.linspace(0, w - c, max(1, math.ceil((w - c) / stride) + 1)).round().astype(int))
    crops = np.stack([a[y:y + c, x:x + c] for y in ys for x in xs]).astype(np.float32)
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).to(dev).contiguous(memory_format=torch.channels_last)
    outs = []
    views = [lambda t: t, lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.transpose(2, 3)] if tta else [lambda t: t]
    for v in views:
        for i in range(0, len(x), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(net(v(x[i:i + 64])).float().cpu())
    n = len(x)
    return torch.cat(outs).reshape(len(views), n, 11).mean((0, 1)).numpy()


def predict_groups(net, df):
    """Competition photos: overlapping tiles + flip TTA. Aggregate photos
    (validation only): first 8 photos per curve, non-overlapping tiles."""
    net.eval()
    df = df[~df.source.str.startswith("dg") | (df.groupby("group").cumcount() < 8)]
    per_img = np.stack([predict_image(net, f, tta=not s.startswith("dg"), overlap=not s.startswith("dg"))
                        for f, s in zip(df.file, df.source)])
    out = pd.DataFrame(per_img, columns=COLS)
    out["group"] = df.group.to_numpy()
    return out.groupby("group")[COLS].mean()  # average images of a sample


def group_emd(pred, df):
    g = df.groupby("group")
    y = g[COLS].first().loc[pred.index].to_numpy()
    m = g[[f"m_{c}" for c in COLS]].first().loc[pred.index].to_numpy().astype(float)
    e = (np.abs(pred.to_numpy() - y)[:, :10] * W * m[:, :10]).sum(1)
    return pd.Series(e, index=pred.index)


# ---------------------------------------------------------------- CV
groups = items.group.to_numpy()
gkf = GroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
oof, test_preds = [], []
for f, (tr_idx, va_idx) in enumerate(gkf.split(items, groups=groups)):
    if args.full_only or (args.only_fold >= 0 and f != args.only_fold):
        continue
    t0 = time.time()
    print(f"fold {f}: train {len(tr_idx)} imgs / {items.group.iloc[tr_idx].nunique()} groups", flush=True)
    net = train(tr_idx, args.seed * 100 + f)
    va = items.iloc[va_idx]
    pr = predict_groups(net, va)
    e = group_emd(pr, va)
    pr["emd"] = e; pr["source"] = va.groupby("group").source.first().loc[pr.index]; pr["fold"] = f
    oof.append(pr)
    print(f"fold {f} done {time.time()-t0:.0f}s  " +
          "  ".join(f"{s}: {d.emd.mean():.2f} (n={len(d)})" for s, d in pr.groupby("source")), flush=True)
    test_preds.append(predict_groups(net, test_items))
    del net; torch.cuda.empty_cache()

if oof:
    oof = pd.concat(oof)
    oof.to_csv(out_dir / "oof.csv")
    summary = oof.groupby("source").emd.agg(["mean", "median", "count"]).round(2)
    print("\nOOF EMD by source:\n", summary)
    tp = sum(test_preds) / len(test_preds)
    tp.to_csv(out_dir / "test_cv_mean.csv")
if args.full or args.full_only:
    print("full fit", flush=True)
    net = train(np.arange(len(items)), args.seed * 100 + 99)
    predict_groups(net, test_items).to_csv(out_dir / "test_full.csv")
    torch.save(net.state_dict(), out_dir / "full.pt")
if test_preds:
    print("test predictions (CV mean):\n", tp.round(1).to_string())
