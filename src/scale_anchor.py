"""Scale-equivariant curve model for coarse soils (extrapolates to cobbles).

Texture energy per physical band (difference of Gaussians, mm) on 4.5 px/mm
images; its log2-mm centroid tracks grain size. Quantiles of the curve in
log10(d) are regressed on the centroid (free slope, or slope fixed to the
scale-equivariant value log10(2) per unit of log2 mm). Fitted on gravelly
competition soils + Deep Granulometry coarse curves; LOSO on the gravelly soils.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, SIZES, emd, load_labels, repair  # noqa: E402

PPM = 4.5
PROC = DATA / "proc" / "g4.5"
BANDS = np.array([0.5, 1, 2, 4, 8, 16, 32])          # mm
LEVELS = np.array([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95])
LOGD = np.log10(SIZES)
LO, HI = np.log10(0.0005), np.log10(300)


def band_energy(path):
    g = np.asarray(Image.open(DATA / path).convert("L"), np.float32)
    g = g / (cv2.GaussianBlur(g, (0, 0), 60 * PPM / 4) + 1e-3)      # illumination
    prev = cv2.GaussianBlur(g, (0, 0), 0.25 * PPM)
    e = []
    for s in BANDS:
        cur = cv2.GaussianBlur(g, (0, 0), s * PPM)
        e.append(np.sqrt(np.mean((prev - cur) ** 2)))
        prev = cur
    e = np.array(e)
    return e / e.sum()


def centroid(e):
    return float((e * np.log2(BANDS)).sum())


def curve_to_q(y):
    yy = np.maximum.accumulate(np.concatenate([[0], y]) + np.arange(12) * 1e-6)
    return np.interp(LEVELS, yy, np.concatenate([[LO], LOGD]))


def q_to_curve(q):
    xx = np.maximum.accumulate(np.concatenate([[LO], np.sort(q), [HI]]) + np.arange(len(q) + 2) * 1e-6)
    return np.interp(LOGD, xx, np.concatenate([[0], LEVELS, [100]]))


def build_table():
    f = PROC / "scale_feats.pkl"
    if f.exists():
        return pd.read_pickle(f)
    lab = load_labels()
    ci = pd.read_csv(PROC / "comp_index.csv")
    rows = []
    for r in ci.itertuples():
        grp = ("comp:" if r.source == "comp_train" else "test:") + r.sample_id
        rows.append(dict(group=grp, source="comp" if r.source == "comp_train" else "test", file=r.file))
    dc = pd.read_csv(PROC / "dg_coarse_index.csv")
    dc = dc[dc.groupby("group").cumcount() < 6]
    rows += [dict(group=r.group, source="dg_coarse", file=r.file) for r in dc.itertuples()]
    df = pd.DataFrame(rows)
    E = np.stack([band_energy(p) for p in df.file])
    for i, b in enumerate(BANDS):
        df[f"e{b:g}"] = E[:, i]
    df["cent"] = [centroid(e) for e in E]
    # targets
    for c in COLS:
        df[c] = np.nan
    m = df.source == "comp"
    for c in COLS:
        df.loc[m, c] = df.loc[m, "group"].str.removeprefix("comp:").map(lab[c]).to_numpy()
    dcy = dc.groupby("group")[COLS].first()
    m = df.source == "dg_coarse"
    for c in COLS:
        df.loc[m, c] = df.loc[m, "group"].map(dcy[c]).to_numpy()
    df.to_pickle(f)
    return df


df = build_table()
S = df.groupby("group").agg(source=("source", "first"), cent=("cent", "mean"), **{c: (c, "first") for c in COLS})
Q = np.stack([curve_to_q(y) if not np.isnan(y).any() else np.full(len(LEVELS), np.nan) for y in S[COLS].to_numpy()])
gravel = (S.source == "comp") & (S["2"] < 60)
train_pool = gravel | (S.source == "dg_coarse")
print("centroid (log2 mm) ranges:")
print(S.groupby(np.where(gravel, "comp gravel", S.source)).cent.describe()[["count", "min", "mean", "max"]].round(2))
print("test:\n", S[S.source == "test"].cent.round(2).to_string())


def fit(idx, slope=None):
    x = S.cent.to_numpy()[idx]
    out = []
    for j in range(len(LEVELS)):
        y = Q[idx, j]
        if slope is None:
            b, a = np.polyfit(x, y, 1)
        else:
            b, a = slope, float(np.mean(y - slope * x))
        out.append((a, b))
    return np.array(out)


def predict(coef, cent):
    return q_to_curve(coef[:, 0] + coef[:, 1] * cent)


for name, slope in [("free slope", None), ("scale-equivariant slope", np.log10(2))]:
    for pool_name, pool in [("comp gravel only", gravel), ("comp gravel + DG coarse", train_pool)]:
        errs = []
        for g in S.index[gravel]:
            idx = np.where(pool & (S.index != g))[0]
            p = repair(predict(fit(idx, slope), S.loc[g, "cent"]))[0]
            errs.append(emd(S.loc[g, COLS].to_numpy(float), p)[0])
        coef = fit(np.where(pool)[0], slope)
        print(f"{name:24s} {pool_name:24s} LOSO on {gravel.sum()} gravelly soils: {np.mean(errs):5.1f}"
              f"   median slope {np.median(coef[:, 1]):.3f}")

coef = fit(np.where(train_pool)[0], np.log10(2))
test = S[S.source == "test"]
P = pd.DataFrame(repair(np.stack([predict(coef, c) for c in test.cent])), index=test.index, columns=COLS)
P.to_csv(ROOT / "runs" / "scale_anchor_test.csv")
print(P.round(1).to_string())
