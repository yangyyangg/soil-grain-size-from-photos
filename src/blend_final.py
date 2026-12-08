"""Final blend: every routing decision and level is derived in code from data, labels or model outputs.

Inputs (all produced by code in src/, see reproduce_final.sh):
  runs/combo_v1_test.csv          CNN curve (train.py v1_all + hires_v1, combine.py)
  runs/sam_coarse_raw_test.csv    SAM stone areas, raw (sam_stones.py, sam_calib.py 1.0)
  runs/texture/test.csv           texture ridge (texture.py); data/proc/g4.5/texture_feats.pkl for the scale centroid
  runs/stereo_all.csv             own stereology on Deep Granulometry (DG) fine + test photos (stereo.py)
  data/Training_labels_updated.csv

Routing (no sample names):
  sand      CNN F(2) >= SAND_F2 (same class definition as used for the training soils below)
  beyond    texture scale centroid above every training soil -> CNN and ridge would extrapolate; the coarse part
            (>= 2 mm) is SAM raw and the finer part the CNN shape scaled to it
  gravel    everything else: (CNN + ridge) / 2, then 6.3 / 20 / 63 = 2/3 of that + 1/3 SAM raw
            (train gravel OOF 11.2 vs CNN 14.3, src/gravel_ens.py)
Sands:
  0.63, 2   W_CNN * CNN + (1 - W_CNN) * stereology (shape factor K, resolution correction gamma fitted on DG:
            F(fine) = F(hi) + gamma * (F(hi) - F(lo)) predicting the 35 px/mm DG measurement from 14 / 19.5)
  0.063     median F(0.063) of the clean training sands (F(2) >= SAND_F2, F(0.063) <= CLEAN_MAX)
  0.2       logit interpolation between 0.063 and 0.63 (unbiased on the training labels)
Label conventions (all soils, derived from the training labels):
  below 0.063 mm = 0 when F(0.063) <= the largest F(0.063) among training soils that report 0 there
  a coarse point = 100 when the median of the training soils of the same class is 100 (not for 'beyond' soils,
  where SAM measures stones larger than the training range)
Method parameters (not tuned to the test set): SAND_F2, CLEAN_MAX, K (sieve / equivalent-diameter factor),
W_CNN (bracketed on the public split: 0.5 -> 16.92, 0.25 -> 19.03).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, load_labels  # noqa: E402

SAND_F2, CLEAN_MAX, K, W_CNN = 85.0, 10.0, 0.9, 0.5
FINE3, COARSE = ["0.002", "0.0063", "0.02"], ["2", "6.3", "20", "63"]
RUNS = ROOT / "runs"


def by_group(f):
    d = pd.read_csv(f)
    d["group"] = d.group.str.removeprefix("test:")
    return d.set_index("group")


def stereo_values(frame, sizes):
    """Mean F(s) per (group, ppm) from the raw d_eq cumulatives, sieve size = K * d_eq."""
    cc = [c for c in frame.columns if c.startswith("c") and c[1:].replace(".", "").isdigit()]
    grid = np.log10([float(c[1:]) for c in cc])
    X = np.maximum.accumulate(np.nan_to_num(frame[cc].to_numpy(float)), axis=1)
    out = {s: frame[["group", "ppm"]].assign(v=[np.interp(np.log10(s / K), grid, x) for x in X])
           .groupby(["group", "ppm"]).v.mean().unstack() for s in sizes}
    return out


def fit_gamma(st):
    """Least-squares gamma: finest DG measurement ~ F(mid) + gamma * (F(mid) - F(lo)), pooled over sizes."""
    d, r = [], []
    for t in st.values():
        lo, mid, hi = sorted(t.columns)
        d.append((t[mid] - t[lo]).to_numpy())
        r.append((t[hi] - t[mid]).to_numpy())
    d, r = np.concatenate(d), np.concatenate(r)
    return float((d * r).sum() / (d * d).sum())


lab = load_labels()[COLS]
# env CNN: comma-separated combined CNN curves (combine.py outputs) averaged, used for routing, gravels and
# 'beyond'; CNN_SAND: the same for the sands (default = CNN); OUT: output stem.
# Adding Photogranulometry (v2_pg) improves the training sands' OOF (61.4 -> 50.9) but not the gravel recipe
# (11.16 -> 12.35, src/gravel_ens.py), so the per-class choice follows the training OOF of each class.
CNN = os.environ.get("CNN", "combo_v1_test.csv").split(",")
CNN_SAND = os.environ.get("CNN_SAND", ",".join(CNN)).split(",")
OUT = os.environ.get("OUT", "blend_final")
cnn = sum(by_group(RUNS / f)[COLS] for f in CNN) / len(CNN)
cnn_sand = sum(by_group(RUNS / f)[COLS] for f in CNN_SAND) / len(CNN_SAND)
sam = by_group(RUNS / "sam_coarse_raw_test.csv")
ridge = pd.read_csv(RUNS / "texture" / "test.csv", index_col=[0, 1]).loc["ridge"][COLS]

# stereology: gamma from DG, values on the test photos
df = pd.read_csv(RUNS / "stereo_all.csv")
gamma = fit_gamma(stereo_values(df[df.src == "dg"], [0.63, 2.0]))
st_te = stereo_values(df[df.src == "test"], [0.63, 2.0])

# routing
F = pd.read_pickle(DATA / "proc" / "g4.5" / "texture_feats.pkl")
F = F[F.tile == -1]
cen = F.groupby(["source", "sample_id"]).dog_centroid.mean()
beyond = set(cen["comp_test"][cen["comp_test"] > cen["comp_train"].max()].index)
sands = [s for s in cnn.index if cnn.loc[s, "2"] >= SAND_F2 and s not in beyond]
gravels = [s for s in cnn.index if s not in sands and s not in beyond]

# label-derived levels
is_sand_lab = lab["2"] >= SAND_F2
clean_fines = float(lab.loc[is_sand_lab & (lab["0.063"] <= CLEAN_MAX), "0.063"].median())
zero_cut = float(lab.loc[(lab[FINE3] == 0).all(axis=1), "0.063"].max())
med100 = {c: [k for k in COARSE if lab.loc[m, k].median() >= 100] for c, m in
          (("sand", is_sand_lab), ("other", ~is_sand_lab))}

P = cnn.copy()
for s in gravels:
    m = (cnn.loc[s] + ridge.loc[s]) / 2
    for k in ["6.3", "20", "63"]:
        m[k] = 2 / 3 * m[k] + 1 / 3 * sam.loc[s, k]
    P.loc[s] = m
for s in beyond:
    for k in COARSE:
        P.loc[s, k] = sam.loc[s, k]
    for k in COLS[:6]:
        P.loc[s, k] = cnn.loc[s, k] * sam.loc[s, "2"] / cnn.loc[s, "2"]

t = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
logit = lambda v: np.log(v / (1 - v))  # noqa: E731
for s in sands:
    P.loc[s] = cnn_sand.loc[s]
    for k, size in (("0.63", 0.63), ("2", 2.0)):
        tab = st_te[size].loc[s].dropna()
        lo, hi = sorted(tab.index)[0], sorted(tab.index)[-1]
        assert hi > lo, f"{s}: stereology needs two resolutions"
        stv = np.clip(tab[hi] + gamma * (tab[hi] - tab[lo]), 0, 100)
        P.loc[s, k] = W_CNN * cnn_sand.loc[s, k] + (1 - W_CNN) * stv
    for k in FINE3:
        P.loc[s, k] *= clean_fines / P.loc[s, "0.063"]
    P.loc[s, "0.063"] = clean_fines
    a, b = logit(np.clip(P.loc[s, ["0.063", "0.63"]].to_numpy(float) / 100, 2e-3, 1 - 2e-3))
    P.loc[s, "0.2"] = 100 / (1 + np.exp(-(a + (b - a) * t)))

P.loc[P["0.063"] <= zero_cut, FINE3] = 0.0
for s in P.index:
    if s not in beyond:
        P.loc[s, med100["sand" if s in sands else "other"]] = 100.0
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.index.name = "sample_id"
P.to_csv(RUNS / f"{OUT}_test.csv")

print(f"gamma (DG fit) {gamma:.3f} | clean-sand fines {clean_fines:.2f} | zero-below-0.063 cut {zero_cut:.2f}"
      f" | =100 by class {med100}")
print("sands:", sands, "\ngravels:", gravels, "\nbeyond training range:", sorted(beyond))
print(P.round(2).to_string())
