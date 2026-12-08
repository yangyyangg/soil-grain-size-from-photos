"""v11_own = v11 rebuilt from this repo's own models only (no public-notebook output or log values).

Inputs (all produced by code in src/):
  runs/combo_v1_test.csv           CNN (src/train.py, src/predict_hires.py, src/combine.py)
  runs/sam_coarse_raw_test.csv     SAM stone areas (src/sam_stones.py, src/sam_calib.py 1.0)
  runs/texture/test.csv            texture ridge (src/texture.py)
  runs/blend_v5_g064_test.csv      `GAMMA=0.64 SUF=_g064 python src/blend_v5.py` (CNN + own stereology
                                   src/stereo.py, k=0.9, DG-validated resolution correction gamma=0.64)
Sands (7 x iPhone 16): v5_g064 sand curve; F(0.063) = 3 % (training clean sand H616: 2.8 %), finer
  points keep the CNN shape scaled to it, 0.2 mm interpolated in logit space (see src/blend_v7.py).
Gravels (Audorfring, Lidl): (CNN + texture ridge) / 2, then 6.3 / 20 / 63 = 2/3 of that + 1/3 SAM raw
  (src/blend_v6.py; train gravel OOF 11.2 vs CNN 14.3).
Muenster: v5 (SAM raw >= 2 mm, CNN shape scaled below).
Env W_CNN (default 0.5 = v11_own, public 16.92): CNN weight at sand 0.63 / 2 mm, rest = own stereology
  (k=0.9, gamma=0.64). The CNN reads these field sands too fine (dropping it from the fines gained 4 public
  points); stereology misses grains < ~0.25 mm so it is biased coarse. W_CNN=0.25 -> v12_own (19.03, worse).
Env CLEAN_ZERO=1 -> v13_own: sand points below 0.063 mm = 0. Of the 6 training soils with F(0.063) <= 5 %,
  4 report 0 at 0.002/0.0063/0.02 (sieve-only analysis, no sedimentation); on those 6 the zero rule scores
  0.68 vs 1.00 for the scaled CNN shape (EMD contribution of the three points).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

FINES = 3.0
W_CNN = float(os.environ.get("W_CNN", 0.5))
OUT = os.environ.get("OUT", "blend_v11own")
CLEAN_ZERO = os.environ.get("CLEAN_ZERO") == "1"
CLEAN_ALL = os.environ.get("CLEAN_ALL") == "1"
# v15_own: coarse-end label convention. 22/24 training soils report F(63) = 100 and 7/11 training sands
# (F(2) > 85) F(20) = 100. Applied where we already predict >= 99 (not Muenster: SAM sees cobbles > 63 mm).
COARSE100 = os.environ.get("COARSE100") == "1"   # v14_own: same rule for every soil with F(0.063) <= 5 % (Muenster)
K, GAMMA = 0.9, 0.64
RUNS = ROOT / "runs"


def stereology():
    """Own stereology F(0.63), F(2) per iPhone 16 sand, resolution-corrected (as src/blend_v5.py)."""
    df = pd.read_csv(RUNS / "stereo_all.csv")
    te = df[(df.src == "test") & (df.camera == "iPhone 16")]
    cc = [c for c in df.columns if c.startswith("c") and c[1:].replace(".", "").isdigit()]
    grid = np.log10([float(c[1:]) for c in cc])
    out = {}
    for s in ["0.63", "2"]:
        v = [np.interp(np.log10(float(s) / K), grid, np.maximum.accumulate(np.nan_to_num(x))) for x in te[cc].to_numpy(float)]
        t = te[["group", "ppm"]].assign(v=v).groupby(["group", "ppm"]).v.mean().unstack()
        p1, p2 = t.columns
        out[s] = (t[p2] + GAMMA * (t[p2] - t[p1])).clip(0, 100)
    return pd.DataFrame(out)


def by_group(f):
    d = pd.read_csv(f)
    d["group"] = d.group.str.removeprefix("test:")
    return d.set_index("group")


P = pd.read_csv(RUNS / "blend_v5_g064_test.csv").set_index("sample_id")[COLS]
cnn, sam = by_group(RUNS / "combo_v1_test.csv")[COLS], by_group(RUNS / "sam_coarse_raw_test.csv")
ridge = pd.read_csv(RUNS / "texture" / "test.csv", index_col=[0, 1]).loc["ridge"][COLS]

for s in ["HPC_Audorfring", "HPC_Testfeld Lidl WHV"]:
    m = (cnn.loc[s] + ridge.loc[s]) / 2
    for k in ["6.3", "20", "63"]:
        m[k] = 2 / 3 * m[k] + 1 / 3 * sam.loc[s, k]
    P.loc[s] = m

sands = [s for s in P.index if s.startswith(("HPC_Airbus", "HPC_Kleinkummerfeld"))]
t = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
logit = lambda v: np.log(v / (1 - v))  # noqa: E731
st = stereology()
for s in sands:
    for k in ["0.63", "2"]:
        P.loc[s, k] = W_CNN * cnn.loc[s, k] + (1 - W_CNN) * st.loc[s, k]
    for k in ["0.002", "0.0063", "0.02"]:
        P.loc[s, k] *= FINES / P.loc[s, "0.063"]
    P.loc[s, "0.063"] = FINES
    if CLEAN_ZERO:
        P.loc[s, ["0.002", "0.0063", "0.02"]] = 0.0
    a, b = logit(np.clip(P.loc[s, ["0.063", "0.63"]].to_numpy(float) / 100, 2e-3, 1 - 2e-3))
    P.loc[s, "0.2"] = 100 / (1 + np.exp(-(a + (b - a) * t)))

if CLEAN_ALL:
    P.loc[P["0.063"] <= 5.0, ["0.002", "0.0063", "0.02"]] = 0.0
if COARSE100:
    P.loc[P["63"] >= 99, "63"] = 100.0
    P.loc[sands, "20"] = P.loc[sands, "20"].where(P.loc[sands, "20"] < 99, 100.0)
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.index.name = "sample_id"
P.to_csv(RUNS / f"{OUT}_test.csv")
print(P.round(1).to_string())
