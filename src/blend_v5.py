"""v5: test predictions built only from this repo's own models (no external notebook output).

Sands (iPhone 16, F(2) > 85):
  0.063 = mean(CNN, 5 %)  [clean, non-cohesive sand rule; train analogue H616 2.8 %]
  0.63, 2 = mean(CNN, stereology k=0.9 extrapolated to h=0)   (src/stereo.py)
  0.2 = log-linear between 0.063 and 0.63; finer points = CNN shape scaled to the new 0.063.
Gravelly soils (iPhone 14):
  2 / 6.3 / 20 / 63 = mean(CNN, SAM raw stone areas)   (src/sam_stones.py, src/sam_curve.py)
  Muenster (cobbles beyond the CNN's 39 mm view): SAM raw only, and the < 2 mm part is the
  CNN shape scaled to SAM's F(2).
CNN = runs/combo_v1_test.csv (src/combine.py: low-res + high-res ConvNeXt).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

K = 0.9
# resolution correction: F(h->fine) = F(hi) + GAMMA * (F(hi) - F(lo)); default = linear extrapolation in h to 0.
# DG check (k=0.9, LOCO): gamma 0.64 predicts the 35 px/mm measurement with MAE 0.97 vs 4.21 for linear.
GAMMA = float(os.environ['GAMMA']) if os.environ.get('GAMMA') else None
SUF = os.environ.get('SUF', '')
CLEAN_SAND_FINES = 5.0
FINE = ["0.002", "0.0063", "0.02"]

cnn = pd.read_csv(ROOT / "runs" / "combo_v1_test.csv")
cnn["group"] = cnn.group.str.removeprefix("test:")
cnn = cnn.set_index("group")[COLS]
sam = pd.read_csv(ROOT / "runs" / "sam_coarse_raw_test.csv")
sam["group"] = sam.group.str.removeprefix("test:")
sam = sam.set_index("group")

df = pd.read_csv(ROOT / "runs" / "stereo_all.csv")
te = df[(df.src == "test") & (df.camera == "iPhone 16")]
cc = [c for c in df.columns if c.startswith("c") and c[1:].replace(".", "").isdigit()]
grid = np.log10([float(c[1:]) for c in cc])
stereo = {}
for s in [0.63, 2.0]:
    v = [np.interp(np.log10(s / K), grid, np.maximum.accumulate(np.nan_to_num(x))) for x in te[cc].to_numpy(float)]
    t = te[["group", "ppm"]].assign(v=v).groupby(["group", "ppm"]).v.mean().unstack()
    p1, p2 = t.columns
    g = GAMMA if GAMMA is not None else 1 / (1 / p1 - 1 / p2) / p2
    stereo[s] = (t[p2] + g * (t[p2] - t[p1])).clip(0, 100)

P = cnn.copy()
for s in stereo[0.63].index:                       # sands
    c = cnn.loc[s]
    f063 = 0.5 * c["0.063"] + 0.5 * CLEAN_SAND_FINES
    P.loc[s, "0.63"] = 0.5 * c["0.63"] + 0.5 * stereo[0.63][s]
    P.loc[s, "2"] = 0.5 * c["2"] + 0.5 * stereo[2.0][s]
    for k in FINE:
        P.loc[s, k] = c[k] * f063 / c["0.063"]
    P.loc[s, "0.063"] = f063
    P.loc[s, "0.2"] = f063 + (P.loc[s, "0.63"] - f063) * np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
for s in ["HPC_Audorfring", "HPC_Testfeld Lidl WHV"]:
    for k in ["2", "6.3", "20", "63"]:
        P.loc[s, k] = 0.5 * cnn.loc[s, k] + 0.5 * sam.loc[s, k]
m = "HPC_Muenster_BS6_9_0-10m"
for k in ["2", "6.3", "20", "63"]:
    P.loc[m, k] = sam.loc[m, k]
for k in COLS[:6]:
    P.loc[m, k] = cnn.loc[m, k] * sam.loc[m, "2"] / cnn.loc[m, "2"]

P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.index.name = "sample_id"
P.to_csv(ROOT / "runs" / f"blend_v5{SUF}_test.csv")
print(P.round(1).to_string())
