"""v6 = v4 refined with this repo's own validated members.

Gravelly soils (Audorfring, Lidl; F(2) < 40):
  P = (CNN + texture ridge) / 2 at every point, then 6.3 / 20 / 63 = 2/3 P + 1/3 SAM raw.
  Validated on the 9 gravelly training soils (out-of-fold): CNN 14.3, ridge 21.2,
  mix 12.2, mix + 1/3 SAM at 6.3+ 11.2.
Sands (7 x iPhone 16): mean of the v4 sand curve and the own-code stereology curve
  (src/blend_v5.py: mean(CNN, stereology k=0.9 h->0), 5 % clean-sand fines rule).
Muenster: v4 (public-only soil; no training analogue with cobbles to validate on).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

SUF = os.environ.get('SUF', '')

v4 = pd.read_csv(ROOT / "runs" / "blend_v4_test.csv").set_index("sample_id")[COLS]
v5 = pd.read_csv(ROOT / "runs" / f"blend_v5{SUF}_test.csv").set_index("sample_id")[COLS]
cnn = pd.read_csv(ROOT / "runs" / "combo_v1_test.csv")
cnn["group"] = cnn.group.str.removeprefix("test:")
cnn = cnn.set_index("group")[COLS]
ridge = pd.read_csv(ROOT / "runs" / "texture" / "test.csv", index_col=[0, 1]).loc["ridge"][COLS]
sam = pd.read_csv(ROOT / "runs" / "sam_coarse_raw_test.csv")
sam["group"] = sam.group.str.removeprefix("test:")
sam = sam.set_index("group")

P = v4.copy()
for s in ["HPC_Audorfring", "HPC_Testfeld Lidl WHV"]:
    m = (cnn.loc[s] + ridge.loc[s]) / 2
    for k in ["6.3", "20", "63"]:
        m[k] = 2 / 3 * m[k] + 1 / 3 * sam.loc[s, k]
    P.loc[s] = m
sands = [s for s in P.index if s.startswith(("HPC_Airbus", "HPC_Kleinkummerfeld"))]
P.loc[sands] = (v4.loc[sands] + v5.loc[sands]) / 2
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.index.name = "sample_id"
P.to_csv(ROOT / "runs" / f"blend_v6{SUF}_test.csv")
print(P.round(1).to_string())
