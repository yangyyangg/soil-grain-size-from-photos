"""v7 = v6 with the sand 0.2 mm point interpolated in logit space instead of linearly.

The sand curves have no direct 0.2 mm measurement (grains of 0.2 mm are ~4 px at
19.5 px/mm); it is interpolated between 0.063 and 0.63 mm on the log-size axis.
Label-only check of the interpolation shape, using the true values at the end points:
  training soils (24):     linear MAE 4.6, logit 2.2   (F(2) > 85 subset: 8.2 vs 3.7)
  Deep Granulometry (34):  linear 8.6 / 12.6 / 10.8, logit 7.9 / 9.4 / 5.3 at the bin edges
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

SUF = os.environ.get('SUF', '')

P = pd.read_csv(ROOT / "runs" / f"blend_v6{SUF}_test.csv").set_index("sample_id")[COLS]
sands = [s for s in P.index if s.startswith(("HPC_Airbus", "HPC_Kleinkummerfeld"))]
t = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
logit = lambda v: np.log(v / (1 - v))  # noqa: E731
for s in sands:
    a, b = logit(np.clip(P.loc[s, ["0.063", "0.63"]].to_numpy(float) / 100, 2e-3, 1 - 2e-3))
    P.loc[s, "0.2"] = 100 / (1 + np.exp(-(a + (b - a) * t)))
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.to_csv(ROOT / "runs" / f"blend_v7{SUF}_test.csv")
print(P.loc[sands, ["0.063", "0.2", "0.63", "2"]].round(1).to_string())
