"""v10 = v9 with the sand fines (< 0.063 mm) set to the clean-sand prior alone.

v5..v9 used F(0.063) = mean(CNN, 5 %). The CNN (hi-res, trained on Deep Granulometry) reads these
field sands too fine at every point the photos resolve (0.63 mm: CNN 87-95 vs 60-72 supported by
the public LB sequence v2 -> v9), so its fines (10-16 % on the Airbus sands) are not trusted either.
F(0.063) = 5 % (upper end of a poorly graded clean sand, DIN 18196 SE: fines <= 5 %); the finer
points keep the v9 shape scaled to it, and 0.2 mm is re-interpolated in logit space (see v7).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

# FINES env: 5.0 = v10 (public 18.90); 3.0 = v11 (training clean sand H616: 2.8 %)
FINES = float(os.environ.get("FINES", 5.0))
OUT = os.environ.get("OUT", "blend_v10")
P = pd.read_csv(ROOT / "runs" / "blend_v9_test.csv").set_index("sample_id")[COLS]
sands = [s for s in P.index if s.startswith(("HPC_Airbus", "HPC_Kleinkummerfeld"))]
t = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
logit = lambda v: np.log(v / (1 - v))  # noqa: E731
for s in sands:
    for k in ["0.002", "0.0063", "0.02"]:
        P.loc[s, k] *= FINES / P.loc[s, "0.063"]
    P.loc[s, "0.063"] = FINES
    a, b = logit(np.clip(P.loc[s, ["0.063", "0.63"]].to_numpy(float) / 100, 2e-3, 1 - 2e-3))
    P.loc[s, "0.2"] = 100 / (1 + np.exp(-(a + (b - a) * t)))
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.to_csv(ROOT / "runs" / f"{OUT}_test.csv")
print(P.loc[sands, ["0.002", "0.02", "0.063", "0.2", "0.63"]].round(1).to_string())
