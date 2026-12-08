"""v9 = v8 with the same resolution correction applied to the notebook half of the sand blend.

The public notebook's sand 0.63 mm value is 0.5 * texture ridge + 0.5 * E, where E is
its stereology linearly extrapolated to zero pixel size from 14 px/mm and native
(19.5 px/mm). On Deep Granulometry that linear extrapolation overshoots the 35 px/mm
measurement (MAE 4.2 vs 0.97 for gamma = 0.64, see src/blend_v5.py). With
native = (E + 2.536 * F14) / 3.536, the corrected value is native + 0.64 * (native - F14), so
E_lin - E_gamma = (2.536 - 0.64) / 3.536 * (E - F14) = 0.536 * (E - F14).
F14 and E are the values printed in the notebook's log (ref_outputs/sadam/*.log).
The notebook value enters v4 with weight 1 at 0.63 mm and v4 enters v6..v8 sands with
weight 1/2, and the notebook's E with weight 1/2 inside its own 0.63 value, so v8 sands
move by -0.25 * (E_lin - E_gamma). 0.2 mm is then re-interpolated in logit space (see v7).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT  # noqa: E402

NB = {  # sample: (stereo F(0.63) at 14 px/mm, linearly extrapolated F(0.63)) from the notebook log
    "HPC_Airbus BS10-4bis7": (41, 54), "HPC_Airbus BS12-5bis8": (45, 63), "HPC_Airbus BS6-3": (44, 65),
    "HPC_Kleinkummerfeld 18-3": (39, 49), "HPC_Kleinkummerfeld 2-2": (42, 50),
    "HPC_Kleinkummerfeld 2-3": (32, 43), "HPC_Kleinkummerfeld 9-4": (38, 49)}
GAMMA, LIN = 0.64, 2.536

P = pd.read_csv(ROOT / "runs" / "blend_v8_test.csv").set_index("sample_id")[COLS]
t = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)
logit = lambda v: np.log(v / (1 - v))  # noqa: E731
for s, (f14, e) in NB.items():
    delta = (LIN - GAMMA) / (1 + LIN) * (e - f14)
    P.loc[s, "0.63"] -= 0.25 * delta
    a, b = logit(np.clip(P.loc[s, ["0.063", "0.63"]].to_numpy(float) / 100, 2e-3, 1 - 2e-3))
    P.loc[s, "0.2"] = 100 / (1 + np.exp(-(a + (b - a) * t)))
P = P.clip(0, 100).cummax(axis=1)
P["200"] = 100.0
P.to_csv(ROOT / "runs" / "blend_v9_test.csv")
print(P.loc[list(NB), ["0.063", "0.2", "0.63", "2"]].round(1).to_string())
