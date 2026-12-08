"""v2 ensemble: our v1 + public-notebook output (Sadam Torres, as data) + raw SAM coarse points."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT, repair  # noqa: E402

v1 = pd.read_csv(ROOT / "submissions" / "v1_combo.csv").set_index("sample_id")[COLS]
sd = pd.read_csv(ROOT / "ref_outputs" / "sadam" / "submission.csv").set_index("sample_id")[COLS].loc[v1.index]
sam = pd.read_csv(ROOT / "runs" / "sam_coarse_raw_test.csv", index_col=0)
sam.index = sam.index.str.removeprefix("test:")
P = (v1 + sd) / 2
COARSE = ["6.3", "20", "63"]
M = "HPC_Muenster_BS6_9_0-10m"
for s in ["HPC_Testfeld Lidl WHV", "HPC_Audorfring"]:
    for c in COARSE:
        P.loc[s, c] = (v1.loc[s, c] + sd.loc[s, c] + sam.loc[s, c]) / 3
for c in COARSE:
    P.loc[M, c] = (sd.loc[M, c] + sam.loc[M, c]) / 2
scale = P.loc[M, "6.3"] / sd.loc[M, "6.3"]
for c in COLS[:7]:
    P.loc[M, c] = sd.loc[M, c] * scale
P[:] = repair(P.to_numpy())
P.to_csv(ROOT / "runs" / "blend_v2_test.csv")
print(P.round(1).to_string())
