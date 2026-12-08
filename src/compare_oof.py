"""Per-soil OOF EMD of two CNN runs on the competition training soils (sands / gravels / silty).

usage: compare_oof.py <run_a> <run_b>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT, emd, load_labels  # noqa: E402

lab = load_labels()


def oof(run):
    d = pd.read_csv(ROOT / "runs" / run / "oof.csv")
    d = d[d.source == "comp"]
    return d.assign(g=d.group.str.removeprefix("comp:")).groupby("g")[COLS].mean()


a, b = (oof(r) for r in sys.argv[1:3])
ids = sorted(set(a.index) & set(b.index))
Y = lab.loc[ids, COLS].to_numpy()
t = pd.DataFrame({"F2": lab.loc[ids, "2"], "F063": lab.loc[ids, "0.063"],
                  sys.argv[1]: emd(Y, a.loc[ids].to_numpy()), sys.argv[2]: emd(Y, b.loc[ids].to_numpy())}, index=ids)
t["cls"] = np.where(t.F2 >= 85, "sand", np.where(t.F2 < 40, "gravel", "mixed/silty"))
print(t.sort_values("F2").round(1).to_string())
print(t.groupby("cls")[[sys.argv[1], sys.argv[2]]].agg(["mean", "count"]).round(2))
print("all:", t[[sys.argv[1], sys.argv[2]]].mean().round(2).to_dict())
