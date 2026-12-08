"""Compare runs' out-of-fold EMD per competition soil (+ label-only baseline).

usage: analyze.py run1 [run2 ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT, emd, load_labels  # noqa: E402

lab = load_labels()
Y = lab[COLS].to_numpy()
loso_mean = np.stack([np.delete(Y, i, 0).mean(0) for i in range(len(Y))])
tab = pd.DataFrame({"fines<0.063": lab["0.063"].round(0), "<2mm": lab["2"].round(0),
                    "LOSO-mean": emd(Y, loso_mean)}, index=lab.index)
for r in sys.argv[1:]:
    o = pd.read_csv(ROOT / "runs" / r / "oof.csv", index_col=0)
    o = o[o.source == "comp"]
    tab[r] = o.emd.rename(lambda g: g.removeprefix("comp:"))
    for s, d in pd.read_csv(ROOT / "runs" / r / "oof.csv", index_col=0).groupby("source"):
        print(f"{r:12s} {s:10s} mean {d.emd.mean():6.2f}  median {d.emd.median():6.2f}  n={len(d)}")
print(tab.sort_values("fines<0.063").round(1).to_string())
print(tab.drop(columns=["fines<0.063", "<2mm"]).mean().round(2).to_string())
