"""Coarse part of the curve from SAM stone masks, calibrated on training soils.

F_sam(s) = 100 * (1 - area of stones with k*d_eq > s / image area), s in
{6.3, 20, 63} mm (k = sieve/equivalent-diameter factor). Calibration per point:
y = a + b * x fitted on the 24 training soils (LOSO reported), plus the raw
measurement for comparison.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, load_labels  # noqa: E402

PTS = ["6.3", "20", "63"]
lab = load_labels()
df = pd.read_pickle(DATA / "proc" / "g4.5" / "sam_stones.pkl")
imgs = pd.DataFrame(df.attrs["imgs"]).set_index("file")
df.attrs = {}
by_file = {f: g for f, g in df.groupby("file")}


def curves(k):
    out = []
    for f, im in imgs.iterrows():
        st = by_file.get(f, df.iloc[:0])
        row = dict(file=f, group=im.group)
        for s in PTS:
            row[s] = 100 * (1 - st.loc[k * st.d_eq > float(s), "area"].sum() / im.area_total)
        out.append(row)
    return pd.DataFrame(out).groupby("group")[PTS].mean()


for k in [0.7, 0.8, 0.9, 1.0]:
    C = curves(k)
    tr = C[C.index.str.startswith("comp:")].copy()
    tr.index = tr.index.str.removeprefix("comp:")
    y = lab.loc[tr.index, PTS]
    raw = (tr - y).abs().mean()
    # LOSO linear calibration
    cal_err = {}
    for s in PTS:
        e = []
        for sid in tr.index:
            m = tr.index != sid
            b, a = np.polyfit(tr.loc[m, s], y.loc[m, s], 1) if tr.loc[m, s].std() > 1e-6 else (0.0, y.loc[m, s].mean())
            e.append(abs(np.clip(a + b * tr.loc[sid, s], 0, 100) - y.loc[sid, s]))
        cal_err[s] = np.mean(e)
    print(f"k={k}: raw MAE " + " ".join(f"{s}:{raw[s]:5.1f}" for s in PTS) +
          " | LOSO-calibrated MAE " + " ".join(f"{s}:{cal_err[s]:5.1f}" for s in PTS))

K = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
C = curves(K)
tr = C[C.index.str.startswith("comp:")].copy(); tr.index = tr.index.str.removeprefix("comp:")
print(f"\nk={K}: training soils, measured vs true")
print(pd.concat([tr.round(1), lab.loc[tr.index, PTS].add_prefix("true_").round(1)], axis=1).sort_values("6.3").to_string())
te = C[C.index.str.startswith("test:")]
print("\ntest (raw SAM):\n", te.round(1).to_string())
te.to_csv(ROOT / "runs" / f"sam_coarse_test_k{K}.csv")
