"""Calibrated SAM coarse points (2, 6.3, 20, 63 mm): y = a + b*x per point, fit on training soils."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ROOT, load_labels  # noqa: E402

K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
PTS = ["2", "6.3", "20", "63"]
lab = load_labels()
df = pd.read_pickle(DATA / "proc" / "g4.5" / "sam_stones.pkl")
imgs = pd.DataFrame(df.attrs["imgs"]).set_index("file"); df.attrs = {}
by = {f: g for f, g in df.groupby("file")}
rows = []
for f, im in imgs.iterrows():
    st = by.get(f, df.iloc[:0])
    rows.append({"group": im.group, **{s: 100 * (1 - st.loc[K * st.d_eq > float(s), "area"].sum() / im.area_total) for s in PTS}})
C = pd.DataFrame(rows).groupby("group")[PTS].mean()
tr = C[C.index.str.startswith("comp:")].copy(); tr.index = tr.index.str.removeprefix("comp:")
y = lab.loc[tr.index, PTS]
coef, loso = {}, {}
for s in PTS:
    b, a = np.polyfit(tr[s], y[s], 1); coef[s] = (a, b)
    e = []
    for sid in tr.index:
        m = tr.index != sid; bb, aa = np.polyfit(tr.loc[m, s], y.loc[m, s], 1)
        e.append(abs(np.clip(aa + bb * tr.loc[sid, s], 0, 100) - y.loc[sid, s]))
    loso[s] = np.mean(e)
print("calibration y = a + b*x:", {s: (round(a, 1), round(b, 2)) for s, (a, b) in coef.items()})
print("LOSO MAE:", {s: round(v, 1) for s, v in loso.items()}, " raw MAE:", (tr - y).abs().mean().round(1).to_dict())
te = C[C.index.str.startswith("test:")]
cal = pd.DataFrame({s: np.clip(coef[s][0] + coef[s][1] * te[s], 0, 100) for s in PTS}, index=te.index)
cal = cal.cummax(axis=1)
out = pd.concat([te.add_prefix("raw_"), cal.add_prefix("cal_")], axis=1)
print(out.round(1).to_string())
cal.to_csv(ROOT / "runs" / "sam_coarse_cal_test.csv"); te.to_csv(ROOT / "runs" / "sam_coarse_raw_test.csv")
