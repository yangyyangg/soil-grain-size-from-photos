"""Calibrate stereo.py measurements on Deep Granulometry fine curves, apply to test sands.

F_k(s) = saved area-weighted cumulative in d_eq evaluated at d = s / k (log-interp).
Reports, per ppm: MAE vs truth at 0.2 / 0.63 / 2 mm for a grid of k, the
leave-one-curve-out MAE of a per-point linear calibration, and test-sand values.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT  # noqa: E402

df = pd.read_csv(ROOT / "runs" / "stereo_all.csv")
cc = [c for c in df.columns if c.startswith("c") and c[1:].replace(".", "").isdigit()]
grid = np.log10([float(c[1:]) for c in cc])
PTS = [0.2, 0.63, 2.0]


def F(frame, k, s):
    C = frame[cc].to_numpy(float)
    x = np.log10(s / k)
    return np.array([np.interp(x, grid, np.maximum.accumulate(np.nan_to_num(r, nan=0.0))) for r in C])


def per_group(frame, k):
    out = frame[["src", "group", "ppm"]].copy()
    for s in PTS:
        out[f"F{s:g}"] = F(frame, k, s)
    return out.groupby(["src", "group", "ppm"]).mean().reset_index()


dg = df[df.src == "dg"]
truth = dg.groupby("group")[["true0.2", "true0.63", "true2"]].mean()
print("DG curves:", truth.shape[0])

print("\nraw MAE vs truth by k (rows) and ppm:")
best = {}
for ppm in sorted(dg.ppm.unique()):
    line = []
    for k in [0.5, 0.6, 0.7, 0.8, 0.9]:
        g = per_group(dg[dg.ppm == ppm], k).set_index("group")
        mae = [np.abs(g[f"F{s:g}"] - truth[f"true{s:g}"]).mean() for s in PTS]
        line.append((k, mae))
    print(f" ppm {ppm:5.1f}: " + " | ".join(f"k={k}: " + "/".join(f"{m:4.1f}" for m in mae) for k, mae in line))
    best[ppm] = min(line, key=lambda t: t[1][0] + t[1][1])[0]
print("best k (0.2+0.63):", best)

# extrapolation to h=0 from 14 and 19.5 vs the 35 px/mm measurement, at a common k
K = float(sys.argv[1]) if len(sys.argv) > 1 else best[19.525]
g = per_group(dg, K).pivot(index="group", columns="ppm")
print(f"\nk={K}: DG per curve (F at 14 / 19.5 / 35 px/mm, extrapolated, truth)")
rows = []
for s in PTS:
    col = f"F{s:g}"
    v1, v2, v3 = g[(col, 14.0)], g[(col, 19.525)], g[(col, 35.09)]
    ext = (v2 + (v2 - v1) / (1 / 14 - 1 / 19.525) / 19.525).clip(0, 100)
    rows.append(pd.DataFrame({f"{s:g}@14": v1, f"{s:g}@19.5": v2, f"{s:g}@35": v3, f"{s:g}ext": ext,
                              f"{s:g}true": truth[f"true{s:g}"]}))
T = pd.concat(rows, axis=1)
print(T[[c for c in T.columns if c.startswith("0.63") or c.startswith("0.2")]].round(0).to_string())
for s in ["0.2", "0.63"]:
    print(f" {s}: MAE@19.5 {np.abs(T[s+'@19.5']-T[s+'true']).mean():.1f}  @35 {np.abs(T[s+'@35']-T[s+'true']).mean():.1f}"
          f"  extrap {np.abs(T[s+'ext']-T[s+'true']).mean():.1f}  corr@19.5 {T[s+'@19.5'].corr(T[s+'true']):.2f}")

# leave-one-curve-out linear calibration at 19.5 px/mm (the iPhone 16 resolution)
print("\nLOCO linear calibration at 19.5 px/mm:")
cal = {}
for s in ["0.2", "0.63"]:
    x, y = T[s + "@19.5"].values, T[s + "true"].values
    e = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        b, a = np.polyfit(x[m], y[m], 1)
        e.append(abs(np.clip(a + b * x[i], 0, 100) - y[i]))
    b, a = np.polyfit(x, y, 1)
    cal[s] = (a, b)
    print(f" {s}: y = {a:.1f} + {b:.2f} x   LOCO MAE {np.mean(e):.1f}   (predict-mean MAE {np.abs(y - y.mean()).mean():.1f})")

te = df[df.src == "test"]
gt = per_group(te, K).pivot(index="group", columns="ppm")
print(f"\ntest, k={K}:")
out = pd.DataFrame(index=gt.index)
for s in ["0.2", "0.63", "2"]:
    for p in sorted(te.ppm.unique()):
        if (f"F{s}", p) in gt.columns:
            out[f"{s}@{p:.1f}"] = gt[(f"F{s}", p)]
for s in ["0.2", "0.63"]:
    a, b = cal[s]
    out[f"{s}cal"] = (a + b * out[f"{s}@19.5"]).clip(0, 100) if f"{s}@19.5" in out else np.nan
print(out.round(1).to_string())
out.to_csv(ROOT / "runs" / f"stereo_test_k{K}.csv")
