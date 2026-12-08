"""Combine the low-res curve (gravel part) with the high-res sand split.

F(x) = F_low(2) * r_hi(x) for x in {0.063, 0.2, 0.63}, r_hi = F_hi(x)/F_hi(2);
below 0.063 mm the fines are split with the median ratios of the training soils.
Points >= 2 mm come from the low-res model.

usage: combine.py <low csv> <high csv> <out csv> [--oracle-check]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, ROOT, emd, load_labels, repair  # noqa: E402

lab = load_labels()
# silt/clay split: median of F(x)/F(0.063) over training soils with >= 2 % fines
L = lab[lab["0.063"] >= 2]
FINE_RATIOS = {c: float(np.median(L[c] / L["0.063"])) for c in ["0.002", "0.0063", "0.02"]}


def hi_weight(f2, lo=50.0, hi=90.0, cap=0.8):
    """Trust in the high-res sand split, from the low-res F(2 mm).

    Gravel-dominated soils (F2 <= lo): low-res model only (validated there).
    Sands (F2 >= hi): `cap` of the split from the high-res model, which can
    see sand grains but misses clumped cohesive fines (H374 check).
    """
    return np.clip((f2 - lo) / (hi - lo), 0, 1) * cap


def combine(low: pd.DataFrame, high: pd.DataFrame, cap=0.8, force_w=None) -> pd.DataFrame:
    out = low[COLS].copy()
    f2 = low["2"]
    r_hi = high[["0.063", "0.2", "0.63"]].div(high["2"].clip(lower=1e-6), axis=0)
    r_lo = low[["0.063", "0.2", "0.63"]].div(low["2"].clip(lower=1e-6), axis=0)
    w = hi_weight(f2.to_numpy(), cap=cap)[:, None] if force_w is None else np.full((len(f2), 1), force_w)
    r = w * r_hi.to_numpy() + (1 - w) * r_lo.to_numpy()
    for j, c in enumerate(["0.063", "0.2", "0.63"]):
        out[c] = f2 * r[:, j]
    for c, k in FINE_RATIOS.items():
        out[c] = out["0.063"] * k
    return pd.DataFrame(repair(out.to_numpy()), index=out.index, columns=COLS)


if __name__ == "__main__":
    print("fines split ratios (F(x)/F(0.063)):", {k: round(v, 3) for k, v in FINE_RATIOS.items()})
    if "--oracle-check" in sys.argv:
        # how much would the competition OOF improve with a perfect within-2mm split?
        o = pd.read_csv(ROOT / "runs" / sys.argv[2] / "oof.csv", index_col=0)
        o = o[o.source == "comp"]
        o.index = o.index.str.removeprefix("comp:")
        y = lab.loc[o.index, COLS]
        comb = combine(o, y, force_w=1.0)        # true split, predicted F(2)
        comb_ratio = combine(o, o, force_w=0.0)  # own split, but prior fines ratios
        e0, e1, e2 = emd(y.to_numpy(), o[COLS].to_numpy()), emd(y.to_numpy(), comb.to_numpy()), emd(y.to_numpy(), comb_ratio.to_numpy())
        t = pd.DataFrame({"fines": y["0.063"].round(0), "as_is": e0, "true_split": e1, "prior_fines": e2}, index=o.index)
        print(t.sort_values("fines").round(1).to_string())
        print(t.mean().round(2).to_string())
        sys.exit()
    low = pd.read_csv(sys.argv[1], index_col=0)
    high = pd.read_csv(sys.argv[2], index_col=0)
    res = combine(low, high.loc[low.index])
    res.to_csv(sys.argv[3])
    print(res.round(1).to_string())
