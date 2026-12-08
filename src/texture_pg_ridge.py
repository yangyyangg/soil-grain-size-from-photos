"""Texture ridge (src/texture.py CurveRidge) with Photogranulometry soils added to the training set.

LOSO over the competition training soils (PG soils always in training), then the gravel recipe check is
`TEX_RUN=texture_pg_<mode> python src/gravel_ens.py`.
usage: texture_pg_ridge.py <mode>   mode: hydro  = only PG soils with a full curve (hydrometer)
                                          impute = all PG soils; missing F(0.063) = F(0.08 sieve) * median
                                                   ratio of the hydrometer soils, finer points by their
                                                   median ratios to F(0.063)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, emd, load_labels  # noqa: E402
from texture import PROC, CurveRidge, sample_mean  # noqa: E402

MODE = sys.argv[1]
W_PG = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0  # PG rows are subsampled to this fraction
ALPHA, NPC = 30.0, 3
lab = load_labels()
F = pd.read_pickle(PROC / "texture_feats.pkl")
G = pd.read_pickle(PROC / "texture_feats_pg.pkl")
fc = [c for c in F.columns if c not in ("file", "source", "sample_id", "camera", "tile")]

s = pd.read_csv(DATA / "external" / "photogranulometry" / "raw" / "samples.csv", dtype={"sample_id": str})
s = s.set_index("sample_id")
Y = s[[f"grid_{c}mm" for c in COLS]].set_axis(COLS, axis=1)
full = Y.notna().all(axis=1)
if MODE == "impute":
    h = full & (s["%_0.08mm"] > 0)
    r063 = float((Y.loc[h, "0.063"] / s.loc[h, "%_0.08mm"]).median())
    fine = {c: float((Y.loc[h, c] / Y.loc[h, "0.063"]).median()) for c in COLS[:3]}
    miss = ~full & s["%_0.08mm"].notna()
    Y.loc[miss, "0.063"] = s.loc[miss, "%_0.08mm"] * r063
    for c, k in fine.items():
        Y.loc[miss, c] = Y.loc[miss, "0.063"] * k
    Y = Y.clip(0, 100).cummax(axis=1)
    print(f"imputed {int(miss.sum())} soils: F063/F080 {r063:.3f}, fine ratios", {k: round(v, 3) for k, v in fine.items()})
keep = Y.notna().all(axis=1)
pg = G.merge(Y[keep], left_on="sample_id", right_index=True)
print("PG soils used:", pg.sample_id.nunique())

tr = F[F.source == "comp_train"].merge(lab[COLS], left_on="sample_id", right_index=True)
te = F[F.source == "comp_test"]
oof = {}
for sid in sorted(tr.sample_id.unique()):
    a = pd.concat([tr[tr.sample_id != sid], pg])
    b = tr[tr.sample_id == sid]
    oof[sid] = sample_mean(b, CurveRidge(ALPHA, NPC).fit(a[fc].values, a[COLS].values).predict(b[fc].values)).iloc[0]
R = pd.DataFrame(oof).T
e = pd.Series(emd(lab.loc[R.index, COLS].values, R.values), index=R.index)
gr = lab.loc[R.index, "2"] < 40
print(f"LOSO ridge all {e.mean():.2f} | gravelly {e[gr].mean():.2f}")
out = ROOT / "runs" / f"texture_pg_{MODE}"
out.mkdir(exist_ok=True)
pd.concat({"ridge": R}).to_csv(out / "oof.csv")
ridge = CurveRidge(ALPHA, NPC).fit(pd.concat([tr, pg])[fc].values, pd.concat([tr, pg])[COLS].values)
pd.concat({"ridge": sample_mean(te, ridge.predict(te[fc].values))}).to_csv(out / "test.csv")
