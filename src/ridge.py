"""Ridge head on frozen features: leave-one-soil-out over the 24 competition soils.

usage: ridge.py <feats parquet name> [--save name]
Each sieve point gets its own ridge fit on the rows where that point is known
(aggregate fine-set rows have no silt/clay split). Sample features = mean over
the photos of a soil / curve. Aggregate curves are always in the training set.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, emd, repair  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("feats")
p.add_argument("--save", default="")
p.add_argument("--alpha", type=float, default=-1)
p.add_argument("--dgw", type=float, default=-1)
p.add_argument("--npc", type=int, default=-1)
a = p.parse_args()

df = pd.read_pickle(DATA / "proc" / "g4.5" / "feats" / a.feats)
fcols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
mcols = [f"m_{c}" for c in COLS]
g = df.groupby("group")
S = g[fcols].mean()
meta = g[["source"] + COLS + mcols].first()
X = S.to_numpy()
Yall = meta[COLS].to_numpy(float)
Mall = meta[mcols].to_numpy(bool)
src = meta.source.to_numpy()
comp = np.where(src == "comp")[0]
dg = np.where(np.char.startswith(src.astype(str), "dg"))[0]
test = np.where(src == "test")[0]


def fit_predict(tr, te, alpha, dgw, npc):
    sc = StandardScaler().fit(X[tr])
    Xt, Xe = sc.transform(X[tr]), sc.transform(X[te])
    if npc > 0:
        pca = PCA(n_components=min(npc, len(tr) - 1), random_state=0).fit(Xt)
        Xt, Xe = pca.transform(Xt), pca.transform(Xe)
    w = np.where(np.isin(tr, dg), dgw, 1.0)
    out = np.zeros((len(te), 11))
    out[:, 10] = 100
    for j in range(10):
        k = Mall[tr, j] & (w > 0)
        r = Ridge(alpha=alpha).fit(Xt[k], Yall[tr, j][k], sample_weight=w[k])
        out[:, j] = r.predict(Xe)
    return repair(out)


def loso(alpha, dgw, npc):
    pred = np.zeros((len(comp), 11))
    for i, c in enumerate(comp):
        tr = np.concatenate([np.delete(comp, i), dg]) if dgw > 0 else np.delete(comp, i)
        pred[i] = fit_predict(tr, np.array([c]), alpha, dgw, npc)[0]
    return emd(Yall[comp], pred), pred


grid = [(al, dw, n) for al in ([a.alpha] if a.alpha > 0 else [10, 100, 1000, 10000])
        for dw in ([a.dgw] if a.dgw >= 0 else [0, 0.1, 0.3, 1.0])
        for n in ([a.npc] if a.npc >= 0 else [0, 16])]
res = []
for al, dw, n in grid:
    e, _ = loso(al, dw, n)
    res.append(dict(alpha=al, dgw=dw, npc=n, emd=e.mean(), med=np.median(e), worst=e.max()))
res = pd.DataFrame(res).sort_values("emd")
print(f"{a.feats}: comp soils {len(comp)}, aggregate curves {len(dg)}")
print(res.head(12).round(2).to_string(index=False))
if a.save:
    best = res.iloc[0]
    e, pr = loso(best.alpha, best.dgw, int(best.npc))
    out = ROOT / "runs" / a.save
    out.mkdir(parents=True, exist_ok=True)
    oof = pd.DataFrame(pr, columns=COLS, index=meta.index[comp])
    oof["emd"] = e; oof["source"] = "comp"; oof.to_csv(out / "oof.csv")
    tr = np.concatenate([comp, dg]) if best.dgw > 0 else comp
    tp = pd.DataFrame(fit_predict(tr, test, best.alpha, best.dgw, int(best.npc)), columns=COLS, index=meta.index[test])
    tp.to_csv(out / "test_full.csv")
    print("saved", out, "best", best.to_dict())
    print(tp.round(1).to_string())
