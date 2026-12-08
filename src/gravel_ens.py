"""Equal-weight ensembles of out-of-fold members on the training soils (gravelly subset and all)."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, emd, load_labels, repair  # noqa: E402

lab = load_labels()


def oof(path):
    d = pd.read_csv(path)
    d = d[d.source == "comp"] if "source" in d else d
    d["g"] = d.group.str.removeprefix("comp:")
    return d.groupby("g")[COLS].mean()


M = {"cnn": oof(ROOT / "runs" / os.environ.get("CNN_RUN", "v1_all") / "oof.csv"),
     "tex": pd.read_csv(ROOT / "runs" / os.environ.get("TEX_RUN", "texture") / "oof.csv", index_col=[0, 1]).loc["ridge"][COLS],
     "cnx": oof(ROOT / "runs/ridge_convnext_tiny.fb/oof.csv"),
     "dino": oof(ROOT / "runs/ridge_vit_small/oof.csv")}
df = pd.read_pickle(DATA / "proc" / "g4.5" / "sam_stones.pkl")
imgs = pd.DataFrame(df.attrs["imgs"]).set_index("file"); df.attrs = {}
byf = {f: g for f, g in df.groupby("file")}
rows = []
for f, im in imgs.iterrows():
    st = byf.get(f, df.iloc[:0]); r = dict(group=im.group)
    for s in ["6.3", "20", "63"]:
        r[s] = 100 * (1 - st.loc[st.d_eq > float(s), "area"].sum() / im.area_total)
    rows.append(r)
SAM = pd.DataFrame(rows).groupby("group").mean()
SAM = SAM[SAM.index.str.startswith("comp:")]; SAM.index = SAM.index.str.removeprefix("comp:")

ids = sorted(set.intersection(*[set(m.index) for m in M.values()]))
gr = [s for s in ids if lab.loc[s, "2"] < 40]
Y = lab.loc[ids, COLS]
res = []
for r in range(1, 5):
    for combo in itertools.combinations(M, r):
        P = sum(M[k].loc[ids] for k in combo) / r
        for wsam in [0, 1 / 3]:
            Q = P.copy()
            for s in ["6.3", "20", "63"]:
                Q[s] = (1 - wsam) * P[s] + wsam * SAM.loc[ids, s]
            Q = pd.DataFrame(repair(Q.values), index=ids, columns=COLS)
            e = pd.Series(emd(Y.values, Q.values), index=ids)
            res.append(dict(members="+".join(combo), sam=round(wsam, 2), gravel=e[gr].mean(), all=e.mean(),
                            gravel_worst=e[gr].max()))
res = pd.DataFrame(res).sort_values("gravel")
print(f"{len(ids)} soils, {len(gr)} gravelly")
print(res.round(2).to_string(index=False))
