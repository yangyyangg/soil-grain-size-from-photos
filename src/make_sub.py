"""Build a submission CSV from one or more runs' test predictions.

usage: make_sub.py <out_name> <runs/x/test_*.csv> [more csvs ...]  (averaged)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, repair  # noqa: E402

name, files = sys.argv[1], sys.argv[2:]
preds = [pd.read_csv(f, index_col=0)[COLS] for f in files]
p = sum(preds) / len(preds)
p.index = [i.removeprefix("test:") for i in p.index]
ss = pd.read_csv(DATA / "sample_submission.csv")
assert set(ss.sample_id) == set(p.index), set(ss.sample_id) ^ set(p.index)
vals = repair(np.round(p.loc[ss.sample_id, COLS].to_numpy(), 4))
assert (np.diff(vals, axis=1) >= 0).all() and (vals[:, -1] == 100).all() and vals.min() >= 0
sub = pd.DataFrame(vals, columns=COLS)
sub.insert(0, "sample_id", ss.sample_id.to_numpy())
out = ROOT / "submissions" / f"{name}.csv"
out.parent.mkdir(exist_ok=True)
sub.to_csv(out, index=False)
print(out)
print(sub.round(1).to_string(index=False))
