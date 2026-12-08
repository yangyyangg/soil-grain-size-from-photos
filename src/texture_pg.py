"""Texture features (src/texture.py) for the Photogranulometry photos -> data/proc/g4.5/texture_feats_pg.pkl."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from texture import PROC, feat_job  # noqa: E402

if __name__ == "__main__":
    ix = pd.read_csv(PROC / "pg_index.csv")
    ix["file"] = ix.file.str.replace("\\", "/")
    ix["sample_id"] = ix.group.str.removeprefix("pg:")
    ix["camera"] = "Canon EOS R5"
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(feat_job, ix[["file", "source", "sample_id", "camera"]].to_dict("records"), chunksize=4))
    F = pd.DataFrame([r for rs in res for r in rs])
    F.to_pickle(PROC / "texture_feats_pg.pkl")
    print(F.shape)
