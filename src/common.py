"""Shared paths, metric and CDF helpers for soil-grain-size-from-photos."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_IMG = DATA / "Training-All_Photos_updated" / "Training-All_Photos_updated"
TEST_IMG = DATA / "Test_All_Photos" / "Test_All_Photos"

COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
SIZES = np.array([float(c) for c in COLS])
# Left-rule weights: |F_i - G_i| * log10(x_{i+1}/x_i) for the first 10 points.
# Max = 100 * sum(w) ~= 500, matching the stated metric range [0, 500].
W = np.diff(np.log10(SIZES))


def emd(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-sample log-weighted EMD between cumulative curves, shape (n, 11)."""
    y_true = np.atleast_2d(y_true)
    y_pred = np.atleast_2d(y_pred)
    return (np.abs(y_true[:, :10] - y_pred[:, :10]) * W).sum(axis=1)


def repair(y: np.ndarray) -> np.ndarray:
    """Clip to [0, 100], force monotone non-decreasing, last point = 100."""
    y = np.clip(np.atleast_2d(y).astype(float), 0, 100)
    y = np.maximum.accumulate(y, axis=1)
    y[:, -1] = 100.0
    return y


def interp_cum(edges, cum, x):
    """Linear interpolation of a cumulative curve on a log10(d) axis.

    edges: increasing sieve sizes (mm, >0), cum: cumulative % at edges.
    Below edges[0] the value is undefined (NaN); above edges[-1] it is 100.
    """
    le, lx = np.log10(np.asarray(edges, float)), np.log10(np.asarray(x, float))
    out = np.interp(lx, le, np.asarray(cum, float))
    out[lx < le[0] - 1e-12] = np.nan
    out[lx > le[-1]] = 100.0
    return out


# Deep Granulometry (Coenen 2022/23, LUH, CC BY-NC 3.0) label conventions,
# read off the dataset's example figures:
#   fine   (0-2 mm):   6 bin fractions, edges 0|0.063|0.125|0.25|0.5|1|2
#   coarse (0.1-32mm): 9 bin fractions, edges 0.125|0.25|0.5|1|2|4|8|16|31.5|63
DG_FINE_EDGES = [0.063, 0.125, 0.25, 0.5, 1.0, 2.0]
DG_COARSE_EDGES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 31.5, 63.0]


def dg_target(kind: str, fracs) -> tuple[np.ndarray, np.ndarray]:
    """Map Deep Granulometry bin fractions to (11-point cumulative %, mask)."""
    f = np.asarray(fracs, float)
    f = f / f.sum()
    if kind == "fine":
        cum = 100 * np.cumsum(f)                 # at 0.063 ... 2
        y = interp_cum(DG_FINE_EDGES, cum, SIZES)
        mask = ~np.isnan(y)                      # silt/clay split below 0.063 unknown
    elif kind == "coarse":
        cum = 100 * np.concatenate([[0.0], np.cumsum(f)])  # 0 at 0.125 mm
        y = interp_cum(DG_COARSE_EDGES, cum, SIZES)
        y[np.isnan(y)] = 0.0                     # washed aggregate: nothing < 0.125 mm
        mask = np.ones(11, bool)
    else:
        raise ValueError(kind)
    y = np.nan_to_num(y)
    y[-1] = 100.0
    return y, mask


def load_labels() -> pd.DataFrame:
    return pd.read_csv(DATA / "Training_labels_updated.csv").set_index("sample_id")


def load_ppm() -> pd.DataFrame:
    return pd.read_csv(DATA / "ppm_updated.csv")


def _camera_of(name: str) -> str:
    n = name.lower().replace("_", " ")
    if n.startswith("iphone14") or n.startswith("iphone 14"):
        return "iPhone 14"
    if n.startswith("iphone16") or n.startswith("iphone 16"):
        return "iPhone 16"
    if n.startswith("motorola edge 60 fusion"):
        return "Motorola Edge 60 Fusion"
    if n.startswith("motorola edge"):
        return "Motorola Edge"
    if n.startswith("samsung a52"):
        return "Samsung A52"
    raise ValueError(f"unknown camera in {name!r}")


def _test_id_of(name: str) -> str:
    """Map a test photo file name to its sample_submission id."""
    stem = Path(name).stem
    stem = re.sub(r"\s*\(\d+\)$", "", stem)
    stem = re.sub(r"^iPhone_?1[46]_", "", stem)
    # 'HPC_Münster_BS6_9,0-10m' -> 'HPC_Muenster_BS6_9_0-10m'
    return stem.replace("ü", "ue").replace(",", "_")


def image_index() -> pd.DataFrame:
    """One row per photo: path, split, sample_id, camera, ppm.

    ppm.csv gives the camera's native px/mm, but most training photos were
    downscaled (Motorola 4000->1600 px, Samsung 9248->1599 px), so the
    effective px/mm is native_ppm * actual_long_side / native_long_side
    (~4.6 px/mm for all downscaled train photos; test photos are native).
    """
    from PIL import Image

    cams = load_ppm().set_index("phone")
    rows = []
    files = [(p, "train") for p in sorted(TRAIN_IMG.iterdir())] + [(p, "test") for p in sorted(TEST_IMG.iterdir())]
    for p, split in files:
        cam = _camera_of(p.name)
        if split == "train":
            sid = re.search(r"([FGH]\d{3})", p.name).group(1)
        else:
            sid = _test_id_of(p.name)
        with Image.open(p) as im:
            long_side = max(im.size)
        c = cams.loc[cam]
        native_long = max(c.width, c.height)
        rows.append(dict(path=p, split=split, sample_id=sid, camera=cam, ppm_native=c.ppm,
                         long_side=long_side, ppm=c.ppm * long_side / native_long))
    return pd.DataFrame(rows)


def central_crop(im, frac: float = 0.76):
    """Keep the central `frac` of each side (drops tray walls / background)."""
    w, h = im.size
    dx, dy = int(w * (1 - frac) / 2), int(h * (1 - frac) / 2)
    return im.crop((dx, dy, w - dx, h - dy))
