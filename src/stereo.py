"""Multi-scale grain stereology for sands, validated on Deep Granulometry.

Method idea (bright-grain watershed at several scales, area-weighted curve,
extrapolation of the resolution bias to zero pixel size) follows Sadam Torres,
"Soil PSD - Physics, Not Deep Learning" (Kaggle, Apache-2.0); this is an
independent implementation.

Per tile and scale dmin (mm), coarse to fine:
  normalised grey -> smooth -> bright-vs-local-mean mask -> distance transform
  -> h-maxima markers -> watershed -> keep compact, contrasted regions whose
  equivalent diameter is in [dmin, 2.5 * previous dmin] and which are not just
  a cluster of finer texture; accepted grains block the area for later scales.
F(s) = area of accepted grains with shape*d_eq < s / accepted area (grains
finer than the finest scale are invisible, so F is defined only for s >= dmin).
The measurement depends on resolution h = 1/ppm; we measure at two ppm and
extrapolate linearly in h to h = 0.

usage: stereo.py [dg|test|all]   -> runs/stereo_<what>.csv
"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, central_crop, dg_target, image_index  # noqa: E402

SCALES = (8.0, 2.5, 0.8, 0.25)
POINTS = (0.2, 0.63, 2.0)
SHAPE = 0.9
DGRID = np.round(np.geomspace(0.1, 40, 27), 4)   # d_eq grid (mm) for the saved area-weighted cumulative


def norm_grey(img, ppm, bg_mm=5.0):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), bg_mm * ppm) + 1e-3)


def texture(gn, ppm, scale_mm):
    hp = gn - cv2.GaussianBlur(gn, (0, 0), max(scale_mm * ppm / 4, 0.6))
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), max(scale_mm * ppm / 2, 1.0)))


def candidates(gn, ppm, dmin, coarse):
    """Watershed regions of bright blobs at scale dmin. Returns label image (0 = none)."""
    gs = cv2.GaussianBlur(gn, (0, 0), max(0.15 * dmin * ppm, 0.6))
    local = cv2.GaussianBlur(gs, (0, 0), 2 * dmin * ppm)
    rmin = max(dmin * ppm / 2, 1.0)
    fg = ndi.binary_opening(gs > local, iterations=max(1, int(rmin / 2)))
    dist = ndi.distance_transform_edt(fg)
    markers, n = ndi.label(h_maxima(dist, max(0.5 * rmin, 0.5)) & (dist >= rmin))
    if n == 0:
        return None
    lab = watershed(-dist, markers, mask=fg)
    ids = np.arange(1, n + 1)
    grown = ndi.grey_dilation(lab, size=5)
    ring = (lab == 0) & (grown > 0)
    inside = ndi.mean(gs, lab, ids)
    outside = np.nan_to_num(ndi.mean(np.where(ring, gs, np.nan), grown, ids), nan=1.0)
    c_thr, sol_thr = (0.10, 0.82) if coarse else (0.05, 0.60)
    keep = np.zeros(n + 1, bool)
    for rp in regionprops(lab):
        d = 2 * np.sqrt(rp.area / np.pi) / ppm
        if rp.solidity >= sol_thr and inside[rp.label - 1] - outside[rp.label - 1] >= c_thr and d >= dmin:
            keep[rp.label] = True
    return np.where(keep[lab], lab, 0)


def measure_tile(img, ppm, scales=SCALES, tex_ratio=0.6):
    gn = norm_grey(img, ppm)
    H, W = gn.shape
    free = np.ones((H, W), bool)
    grains = []
    for si, dmin in enumerate(scales):
        lab = candidates(gn, ppm, dmin, coarse=dmin >= 0.8)
        if lab is None:
            continue
        ids = np.unique(lab)[1:]
        if len(ids) == 0:
            continue
        area = ndi.sum(np.ones_like(lab), lab, ids)
        area_free = ndi.sum(free.astype(np.uint8), lab, ids)
        tex = texture(gn, ppm, dmin / 4)
        tex_in = ndi.mean(tex, lab, ids)
        grown = ndi.grey_dilation(lab, size=int(max(3, 0.5 * dmin * ppm)) | 1)
        ring = (lab == 0) & (grown > 0)
        tex_out = np.nan_to_num(ndi.mean(np.where(ring, tex, np.nan), grown, ids), nan=np.inf)
        dmax = scales[si - 1] * 2.5 if si else np.inf
        last = si == len(scales) - 1
        for k, i in enumerate(ids):
            d = 2 * np.sqrt(area[k] / np.pi) / ppm
            if area_free[k] < 0.8 * area[k] or not (dmin <= d <= dmax):
                continue
            if not last and tex_in[k] > tex_ratio * tex_out[k]:   # a cluster of finer grains, not one grain
                continue
            m = lab == i
            grains.append((d, area[k]))
            free &= ~ndi.binary_dilation(m, iterations=2)
    g = np.array(grains, float).reshape(-1, 2)
    out = {"n": len(g), "cover": g[:, 1].sum() / (H * W)}
    tot = g[:, 1].sum()
    for s in POINTS:
        out[f"F{s:g}"] = 100 * g[SHAPE * g[:, 0] < s, 1].sum() / tot if tot > 0 else np.nan
    for d in DGRID:   # raw area-weighted cumulative in d_eq, for refitting the shape factor later
        out[f"c{d:g}"] = 100 * g[g[:, 0] < d, 1].sum() / tot if tot > 0 else np.nan
    return out


def tiles(a, ppm, tile_mm, n_max):
    T = int(tile_mm * ppm)
    H, W = a.shape[:2]
    if H < T or W < T:
        return [a]
    ys = np.linspace(0, H - T, max(1, H // T)).astype(int)
    xs = np.linspace(0, W - T, max(1, W // T)).astype(int)
    out = [a[y:y + T, x:x + T] for y in ys for x in xs]
    return [out[i] for i in np.linspace(0, len(out) - 1, min(n_max, len(out))).astype(int)]


def resample(a, ppm_from, ppm_to):
    s = ppm_to / ppm_from
    if abs(s - 1) < 1e-3:
        return a
    return cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def job(args):
    meta, a, ppm_nat, ppms, tile_mm, n_tiles = args
    if isinstance(a, Path):
        a = np.asarray(central_crop(ImageOps.exif_transpose(Image.open(a)).convert("RGB"), 0.7))
    rows = []
    for ppm in ppms:
        b = resample(a, ppm_nat, ppm)
        for t, tl in enumerate(tiles(b, ppm, tile_mm, n_tiles)):
            rows.append(dict(**meta, ppm=ppm, tile=t, **measure_tile(tl, ppm)))
    return rows


def dg_jobs():
    z = zipfile.ZipFile(DATA / "external" / "deep_granulometry" / "FineAggregateData.zip")
    names = z.namelist()
    labels = {Path(n).stem: n for n in names if "/Label/" in n and n.endswith(".txt")}
    by_curve = {}
    for n in names:
        if "/Images/" in n and n.lower().endswith(".jpg") and Path(n).stem in labels:
            by_curve.setdefault(n.split("/")[-2], []).append(n)
    for cv in sorted(by_curve):
        for n in sorted(by_curve[cv])[:2]:
            fr = [float(v) for v in z.read(labels[Path(n).stem]).decode().split()]
            y, _ = dg_target("fine", fr)
            a = np.asarray(central_crop(Image.open(io.BytesIO(z.read(n))).convert("RGB"), 0.88))
            meta = dict(src="dg", group=cv, file=Path(n).stem,
                        **{f"true{c}": y[COLS.index(c)] for c in ["0.063", "0.2", "0.63", "2"]})
            yield (meta, a, 35.09, (14.0, 19.525, 35.09), 40, 1)


def test_jobs():
    idx = image_index()
    for r in idx[idx.split == "test"].itertuples():
        a = Path(r.path)
        ppm_nat = float(r.ppm_native)
        ppms = sorted({min(14.0, ppm_nat), ppm_nat})
        yield (dict(src="test", group=r.sample_id, file=r.path.name, camera=r.camera), a, ppm_nat, ppms, 40, 3)


def extrapolate(df, p_lo, p_hi, col):
    """Per group: linear in h = 1/ppm through the two group means, evaluated at h = 0."""
    g = df.groupby(["group", "ppm"])[col].mean().unstack()
    v1, v2 = g[p_lo], g[p_hi]
    h1, h2 = 1 / p_lo, 1 / p_hi
    return (v2 + (v2 - v1) / (h1 - h2) * h2).clip(0, 100)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    gens = {"dg": [dg_jobs], "test": [test_jobs], "all": [dg_jobs, test_jobs]}[what]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for gen in gens:
            futs = [ex.submit(job, j) for j in gen()]
            for k, f in enumerate(futs):
                rows += f.result()
                print(f"{gen.__name__} {k + 1}/{len(futs)} {rows[-1]['group']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "runs" / f"stereo_{what}.csv", index=False)
    print(df.groupby(["src", "group", "ppm"])[["n", "cover", "F0.2", "F0.63", "F2"]].mean().round(1).to_string())
