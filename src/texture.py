"""Hand-crafted texture features + logit-PCA ridge, and a scale-anchor model.

Feature families and the curve model (ridge on 3 PCs of logit curves, isotonic
projection) and the DoG-centroid quantile anchor follow the ideas of Sadam
Torres' public notebook (Apache-2.0); this is an independent implementation on
this repo's 4.5 px/mm crops (data/proc/g4.5, src/prep_comp.py).

Outputs
  data/proc/g4.5/texture_feats.pkl         one row per image tile (tile=-1: whole crop)
  runs/texture/oof.csv                      leave-one-soil-out predictions (ridge and anchor)
  runs/texture/test.csv                     test predictions (ridge, anchor, blended)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.segmentation import felzenszwalb
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import COLS, DATA, ROOT, SIZES, emd, load_labels  # noqa: E402

PPM = 4.5
PROC = DATA / "proc" / "g4.5"
BANDS = [0.25, 0.5, 1, 2, 4, 8, 16, 32]          # DoG band scales (mm)


# ---------------------------------------------------------------- features
def norm(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), 15 * PPM) + 1e-3)


def f_dog(gn):
    out, prev = {}, cv2.GaussianBlur(gn, (0, 0), 0.125 * PPM)
    for s in BANDS:
        cur = cv2.GaussianBlur(gn, (0, 0), s * PPM)
        out[f"dog{s}"] = float(np.sqrt(np.mean((prev - cur) ** 2)))
        prev = cur
    e = np.array([out[f"dog{s}"] for s in BANDS])
    for s, v in zip(BANDS, e / e.sum()):
        out[f"dogf{s}"] = float(v)
    out["dog_centroid"] = float((e * np.log2(BANDS)).sum() / e.sum())
    return out


def f_spectrum(gn):
    h, w = gn.shape
    r = min(h, w, 512) // 2
    p = gn[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]
    p = (p - p.mean()) * np.outer(np.hanning(2 * r), np.hanning(2 * r))
    P = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
    yy, xx = np.indices(P.shape)
    f = np.hypot(yy - r, xx - r) / (2 * r) * PPM                 # cycles / mm
    per = np.array([64, 32, 16, 8, 4, 2, 1, 0.5, 0.25])            # period edges (mm)
    tot = P[f > 1 / per[0]].sum() + 1e-9
    out = {f"psd{a:g}": float(np.log10(P[(f >= 1 / a) & (f < 1 / b)].sum() / tot + 1e-9)) for a, b in zip(per[:-1], per[1:])}
    m = (f > 1 / 32) & (f < 2)
    out["psd_slope"] = float(np.polyfit(np.log10(f[m]), np.log10(P[m] + 1e-9), 1)[0])
    return out


def f_local(gn):
    out = {}
    for wmm in [1, 2, 4, 8, 16]:
        k = int(wmm * PPM) | 1
        mu, mu2 = cv2.blur(gn, (k, k)), cv2.blur(gn * gn, (k, k))
        out[f"lstd{wmm}"] = float(np.sqrt(np.maximum(mu2 - mu * mu, 0)).mean())
    g = np.hypot(cv2.Sobel(gn, cv2.CV_32F, 1, 0), cv2.Sobel(gn, cv2.CV_32F, 0, 1))
    out.update(grad_mean=float(g.mean()), grad_p50=float(np.median(g)), grad_p90=float(np.percentile(g, 90)),
               grad_p99=float(np.percentile(g, 99)), grad_cv=float(g.std() / (g.mean() + 1e-9)))
    return out


def f_pattern(gn):
    g8 = np.clip(gn * 128, 0, 255).astype(np.uint8)
    out = {}
    for R in (1, 2, 4):
        lbp = local_binary_pattern(g8, 8, R, "uniform").astype(int)
        h = np.bincount(lbp.ravel(), minlength=10)[:10] / lbp.size
        out.update({f"lbp{R}_{i}": float(v) for i, v in enumerate(h)})
    q = (g8 // 8).astype(np.uint8)
    for d in (1, 2, 4, 9, 18):
        G = graycomatrix(q, [d], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
        for p in ("contrast", "homogeneity", "correlation"):
            out[f"glcm_{p}{d}"] = float(graycoprops(G, p).mean())
    return out


def f_colour(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    L = lab[..., 0]
    return dict(L_mean=float(L.mean()), L_std=float(L.std()), a_mean=float(lab[..., 1].mean()),
                b_mean=float(lab[..., 2].mean()), sat_mean=float(hsv[..., 1].mean()), sat_std=float(hsv[..., 1].std()),
                dark=float((L < np.median(L) - 2 * L.std()).mean()))


def f_segments(img):
    out = {}
    for scale in (50, 200):
        seg = felzenszwalb(img, scale=scale, sigma=0.8, min_size=4)
        a = np.bincount(seg.ravel()).astype(float)
        d = 2 * np.sqrt(a / np.pi) / PPM
        for s in SIZES[4:10]:
            out[f"seg{scale}_c{s:g}"] = float(a[d < s].sum() / a.sum())
        o = np.argsort(d)
        out[f"seg{scale}_d50"] = float(np.log10(np.interp(0.5, np.cumsum(a[o]) / a.sum(), d[o]) + 1e-3))
        out[f"seg{scale}_density"] = float(len(a) / (a.sum() / PPM ** 2 / 100))
    return out


def features(img):
    gn = norm(img)
    f = {}
    for fn in (f_dog, f_spectrum, f_local, f_pattern):
        f.update(fn(gn))
    f.update(f_colour(img))
    f.update(f_segments(img))
    return f


def tiles(img, tile_mm=70, n_max=6):
    T = int(tile_mm * PPM)
    h, w = img.shape[:2]
    if h < T or w < T:
        return []
    ys = np.linspace(0, h - T, max(1, h // T)).astype(int)
    xs = np.linspace(0, w - T, max(1, w // T)).astype(int)
    out = [img[y:y + T, x:x + T] for y in ys for x in xs]
    return [out[i] for i in np.linspace(0, len(out) - 1, min(n_max, len(out))).astype(int)]


def feat_job(r):
    img = cv2.cvtColor(cv2.imread(str(DATA / r["file"])), cv2.COLOR_BGR2RGB)
    rows = [dict(r, tile=-1, **features(img))]
    rows += [dict(r, tile=i, **features(t)) for i, t in enumerate(tiles(img))]
    return rows


def build_features():
    out = PROC / "texture_feats.pkl"
    if out.exists():
        return pd.read_pickle(out)
    ci = pd.read_csv(PROC / "comp_index.csv")
    ci["file"] = ci.file.str.replace("\\", "/")
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(feat_job, ci[["file", "source", "sample_id", "camera"]].to_dict("records"), chunksize=4))
    F = pd.DataFrame([r for rs in res for r in rs])
    F.to_pickle(out)
    return F


# ---------------------------------------------------------------- models
def project(P):
    P = np.clip(P, 0, 100)
    out = np.array([IsotonicRegression(y_min=0, y_max=100).fit_transform(np.arange(11), p) for p in P])
    out[:, -1] = 100
    return out


class CurveRidge:
    """Ridge on the first PCs of logit-transformed cumulative curves."""

    def __init__(self, alpha=30.0, n_pc=3):
        self.alpha, self.n_pc = alpha, n_pc

    def fit(self, X, Y):
        self.sc = StandardScaler().fit(X)
        Z = np.log(np.clip(Y / 100, 0.005, 0.995) / (1 - np.clip(Y / 100, 0.005, 0.995)))
        self.pca = PCA(self.n_pc).fit(Z)
        self.m = Ridge(self.alpha).fit(self.sc.transform(X), self.pca.transform(Z))
        return self

    def predict(self, X):
        Z = self.pca.inverse_transform(self.m.predict(self.sc.transform(X)))
        return 100 / (1 + np.exp(-Z))


LEVELS = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98])
LOGD = np.log10(SIZES)
LO, HI = np.log10(0.0005), np.log10(200)


def to_quantiles(y):
    yy = np.maximum.accumulate(np.concatenate([[0], y]) + np.arange(12) * 1e-6)
    return np.interp(LEVELS, yy, np.concatenate([[LO], LOGD]))


def from_quantiles(q):
    xx = np.maximum.accumulate(np.concatenate([[LO], np.sort(q), [HI]]) + np.arange(len(q) + 2) * 1e-6)
    return np.interp(LOGD, xx, np.concatenate([[0], LEVELS, [100]]))


class Anchor:
    """Each curve quantile (log size) linear in the DoG scale centroid: extrapolates to coarser soils."""

    def fit(self, x, Y):
        Q = np.array([to_quantiles(y) for y in Y])
        self.coef = [np.polyfit(x, Q[:, j], 1) for j in range(Q.shape[1])]
        return self

    def predict(self, x):
        Q = np.column_stack([np.polyval(c, x) for c in self.coef])
        return np.array([from_quantiles(q) for q in Q])


def sample_mean(frame, P):
    return pd.DataFrame(project(pd.DataFrame(P, index=frame.sample_id.values, columns=COLS)
                                .groupby(level=0).mean().values), index=sorted(frame.sample_id.unique()), columns=COLS)


if __name__ == "__main__":
    F = build_features()
    lab = load_labels()
    fc = [c for c in F.columns if c not in ("file", "source", "sample_id", "camera", "tile")]
    print(F.shape, len(fc), "features")
    tr = F[F.source == "comp_train"].merge(lab[COLS], left_on="sample_id", right_index=True)
    te = F[F.source == "comp_test"]
    # LOSO scan: whole crops + alpha 100 is better alone (36.6 vs 38.1; gravelly 15.4 vs 21.2) but the
    # gravel recipe actually used (CNN+ridge, 1/3 SAM at 6.3+) gets 11.76 vs 11.16 -> keep tiles + alpha 30.
    WHOLE, ALPHA, NPC = False, 30.0, 3
    if WHOLE:
        tr, te = tr[tr.tile == -1], te[te.tile == -1]

    # leave-one-soil-out
    oof_r, oof_a = {}, {}
    for s in sorted(tr.sample_id.unique()):
        a, b = tr[tr.sample_id != s], tr[tr.sample_id == s]
        oof_r[s] = sample_mean(b, CurveRidge(ALPHA, NPC).fit(a[fc].values, a[COLS].values).predict(b[fc].values)).iloc[0]
        a1, b1 = a[a.tile == -1], b[b.tile == -1]
        oof_a[s] = sample_mean(b1, Anchor().fit(a1.dog_centroid.values, a1[COLS].values).predict(b1.dog_centroid.values)).iloc[0]
    R, A = pd.DataFrame(oof_r).T, pd.DataFrame(oof_a).T
    Y = lab.loc[R.index, COLS]
    er, ea = emd(Y.values, R.values), emd(Y.values, A.values)
    print(f"LOSO EMD ridge {er.mean():.1f} (median {np.median(er):.1f}) | anchor {ea.mean():.1f}")
    out = ROOT / "runs" / "texture"
    out.mkdir(exist_ok=True)
    pd.concat({"ridge": R, "anchor": A}).to_csv(out / "oof.csv")

    # test: ridge, plus anchor for samples whose scale centroid exceeds the training range
    ridge = CurveRidge(ALPHA, NPC).fit(tr[fc].values, tr[COLS].values)
    PR = sample_mean(te, ridge.predict(te[fc].values))
    t1, te1 = tr[tr.tile == -1], te[te.tile == -1]
    PA = sample_mean(te1, Anchor().fit(t1.dog_centroid.values, t1[COLS].values).predict(te1.dog_centroid.values))
    c_max = t1.groupby("sample_id").dog_centroid.mean().max()
    c = te1.groupby("sample_id").dog_centroid.mean()
    w = ((c - c_max) / 0.5).clip(0, 1)
    PB = pd.DataFrame(project((PR.mul(1 - w, axis=0) + PA.mul(w, axis=0)).values), index=PR.index, columns=COLS)
    print(pd.DataFrame({"centroid": c, "train_max": c_max, "w_anchor": w}).round(2).to_string())
    pd.concat({"ridge": PR, "anchor": PA, "blend": PB}).to_csv(out / "test.csv")
    print(PB.round(1).to_string())
