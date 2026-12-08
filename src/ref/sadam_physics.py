"""Local reproduction of 'Soil PSD - Physics, Not Deep Learning' by Sadam Torres
(https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning, Apache-2.0).
Changes: thread pool instead of process pool (Windows), paths, output file name."""
import os, sys
DATA_ROOT = os.path.abspath(sys.argv[1]); OUT_ROOT = os.path.abspath(sys.argv[2]); os.makedirs(OUT_ROOT, exist_ok=True)
import os, re, glob, json, warnings, time
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.segmentation import felzenszwalb, watershed
from skimage.morphology import h_maxima
from skimage.measure import regionprops
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.base import clone
from multiprocessing.pool import ThreadPool as Pool
warnings.filterwarnings("ignore")

# ---- locate the competition files (works whatever the dataset slug is) ----
def find(pattern):
    hits = glob.glob(os.path.join(DATA_ROOT, "**", pattern), recursive=True)
    assert hits, pattern
    return hits[0]
LABELS = find("Training_labels*.csv"); SAMPLE_SUB = find("sample_submission.csv")
TRAIN_DIR = os.path.dirname(find("Samsung_A52_F827_01.jpg")); TEST_DIR = os.path.dirname(find("iPhone14_HPC_Audorfring (1).JPG"))
WORK = os.path.join(OUT_ROOT, "work"); os.makedirs(f"{WORK}/norm", exist_ok=True)
N_JOBS = os.cpu_count() or 2
print(TRAIN_DIR, "\n", TEST_DIR, "\n jobs:", N_JOBS)

SUPPORT = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
W = np.diff(np.log10(SUPPORT))
def emd(Y, P): return (np.abs(Y - P)[:, :-1] * W).sum(1)      # the competition metric, per sample
lab = pd.read_csv(LABELS); lab.columns = ["sample_id"] + COLS
print("baseline (uniform):", emd(lab[COLS].values, np.tile(np.cumsum([100/11]*11), (len(lab), 1))).mean().round(1))
loo_mean = np.array([np.delete(lab[COLS].values, i, 0).mean(0) for i in range(len(lab))])
print("baseline (mean curve, LOO):", emd(lab[COLS].values, loo_mean).mean().round(1))
s = np.linalg.svd(lab[COLS].values - lab[COLS].values.mean(0), compute_uv=False)
print("PCA variance explained:", (s**2 / (s**2).sum()).round(3)[:3])

PPM_COMMON = 4.5
PPM_NATIVE = {"Motorola_Edge": (11.492, 4000), "Samsung_A52": (26.33, 9248), "Motorola_Edge_60_fusion": (12.465, 4096),
              "iPhone14": (13.942, 4032), "iPhone_16": (19.525, 5712), "iPhone16": (19.525, 5712)}

def camera_and_id(fname, split):
    base = os.path.splitext(os.path.basename(fname))[0]
    if split == "train":
        m = re.match(r"(Motorola_Edge_60_fusion|Motorola_Edge|Samsung_A52)_([A-Z]\d{3})_(\d+)", base)
        return m.group(1), m.group(2), int(m.group(3))
    m = re.match(r"(iPhone_16|iPhone16|iPhone14)_HPC_(.+?)(?: \((\d+)\))?$", base)
    return m.group(1), "HPC_" + m.group(2).replace("Münster", "Muenster").replace(",", "_"), int(m.group(3) or 0)

def crop_tray(img, occ=0.45):
    H, W_ = img.shape[:2]; s = 400 / max(H, W_)
    small = cv2.GaussianBlur(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 3)
    labc = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32); h, w = labc.shape[:2]
    center = labc[int(.3*h):int(.7*h), int(.3*w):int(.7*w)].reshape(-1, 3); med = np.median(center, 0)
    d = np.linalg.norm(labc - med, axis=2)
    thr = max(np.percentile(np.linalg.norm(center - med, axis=1), 95) * 1.6, 12)
    soil = (d < thr) & (labc[..., 0] > 0.5 * med[0])
    rows, cols = soil.mean(1), soil.mean(0)
    def expand(v, c):
        a = b = c
        while a > 0 and v[a-1] > occ: a -= 1
        while b < len(v)-1 and v[b+1] > occ: b += 1
        return a, b
    y0, y1 = expand(rows, h//2); x0, x1 = expand(cols, w//2)
    y0, y1, x0, x1 = int(y0/s), int((y1+1)/s), int(x0/s), int((x1+1)/s)
    hh, ww = y1-y0, x1-x0
    return img[y0+int(.03*hh):y1-int(.03*hh), x0+int(.03*ww):x1-int(.03*ww)]

def load_crop(path, cam, target_ppm=None):
    im = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    ppm_nat, w_nat = PPM_NATIVE[cam]; ppm_eff = ppm_nat * max(im.shape[:2]) / w_nat
    crop = crop_tray(im)
    if target_ppm is None: return crop, ppm_eff
    s = target_ppm / ppm_eff
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), target_ppm

def prep_one(args):
    split, f = args
    cam, sid, k = camera_and_id(f, split)
    crop, _ = load_crop(f, cam, PPM_COMMON)
    name = f"{split}__{sid}__{cam}__{k:02d}.jpg"
    Image.fromarray(crop).save(f"{WORK}/norm/{name}", quality=75)
    return dict(file=name, split=split, sample_id=sid, camera=cam, shot=k, src=f)

jobs = [("train", f) for f in sorted(glob.glob(f"{TRAIN_DIR}/*.jpg"))] + [("test", f) for f in sorted(glob.glob(f"{TEST_DIR}/*.JPG"))]
with Pool(N_JOBS) as p: meta = pd.DataFrame(p.map(prep_one, jobs))
print(meta.groupby(["split", "camera"]).size())

BANDS_MM = [0.25, 0.5, 1, 2, 4, 8, 16, 32]; WIN_MM = [1, 2, 4, 8, 16]
def gray_norm(img, ppm=PPM_COMMON):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), 60 * ppm / 4) + 1e-3)
def band_energy(gn, ppm=PPM_COMMON):
    out, prev = {}, cv2.GaussianBlur(gn, (0, 0), 0.125 * ppm)
    for s in BANDS_MM:
        cur = cv2.GaussianBlur(gn, (0, 0), s * ppm); out[f"dog_{s}"] = float(np.sqrt(np.mean((prev - cur) ** 2))); prev = cur
    tot = sum(out.values()) + 1e-9; out.update({f"dogfrac_{s}": out[f"dog_{s}"] / tot for s in BANDS_MM})
    w = np.array([out[f"dog_{s}"] for s in BANDS_MM]); out["dog_centroid_log2mm"] = float((w * np.log2(BANDS_MM)).sum() / w.sum())
    return out
def radial_spectrum(gn, ppm=PPM_COMMON):
    h, w = gn.shape; cy, cx = h // 2, w // 2; r = min(h, w, 512) // 2
    patch = gn[cy-r:cy+r, cx-r:cx+r] - gn.mean(); win = np.outer(np.hanning(patch.shape[0]), np.hanning(patch.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(patch * win))) ** 2
    yy, xx = np.indices(F.shape); c = np.array(F.shape) // 2
    freq = np.sqrt((yy-c[0])**2 + (xx-c[1])**2) / patch.shape[0] * ppm
    edges = 1 / np.array([64, 32, 16, 8, 4, 2, 1, 0.5, 0.25]); tot = F[freq > edges[0]].sum() + 1e-9; out = {}
    for i in range(len(edges) - 1):
        m = (freq >= edges[i]) & (freq < edges[i+1]); out[f"psd_{1/edges[i]:.3g}mm"] = float(np.log10(F[m].sum() / tot + 1e-9))
    m = (freq > 1/32) & (freq < 2); out["psd_slope"] = float(np.polyfit(np.log10(freq[m]), np.log10(F[m] + 1e-9), 1)[0])
    return out
def local_std(gn, ppm=PPM_COMMON):
    out = {}
    for wmm in WIN_MM:
        k = int(wmm * ppm) | 1; mu = cv2.blur(gn, (k, k)); mu2 = cv2.blur(gn * gn, (k, k))
        out[f"lstd_{wmm}"] = float(np.sqrt(np.maximum(mu2 - mu * mu, 0)).mean())
    return out
def gradient_feats(gn):
    mag = np.hypot(cv2.Sobel(gn, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gn, cv2.CV_32F, 0, 1, ksize=3))
    return {"grad_mean": float(mag.mean()), "grad_p50": float(np.median(mag)), "grad_p90": float(np.percentile(mag, 90)),
            "grad_p99": float(np.percentile(mag, 99)), "grad_cv": float(mag.std() / (mag.mean() + 1e-9))}
def lbp_feats(g8):
    out = {}
    for R in (1, 2, 4):
        lbp = local_binary_pattern(g8, 8, R, "uniform"); hist = np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size
        out.update({f"lbp{R}_{i}": float(v) for i, v in enumerate(hist)})
    return out
def glcm_feats(g8):
    q = (g8 // 8).astype(np.uint8); out = {}
    for d in (1, 2, 4, 9, 18):
        G = graycomatrix(q, [d], [0, np.pi/2], levels=32, symmetric=True, normed=True)
        for p in ("contrast", "homogeneity", "correlation"): out[f"glcm_{p}_{d}"] = float(graycoprops(G, p).mean())
    return out
def color_feats(img):
    labc = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32); hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32); L = labc[..., 0]
    return {"L_mean": float(L.mean()), "L_std": float(L.std()), "a_mean": float(labc[..., 1].mean()), "b_mean": float(labc[..., 2].mean()),
            "sat_mean": float(hsv[..., 1].mean()), "sat_std": float(hsv[..., 1].std()), "dark_frac": float((L < np.percentile(L, 50) - 2 * L.std()).mean())}
def segment_feats(img, ppm=PPM_COMMON):
    out = {}
    for scale, tag in ((50, "a"), (200, "b")):
        seg = felzenszwalb(img, scale=scale, sigma=0.8, min_size=4); areas = np.bincount(seg.ravel()); deq = 2 * np.sqrt(areas / np.pi) / ppm; tot = areas.sum()
        for s in SUPPORT[4:10]: out[f"seg{tag}_cum_{s}"] = float(areas[deq < s].sum() / tot)
        w = areas / tot; out[f"seg{tag}_d50"] = float(np.log10(np.interp(0.5, np.cumsum(w[np.argsort(deq)]), np.sort(deq)) + 1e-3))
        out[f"seg{tag}_n_per_cm2"] = float(len(areas) / (tot / ppm**2 / 100))
    return out
def feats_for_image(img):
    gn = gray_norm(img); g8 = np.clip(gn * 128, 0, 255).astype(np.uint8); f = {}
    for fn in (band_energy, radial_spectrum, local_std, gradient_feats): f.update(fn(gn))
    f.update(lbp_feats(g8)); f.update(glcm_feats(g8)); f.update(color_feats(img)); f.update(segment_feats(img)); return f
def tiles(img, tile_mm=70, max_tiles=6, ppm=PPM_COMMON):
    t = int(tile_mm * ppm); h, w = img.shape[:2]
    if h < t or w < t: return [img]
    ys = np.linspace(0, h-t, max(1, h//t)).astype(int); xs = np.linspace(0, w-t, max(1, w//t)).astype(int)
    out = [img[y:y+t, x:x+t] for y in ys for x in xs]
    if len(out) > max_tiles: out = [out[i] for i in np.linspace(0, len(out)-1, max_tiles).astype(int)]
    return out
def feat_one(name):
    img = cv2.cvtColor(cv2.imread(f"{WORK}/norm/{name}"), cv2.COLOR_BGR2RGB)
    return [dict(file=name, tile=-1, **feats_for_image(img))] + [dict(file=name, tile=i, **feats_for_image(t)) for i, t in enumerate(tiles(img))]

t0 = time.time()
with Pool(N_JOBS) as p: res = p.map(feat_one, meta.file.tolist(), chunksize=4)
F = pd.DataFrame([r for rs in res for r in rs]).merge(meta, on="file")
feat_cols = [c for c in F.columns if c not in ("file", "tile", "split", "sample_id", "camera", "shot", "src")]
print(F.shape, len(feat_cols), "features;", round((time.time()-t0)/60, 1), "min")

def project(P):
    P = np.clip(P, 0, 100); out = np.empty_like(P)
    for i, p in enumerate(P): out[i] = IsotonicRegression(y_min=0, y_max=100).fit_transform(np.arange(11), p)
    out[:, -1] = 100; return out

class CurveModel:
    def __init__(self, reg, n_pc=3, logit=True): self.reg, self.n_pc, self.logit = reg, n_pc, logit
    def _fwd(self, Y):
        if not self.logit: return Y
        p = np.clip(Y / 100, 0.005, 0.995); return np.log(p / (1 - p))
    def _inv(self, Z): return 100 / (1 + np.exp(-Z)) if self.logit else Z
    def fit(self, X, Y):
        self.sc = StandardScaler().fit(X); Z = self._fwd(Y)
        self.pca = PCA(self.n_pc).fit(Z) if self.n_pc else None; T = self.pca.transform(Z) if self.pca is not None else Z
        self.models = [clone(self.reg).fit(self.sc.transform(X), T[:, j]) for j in range(T.shape[1])]; return self
    def predict(self, X):
        T = np.column_stack([m.predict(self.sc.transform(X)) for m in self.models])
        return self._inv(self.pca.inverse_transform(T) if self.pca is not None else T)

def loso(F, cols, make_model):
    tr = F[F.split == "train"].merge(lab, on="sample_id"); sids = sorted(tr.sample_id.unique()); preds, truth = [], []
    for s in sids:
        a, b = tr[tr.sample_id != s], tr[tr.sample_id == s]
        p = project(make_model().fit(a[cols].values, a[COLS].values).predict(b[cols].values)).mean(0)
        preds.append(project(p[None])[0]); truth.append(b[COLS].values[0])
    return pd.Series(emd(np.array(truth), np.array(preds)), index=sids), np.array(preds)

make_main = lambda: CurveModel(Ridge(alpha=30), n_pc=3, logit=True)
e, P_loso = loso(F, feat_cols, make_main)
print(f"LOSO EMD: mean {e.mean():.1f}, median {e.median():.1f}")
print(e.round(0).sort_values().to_string())

# fines of the fine-grained training samples: the regressor has (almost) only silty soils to learn from
L = lab.set_index("sample_id")
fines_tab = pd.DataFrame({"true <2 mm": L.loc[e.index, "2"], "true <0.063 mm": L.loc[e.index, "0.063"],
                          "LOSO pred <0.063 mm": P_loso[:, COLS.index("0.063")]}, index=e.index)
print("\nFine-grained training samples (> 90 % < 2 mm):")
print(fines_tab[fines_tab["true <2 mm"] > 90].sort_values("true <0.063 mm").round(0).to_string())

ids_sorted = sorted(lab.sample_id, key=lambda s: (s[0], int(s[1:])))
SITE, g, prev = {}, 0, None
for s in ids_sorted:
    if prev is None or s[0] != prev[0] or int(s[1:]) - int(prev[1:]) > 12: g += 1
    SITE[s] = g; prev = s
SITE = pd.Series(SITE)

def cv_by_site(F, cols, make_model):
    tr = F[F.split == "train"].merge(lab, on="sample_id"); preds = {}
    for gk in sorted(SITE.unique()):
        hold = SITE.index[SITE == gk]; a, b = tr[~tr.sample_id.isin(hold)], tr[tr.sample_id.isin(hold)]
        pb = pd.DataFrame(project(make_model().fit(a[cols].values, a[COLS].values).predict(b[cols].values)),
                          index=b.sample_id.values, columns=COLS).groupby(level=0).mean()
        for s in pb.index: preds[s] = project(pb.loc[[s]].values)[0]
    sids = sorted(preds)
    return pd.Series(emd(L.loc[sids, COLS].values.astype(float), np.array([preds[s] for s in sids])), index=sids)

e_site = cv_by_site(F, feat_cols, make_main)
print("sites:", SITE.groupby(SITE).apply(lambda x: list(x.index)).tolist())
print(f"site-grouped CV ({SITE.nunique()} sites): mean EMD {e_site.mean():.1f}   |   leave-one-sample-out: {e.mean():.1f}")

LEVELS = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98]); LOGD = np.log10(SUPPORT); LO, HI = np.log10(0.0005), np.log10(200)
def curve_to_quantiles(y):
    yy = np.maximum.accumulate(np.concatenate([[0], y]) + np.arange(12) * 1e-6); return np.interp(LEVELS, yy, np.concatenate([[LO], LOGD]))
def quantiles_to_curve(q):
    xx = np.maximum.accumulate(np.concatenate([[LO], np.sort(q), [HI]]) + np.arange(len(q)+2) * 1e-6); return np.interp(LOGD, xx, np.concatenate([[0], LEVELS, [100]]))
class QuantileModel:
    def __init__(self, reg): self.reg = reg
    def fit(self, X, Y):
        self.sc = StandardScaler().fit(X); Q = np.array([curve_to_quantiles(y) for y in Y])
        self.models = [clone(self.reg).fit(self.sc.transform(X), Q[:, j]) for j in range(Q.shape[1])]; return self
    def predict(self, X):
        Q = np.column_stack([m.predict(self.sc.transform(X)) for m in self.models]); return np.array([quantiles_to_curve(q) for q in Q])

tr = F[F.split == "train"].merge(lab, on="sample_id"); te = F[F.split == "test"].copy()
main = make_main().fit(tr[feat_cols].values, tr[COLS].values)
te[COLS] = project(main.predict(te[feat_cols].values))
P_main = te.groupby("sample_id")[COLS].mean(); P_main = pd.DataFrame(project(P_main.values), index=P_main.index, columns=COLS)

trf, tef = tr[tr.tile == -1], te[te.tile == -1]
anchor = QuantileModel(Ridge(alpha=0.1)).fit(trf[["dog_centroid_log2mm"]].values, trf[COLS].values)
tef = tef.copy(); tef[COLS] = project(anchor.predict(tef[["dog_centroid_log2mm"]].values))
P_anc = tef.groupby("sample_id")[COLS].mean(); P_anc = pd.DataFrame(project(P_anc.values), index=P_anc.index, columns=COLS)
c_max = trf.groupby("sample_id").dog_centroid_log2mm.mean().max()
c_test = tef.groupby("sample_id").dog_centroid_log2mm.mean()
w_anchor = ((c_test - c_max) / 0.5).clip(0, 1)
P_reg = P_main.mul(1 - w_anchor, axis=0) + P_anc.mul(w_anchor, axis=0)
P_reg = pd.DataFrame(project(P_reg.values), index=P_reg.index, columns=COLS)
P_reg["63"] = P_reg["63"].clip(lower=85)   # physical cap: no cobbles > 63 mm covering > 15 % of a tray were seen
print(pd.DataFrame({"scale_centroid": c_test.round(2), "train_max": round(c_max, 2), "anchor_weight": w_anchor.round(2)}).to_string())

def segment_grains(img, ppm, dmin_mm, contrast_thr=0.06, solidity_thr=0.6):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    gs = cv2.GaussianBlur(gn, (0, 0), max(0.3 * dmin_mm * ppm / 2, 0.6)); loc = cv2.GaussianBlur(gs, (0, 0), 2 * dmin_mm * ppm)
    rmin = max(dmin_mm * ppm / 2, 1.0); bright = ndi.binary_opening(gs > loc, iterations=max(1, int(rmin / 2)))
    dist = ndi.distance_transform_edt(bright); markers, n = ndi.label(h_maxima(dist, max(0.5 * rmin, 0.5)) & (dist >= rmin))
    if n == 0: return None
    labk = watershed(-dist, markers, mask=bright); ids = np.arange(1, n + 1)
    dil = ndi.grey_dilation(labk, size=5); outer = (labk == 0) & (dil > 0)
    contrast = ndi.mean(gs, labk, ids) - np.nan_to_num(ndi.mean(np.where(outer, gs, np.nan), dil, ids), nan=1.0)
    keep = np.zeros(n + 1, bool)
    for rp in regionprops(labk):
        if rp.solidity >= solidity_thr and contrast[rp.label - 1] >= contrast_thr and 2 * np.sqrt(rp.area / np.pi) / ppm >= dmin_mm: keep[rp.label] = True
    return np.where(keep[labk], labk, 0)

def hf_energy(img, ppm, scale_mm):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); gn = g / (cv2.GaussianBlur(g, (0, 0), 20 * ppm / 4) + 1e-3)
    hf = gn - cv2.GaussianBlur(gn, (0, 0), max(scale_mm * ppm / 4, 0.6)); return cv2.GaussianBlur(hf * hf, (0, 0), max(scale_mm * ppm / 2, 1.0)) ** 0.5

def segment_multiscale(img, ppm, scales_mm=(8, 2.5, 0.8, 0.25), hf_ratio=0.6):
    H, W_ = img.shape[:2]; free = np.ones((H, W_), bool); grains = []; accepted = np.zeros((H, W_), np.int32); nid = 0
    for si, dmin in enumerate(scales_mm):
        coarse = dmin >= 0.8
        labk = segment_grains(img, ppm, dmin, contrast_thr=0.10 if coarse else 0.05, solidity_thr=0.82 if coarse else 0.6)
        if labk is None: continue
        hf = hf_energy(img, ppm, dmin / 4); ids = np.unique(labk); ids = ids[ids > 0]
        if len(ids) == 0: continue
        area_all = ndi.sum(np.ones_like(labk), labk, ids); area_free = ndi.sum(free.astype(np.uint8), labk, ids); hf_in = ndi.mean(hf, labk, ids)
        dil = ndi.grey_dilation(labk, size=int(max(3, 0.5 * dmin * ppm)) | 1); ring = (labk == 0) & (dil > 0)
        hf_out = np.nan_to_num(ndi.mean(np.where(ring, hf, np.nan), dil, ids), nan=np.inf)
        dmax = scales_mm[si - 1] * 2.5 if si else 1e9
        for k, i in enumerate(ids):
            if area_free[k] < 0.8 * area_all[k]: continue
            d = 2 * np.sqrt(area_all[k] / np.pi) / ppm
            if d < dmin or d > dmax: continue
            if si < len(scales_mm) - 1 and hf_in[k] > hf_ratio * hf_out[k]: continue
            m = labk == i; nid += 1; accepted[m] = nid; grains.append((d, area_all[k])); free &= ~ndi.binary_dilation(m, iterations=2)
    grains = np.array(grains).reshape(-1, 2); gfin = scales_mm[-1]; hf = hf_energy(img, ppm, gfin)
    near = ndi.binary_dilation(accepted > 0, iterations=int(max(2, 1.5 * gfin * ppm)))
    smooth = hf < np.percentile(hf[accepted > 0], 30) if (accepted > 0).any() else np.ones_like(free)
    return grains, (free & ~near & smooth).mean()

def cumulative_ms(grains, matrix_frac, dmin_mm, shape_factor=0.9):
    d = grains[:, 0] * shape_factor; a = grains[:, 1]; tot = a.sum(); cum = np.full(len(SUPPORT), np.nan)
    for k, s in enumerate(SUPPORT):
        if s >= dmin_mm: cum[k] = 100 * (matrix_frac + (1 - matrix_frac) * (a[d < s].sum() / tot if tot > 0 else 1.0))
    cum[-1] = 100; return cum

def stereo_one(args):
    src, cam, sid, k, ppm, scales, tile_mm, n_tiles = args
    img, ppm = load_crop(src, cam, ppm); H, W_ = img.shape[:2]; T = int(tile_mm * ppm); rows = []
    ys = np.linspace(0, max(H - T, 0), max(1, H // T)).astype(int); xs = np.linspace(0, max(W_ - T, 0), max(1, W_ // T)).astype(int)
    for ti, (y, x) in enumerate([(y, x) for y in ys for x in xs][:n_tiles]):
        gr, mf = segment_multiscale(img[y:y+T, x:x+T], ppm, scales); cum = cumulative_ms(gr, mf, scales[-1])
        rows.append(dict(sample_id=sid, shot=k, ppm=ppm, tile=ti, n=len(gr), matrix=mf, **{f"st_{s}": c for s, c in zip(SUPPORT, cum)}))
    return rows

test_meta = meta[meta.split == "test"]
jobs = [(r.src, r.camera, r.sample_id, r.shot, 14.0, (8, 2.5, 0.8, 0.25), 60, 6) for r in test_meta.itertuples()]
t0 = time.time()
with Pool(N_JOBS) as p: res = p.map(stereo_one, jobs, chunksize=1)
ST = pd.DataFrame([r for rs in res for r in rs]); print(round((time.time()-t0)/60, 1), "min")
S14 = ST.groupby("sample_id")[["st_0.63", "st_2.0", "st_6.3", "st_20.0", "matrix"]].mean()
print(S14.round(1).to_string())

# "sand-like" samples: stereology says ≥ 85 % < 2 mm and the anchor is inactive
sand_ids = [s for s in S14.index if S14.loc[s, "st_2.0"] >= 85 and w_anchor.get(s, 0) == 0]
gravel_ids = [s for s in S14.index if 30 <= S14.loc[s, "st_2.0"] < 85 and w_anchor.get(s, 0) == 0]
print("sand-like:", sand_ids, "\ngravel-like:", gravel_ids)

sand_meta = test_meta[test_meta.sample_id.isin(sand_ids)]
jobs = []
for r in sand_meta.itertuples():
    ppm_nat = PPM_NATIVE[r.camera][0]
    for ppm in (min(14.0, ppm_nat), ppm_nat): jobs.append((r.src, r.camera, r.sample_id, r.shot, ppm, (8, 2.5, 0.8, 0.25), 40, 3))
t0 = time.time()
with Pool(N_JOBS) as p: res = p.map(stereo_one, jobs, chunksize=1)
R = pd.DataFrame([r for rs in res for r in rs]); print(round((time.time()-t0)/60, 1), "min")
ext = {}
for s in sand_ids:
    g = R[R.sample_id == s].groupby("ppm")[["st_0.63", "st_2.0"]].mean().sort_index()
    if len(g) < 2: ext[s] = g.iloc[-1].values; continue
    (p1, p2), (v1, v2) = g.index[-2:], g.values[-2:]; h1, h2 = 1/p1, 1/p2
    ext[s] = np.minimum(100, v2 + (v2 - v1) / (h1 - h2) * h2)        # extrapolate to h = 0
E = pd.DataFrame(ext, index=["0.63", "2"]).T
print(pd.concat([S14.loc[sand_ids, ["st_0.63"]].round(0), E.round(0)], axis=1).rename(columns={"st_0.63": "stereo@14ppm <0.63", "0.63": "extrapolated <0.63", "2": "extrapolated <2"}).to_string())

P = P_reg.copy()
for s in sand_ids:
    for c in ["0.63", "2"]: P.loc[s, c] = 0.5 * P_reg.loc[s, c] + 0.5 * E.loc[s, c]
    P.loc[s, "0.2"] = P_reg.loc[s, "0.2"] * P.loc[s, "0.63"] / max(P_reg.loc[s, "0.63"], 1e-6)
for s in gravel_ids:
    for c, sc in (("6.3", "st_6.3"), ("20", "st_20.0")): P.loc[s, c] = 0.5 * P_reg.loc[s, c] + 0.5 * S14.loc[s, sc]
CLEAN_SAND_FINES = 5.0   # % < 0.063 mm for loose, non-cohesive sands (training analogue H616: 2.8 %)
for s in sand_ids:
    r = CLEAN_SAND_FINES / max(P.loc[s, "0.063"], 1e-6)
    if r < 1:
        for c in ["0.002", "0.0063", "0.02", "0.063"]: P.loc[s, c] *= r
W02 = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)   # position of 0.2 mm between 0.063 and 0.63 mm on the log axis
for s in sand_ids:
    P.loc[s, "0.2"] = P.loc[s, "0.063"] + (P.loc[s, "0.63"] - P.loc[s, "0.063"]) * W02
P[COLS] = project(P[COLS].values).round(2); P["200"] = 100.0

sub = pd.read_csv(SAMPLE_SUB); assert set(sub.sample_id) == set(P.index), set(sub.sample_id) ^ set(P.index)
out = P.loc[sub.sample_id].reset_index()[["sample_id"] + COLS]
v = out[COLS].values; assert (v >= 0).all() and (v <= 100).all() and (np.diff(v, axis=1) >= -1e-9).all() and (v[:, -1] == 100).all()
out.to_csv(os.path.join(OUT_ROOT, "submission.csv"), index=False)
pd.set_option("display.width", 200); print(out.set_index("sample_id").round(0).astype(int).to_string())