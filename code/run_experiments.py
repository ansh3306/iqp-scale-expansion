"""
Reproduces all benchmark tables, sweeps, and figures cleanly from the .npz datasets
(no dependency on legacy CSVs).
Usage:  python3 run_experiments.py <path_to_npz>
Env:    QK_MAIN_ONLY=1  -> runs only the main benchmark + paired contrasts (used for Setting 2).
Outputs: out/results.json, out/benchmark_raw_alpha*.csv, out/figures/*.png
"""
import sys, os, json, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as _st
from sklearn.linear_model import Ridge

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_XGB = False

NPZ = sys.argv[1]
OUT = "out"
for d in ("figures", "tables"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

S = np.load(NPZ, allow_pickle=True)
LAM = 1e-3
ALPHA, BETA = 0.9, 0.55
ALPHA_R, BETA_R = 0.5, 0.25
C_GRID = [0.2, 0.25, 0.35, 0.45, 0.6, 0.75, 1.0, 1.25]
G_GRID = [0.03, 0.06, 0.125, 0.25, 0.5, 1.0]
L_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
RFF_D = 256
import importlib.metadata as _im, platform as _pf
R = {
    "has_xgboost": HAS_XGB,
    "gbt_backend": "xgboost.XGBRegressor" if HAS_XGB else "sklearn.ensemble.HistGradientBoostingRegressor",
    "environment": {
        "python": _pf.python_version(),
        "numpy": _im.version("numpy"),
        "scipy": _im.version("scipy"),
        "pandas": _im.version("pandas"),
        "matplotlib": _im.version("matplotlib"),
        "scikit-learn": _im.version("scikit-learn"),
        "xgboost": _im.version("xgboost") if HAS_XGB else None,
    },
}

# ------------------------------------------------------------------ kernels
_G = {}
def _grid(n):
    if n not in _G:
        G = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
        _G[n] = (G, G[:, :-1] * G[:, 1:])
    return _G[n]

def states(X, a, b):
    n = X.shape[1]
    G, GG = _grid(n)
    ph = a * X @ G.T + b * (X[:, :-1] * X[:, 1:]) @ GG.T
    return np.exp(-1j * ph) / np.sqrt(2.0 ** n)

def kern(A_, B_):
    ov = A_ @ B_.conj().T
    return ov.real ** 2 + ov.imag ** 2

def rbf(A_, B_, gamma=None):
    if gamma is None:
        gamma = 1.0 / A_.shape[1]
    d2 = (A_ ** 2).sum(1)[:, None] + (B_ ** 2).sum(1)[None, :] - 2 * A_ @ B_.T
    return np.exp(-gamma * np.clip(d2, 0, None))

def rff_kern(A_, B_, W):
    PA = A_ @ W.T
    PB = B_ @ W.T
    FA = np.concatenate([np.cos(PA), np.sin(PA)], axis=1) / np.sqrt(W.shape[0])
    FB = np.concatenate([np.cos(PB), np.sin(PB)], axis=1) / np.sqrt(W.shape[0])
    return FA @ FB.T

# ------------------------------------------------------------------ solvers & filters
def eig_gram(K):
    N = K.shape[0]
    ev, V = np.linalg.eigh(K / N)
    o = np.argsort(ev)[::-1]
    return np.clip(ev[o], 0.0, None), V[:, o]

def spectral_alpha(mu, V, y, lam, kind="tik", k=None):
    N = len(y)
    if kind == "tik":
        g = 1.0 / (mu + lam)
    elif kind == "tt":
        r = int(np.sum(mu > 1e-12))
        kc = min(k, r)
        m = np.zeros(N)
        m[:kc] = 1.0
        g = m / (mu + lam)
    elif kind == "dsd":
        delta = np.array([np.min(np.abs(mu[m] - np.delete(mu, m))) for m in range(N)])
        rho = np.clip(delta / (mu[0] + 1e-12), 1e-4, 1.0)
        g = 1.0 / (mu + lam / rho ** 2)
    else:
        raise ValueError(kind)
    return V @ (g * (V.T @ y)) / N

def krr_fit(Ktr, y, lam=LAM, intercept=False, eig=None):
    N = len(y)
    mu, V = eig if eig is not None else eig_gram(Ktr)
    inv_d = 1.0 / (N * (mu + lam))
    Vt_y = V.T @ y
    if not intercept:
        return V @ (inv_d * Vt_y), 0.0
    Vt_1 = V.T @ np.ones(N)
    b = float(np.sum(Vt_1 * inv_d * Vt_y) / np.sum(Vt_1 * inv_d * Vt_1))
    a = V @ (inv_d * (Vt_y - b * Vt_1))
    return a, b

def evaluate(Ktr, Kid, Ko, y, yid, yo, lam=LAM, kind="tik", k=None, intercept=False, eig=None):
    mu, V = eig if eig is not None else eig_gram(Ktr)
    if intercept:
        assert kind == "tik"
        a, b = krr_fit(Ktr, y, lam=lam, intercept=True, eig=(mu, V))
    else:
        a = spectral_alpha(mu, V, y, lam, kind, k)
        b = 0.0
    return dict(
        train=float(np.mean((y - (b + Ktr @ a)) ** 2)),
        id=float(np.mean((yid - (b + Kid @ a)) ** 2)),
        ood=float(np.mean((yo - (b + Ko @ a)) ** 2)),
        rkhs=float(np.sqrt(max(float(a @ Ktr @ a), 0.0))),
        intercept=float(b),
        rms_id=float(np.sqrt(np.mean(Kid ** 2))),
        rms_ood=float(np.sqrt(np.mean(Ko ** 2))),
        max_id=float(np.mean(Kid.max(1))),
        max_ood=float(np.mean(Ko.max(1))),
    )

def cv_choose(Z, y, grid_vals, kfun, lam_grid=(LAM,), intercept=False, folds=5):
    """Fast 1D or 2D K-fold CV via per-fold eigendecomposition + Schur complement."""
    N = len(y)
    fold = N // folds
    best, best_pair = 1e18, None
    for bw in grid_vals:
        Kfull = kfun(Z, Z, bw)
        fold_errs = np.zeros(len(lam_grid))
        for k in range(folds):
            va = np.arange(k * fold, (k + 1) * fold)
            tr = np.setdiff1d(np.arange(N), va)
            Ktr = Kfull[np.ix_(tr, tr)]
            Kva = Kfull[np.ix_(va, tr)]
            ytr, yva = y[tr], y[va]
            ntr = len(tr)
            ev, V = np.linalg.eigh(Ktr)
            ev = np.clip(ev, 0.0, None)
            Vt_y = V.T @ ytr
            Kva_V = Kva @ V
            Vt_1 = V.T @ np.ones(ntr) if intercept else None
            for li, lam in enumerate(lam_grid):
                inv_d = 1.0 / (ev + ntr * lam)
                if not intercept:
                    p = Kva_V @ (inv_d * Vt_y)
                else:
                    b = float(np.sum(Vt_1 * inv_d * Vt_y) / np.sum(Vt_1 * inv_d * Vt_1))
                    p = b + Kva_V @ (inv_d * (Vt_y - b * Vt_1))
                fold_errs[li] += float(np.mean((yva - p) ** 2))
        fold_errs /= folds
        li_best = int(np.argmin(fold_errs))
        if fold_errs[li_best] < best:
            best = float(fold_errs[li_best])
            best_pair = (bw, lam_grid[li_best])
    return best_pair

def fit_xgb(Xtr, ytr, Xid, Xood, seed):
    if HAS_XGB:
        m = XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=42 + seed, verbosity=0,
        )
    else:
        m = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.05, random_state=42 + seed
        )
    m.fit(Xtr, ytr)
    return dict(
        train=float(np.mean((ytr - m.predict(Xtr)) ** 2)),
        id=float(np.mean((y_id_glob - m.predict(Xid)) ** 2)),
        ood=float(np.mean((y_ood_glob - m.predict(Xood)) ** 2)),
    )

def seed_data(s):
    g = lambda k: S[k][s]
    return dict(
        X=g("X_train"), y=g("y_train"), Xi=g("X_id"), yi=g("y_id"), Xo=g("X_ood"), yo=g("y_ood"),
        Sg=g("Sigma_train_plugin"), Sgi=g("Sigma_id_plugin"), Sgo=g("Sigma_ood_plugin"),
        So=g("Sigma_train_oracle"), Soi=g("Sigma_id_oracle"), Soo=g("Sigma_ood_oracle"),
    )

def qk_models(d, a, b, full=True):
    out = {}
    def qk(Xtr, Xi, Xo, c=1.0):
        St = states(c * Xtr, a, b)
        return kern(St, St), kern(states(c * Xi, a, b), St), kern(states(c * Xo, a, b), St)

    Ktr, Kid, Ko = qk(d["X"], d["Xi"], d["Xo"])
    eig = eig_gram(Ktr)
    out["Static QKRR"] = evaluate(Ktr, Kid, Ko, d["y"], d["yi"], d["yo"], eig=eig)
    out["Static QKRR (intercept)"] = evaluate(Ktr, Kid, Ko, d["y"], d["yi"], d["yo"], intercept=True, eig=eig)
    for k in (60, 10, 4):
        out[f"TT k={k}"] = evaluate(Ktr, Kid, Ko, d["y"], d["yi"], d["yo"], kind="tt", k=k, eig=eig)
    out["DSD"] = evaluate(Ktr, Kid, Ko, d["y"], d["yi"], d["yo"], kind="dsd", eig=eig)

    Z = lambda X, Sg: X / (Sg + 1e-12)
    Zt, Zi, Zo = Z(d["X"], d["Sg"]), Z(d["Xi"], d["Sgi"]), Z(d["Xo"], d["Sgo"])
    Ktr2, Kid2, Ko2 = qk(Zt, Zi, Zo)
    eig2 = eig_gram(Ktr2)
    out["Adaptive QKRR (plug-in)"] = evaluate(Ktr2, Kid2, Ko2, d["y"], d["yi"], d["yo"], eig=eig2)
    out["Adaptive QKRR (plug-in, intercept)"] = evaluate(Ktr2, Kid2, Ko2, d["y"], d["yi"], d["yo"], intercept=True, eig=eig2)

    Ktr3, Kid3, Ko3 = qk(Z(d["X"], d["So"]), Z(d["Xi"], d["Soi"]), Z(d["Xo"], d["Soo"]))
    eig3 = eig_gram(Ktr3)
    out["Adaptive QKRR (oracle)"] = evaluate(Ktr3, Kid3, Ko3, d["y"], d["yi"], d["yo"], eig=eig3)
    out["Adaptive QKRR (oracle, intercept)"] = evaluate(Ktr3, Kid3, Ko3, d["y"], d["yi"], d["yo"], intercept=True, eig=eig3)

    if full:
        kf = lambda A_, B_, c: kern(states(c * A_, a, b), states(c * B_, a, b))
        # 1D CV (fixed lambda=1e-3, uncentered)
        c_cv, _ = cv_choose(d["X"], d["y"], C_GRID, kf, lam_grid=(LAM,), intercept=False)
        K1, K2, K3 = qk(d["X"], d["Xi"], d["Xo"], c_cv)
        out["Static QKRR (CV bandwidth)"] = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"])
        out["Static QKRR (CV bandwidth)"]["c"] = c_cv

        # Oracle static bandwidth (fixed lambda=1e-3, uncentered)
        best = None
        for c in C_GRID:
            K1, K2, K3 = qk(d["X"], d["Xi"], d["Xo"], c)
            m = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"])
            m["c"] = c
            if best is None or m["ood"] < best["ood"]:
                best = m
        out["Static QKRR (oracle bandwidth)"] = best

        c_cv2, _ = cv_choose(Zt, d["y"], C_GRID, kf, lam_grid=(LAM,), intercept=False)
        K1, K2, K3 = qk(Zt, Zi, Zo, c_cv2)
        out["Adaptive QKRR (plug-in, CV bandwidth)"] = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"])
        out["Adaptive QKRR (plug-in, CV bandwidth)"]["c"] = c_cv2

        # Joint 2D CV (c, lambda)
        c_s2d, l_s2d = cv_choose(d["X"], d["y"], C_GRID, kf, lam_grid=L_GRID, intercept=True)
        K1, K2, K3 = qk(d["X"], d["Xi"], d["Xo"], c_s2d)
        out["Static QKRR (2D CV, intercept)"] = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"], lam=l_s2d, intercept=True)
        out["Static QKRR (2D CV, intercept)"]["c"] = c_s2d
        out["Static QKRR (2D CV, intercept)"]["lam_cv"] = l_s2d

        c_a2d, l_a2d = cv_choose(Zt, d["y"], C_GRID, kf, lam_grid=L_GRID, intercept=False)
        K1, K2, K3 = qk(Zt, Zi, Zo, c_a2d)
        out["Adaptive QKRR (plug-in, 2D CV)"] = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"], lam=l_a2d, intercept=False)
        out["Adaptive QKRR (plug-in, 2D CV)"]["c"] = c_a2d
        out["Adaptive QKRR (plug-in, 2D CV)"]["lam_cv"] = l_a2d

        c_a2di, l_a2di = cv_choose(Zt, d["y"], C_GRID, kf, lam_grid=L_GRID, intercept=True)
        K1, K2, K3 = qk(Zt, Zi, Zo, c_a2di)
        out["Adaptive QKRR (plug-in, 2D CV, intercept)"] = evaluate(K1, K2, K3, d["y"], d["yi"], d["yo"], lam=l_a2di, intercept=True)
        out["Adaptive QKRR (plug-in, 2D CV, intercept)"]["c"] = c_a2di
        out["Adaptive QKRR (plug-in, 2D CV, intercept)"]["lam_cv"] = l_a2di
    return out

def classical_models(d, seed):
    out = {}
    ev = lambda Ktr, Kid, Ko, lam=LAM, ic=False: evaluate(Ktr, Kid, Ko, d["y"], d["yi"], d["yo"], lam=lam, intercept=ic)
    Zt = d["X"] / (d["Sg"] + 1e-12)
    Zi = d["Xi"] / (d["Sgi"] + 1e-12)
    Zo = d["Xo"] / (d["Sgo"] + 1e-12)

    # RBF
    Kr_tr, Kr_id, Kr_oo = rbf(d["X"], d["X"]), rbf(d["Xi"], d["X"]), rbf(d["Xo"], d["X"])
    out["RBF (raw)"] = ev(Kr_tr, Kr_id, Kr_oo, LAM, False)
    out["RBF (raw, intercept)"] = ev(Kr_tr, Kr_id, Kr_oo, LAM, True)

    Ks_tr, Ks_id, Ks_oo = rbf(Zt, Zt), rbf(Zi, Zt), rbf(Zo, Zt)
    out["RBF (standardized)"] = ev(Ks_tr, Ks_id, Ks_oo, LAM, False)
    out["RBF (standardized, intercept)"] = ev(Ks_tr, Ks_id, Ks_oo, LAM, True)

    g_cv, _ = cv_choose(Zt, d["y"], G_GRID, lambda A_, B_, g: rbf(A_, B_, g), lam_grid=(LAM,), intercept=False)
    out["RBF (standardized, CV gamma)"] = ev(rbf(Zt, Zt, g_cv), rbf(Zi, Zt, g_cv), rbf(Zo, Zt, g_cv), LAM, False)
    out["RBF (standardized, CV gamma)"]["c"] = g_cv

    g_2d, l_2d = cv_choose(Zt, d["y"], G_GRID, lambda A_, B_, g: rbf(A_, B_, g), lam_grid=L_GRID, intercept=False)
    out["RBF (standardized, 2D CV)"] = ev(rbf(Zt, Zt, g_2d), rbf(Zi, Zt, g_2d), rbf(Zo, Zt, g_2d), l_2d, False)
    out["RBF (standardized, 2D CV)"]["c"] = g_2d
    out["RBF (standardized, 2D CV)"]["lam_cv"] = l_2d

    g_2di, l_2di = cv_choose(Zt, d["y"], G_GRID, lambda A_, B_, g: rbf(A_, B_, g), lam_grid=L_GRID, intercept=True)
    out["RBF (standardized, 2D CV, intercept)"] = ev(rbf(Zt, Zt, g_2di), rbf(Zi, Zt, g_2di), rbf(Zo, Zt, g_2di), l_2di, True)
    out["RBF (standardized, 2D CV, intercept)"]["c"] = g_2di
    out["RBF (standardized, 2D CV, intercept)"]["lam_cv"] = l_2di

    # Classical periodic RFF kernel (D = 256)
    n_dim = d["X"].shape[1]
    W_base = np.random.default_rng(7000 + seed).standard_normal((RFF_D, n_dim))
    W_def = np.sqrt(2.0 / n_dim) * W_base
    Kf_r = (rff_kern(d["X"], d["X"], W_def), rff_kern(d["Xi"], d["X"], W_def), rff_kern(d["Xo"], d["X"], W_def))
    out["RFF (raw)"] = ev(*Kf_r, LAM, False)
    out["RFF (raw, intercept)"] = ev(*Kf_r, LAM, True)

    Kf_s = (rff_kern(Zt, Zt, W_def), rff_kern(Zi, Zt, W_def), rff_kern(Zo, Zt, W_def))
    out["RFF (standardized)"] = ev(*Kf_s, LAM, False)
    out["RFF (standardized, intercept)"] = ev(*Kf_s, LAM, True)

    gf_2di, lf_2di = cv_choose(
        Zt, d["y"], G_GRID,
        lambda A_, B_, g: rff_kern(A_, B_, np.sqrt(2.0 * g) * W_base),
        lam_grid=L_GRID, intercept=True,
    )
    W_opt = np.sqrt(2.0 * gf_2di) * W_base
    out["RFF (standardized, 2D CV, intercept)"] = ev(
        rff_kern(Zt, Zt, W_opt), rff_kern(Zi, Zt, W_opt), rff_kern(Zo, Zt, W_opt), lf_2di, True
    )
    out["RFF (standardized, 2D CV, intercept)"]["c"] = gf_2di
    out["RFF (standardized, 2D CV, intercept)"]["lam_cv"] = lf_2di

    # Linear Ridge, Zero, Mean
    rg = Ridge(alpha=1.0).fit(Zt, d["y"])
    out["Ridge (standardized)"] = dict(
        train=float(np.mean((d["y"] - rg.predict(Zt)) ** 2)),
        id=float(np.mean((d["yi"] - rg.predict(Zi)) ** 2)),
        ood=float(np.mean((d["yo"] - rg.predict(Zo)) ** 2)),
    )
    out["Zero predictor"] = dict(
        train=float(np.mean(d["y"] ** 2)),
        id=float(np.mean(d["yi"] ** 2)),
        ood=float(np.mean(d["yo"] ** 2)),
    )
    mu = d["y"].mean()
    out["Mean predictor"] = dict(
        train=float(np.mean((d["y"] - mu) ** 2)),
        id=float(np.mean((d["yi"] - mu) ** 2)),
        ood=float(np.mean((d["yo"] - mu) ** 2)),
    )

    # Native 40-seed XGBoost
    global y_id_glob, y_ood_glob
    y_id_glob, y_ood_glob = d["yi"], d["yo"]
    out["XGBoost (raw)"] = fit_xgb(d["X"], d["y"], d["Xi"], d["Xo"], seed)
    out["XGBoost (standardized)"] = fit_xgb(Zt, d["y"], Zi, Zo, seed)
    return out

# ================================================================== Main benchmark
nseed = S["X_train"].shape[0]
R["n_seeds"] = int(nseed)
R["N_train"] = int(S["X_train"].shape[1])
R["N_id"] = int(S["X_id"].shape[1])
R["N_ood"] = int(S["X_ood"].shape[1])
R["sigma_test"] = float(S["sigma_test"][0])
R["sigma_train"] = float(S["sigma_train"][0])

rows = []
for s in range(nseed):
    d = seed_data(s)
    res = {**qk_models(d, ALPHA, BETA, full=True), **classical_models(d, s)}
    for name, m in res.items():
        rows.append(dict(model=name, seed=s, **m))
    print(f"seed {s + 1}/{nseed} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/benchmark_raw_alpha{ALPHA}_beta{BETA}.csv", index=False)

def ms(model, col):
    v = df[df.model == model].sort_values("seed")[col].values
    return float(np.mean(v)), float(np.std(v, ddof=1))

def paired(m1, m2, col="ood"):
    a_ = df[df.model == m1].sort_values("seed")[col].values
    b_ = df[df.model == m2].sort_values("seed")[col].values
    dlt = a_ - b_
    mean, sd = float(dlt.mean()), float(dlt.std(ddof=1))
    t975 = float(_st.t.ppf(0.975, len(dlt) - 1))
    h = t975 * sd / np.sqrt(len(dlt))
    tstat = mean / (sd / np.sqrt(len(dlt))) if sd > 0 else 0.0
    pval = float(2 * _st.t.sf(abs(tstat), len(dlt) - 1))
    return dict(mean=mean, lo=float(mean - h), hi=float(mean + h), wins=int(np.sum(dlt < 0)), n=int(len(dlt)), p=pval)

R["summary"] = {
    m: {c: ms(m, c) for c in ("train", "id", "ood") if c in df.columns and df[df.model == m][c].notna().all()}
    for m in df.model.unique()
}
for m in df.model.unique():
    for c in ("rkhs", "intercept", "rms_id", "rms_ood", "max_id", "max_ood", "c", "lam_cv"):
        if c in df.columns and df[df.model == m][c].notna().all():
            R["summary"][m][c] = ms(m, c) if c not in ("c", "lam_cv") else sorted(df[df.model == m][c].tolist())

PAIRS = {
    "adaptive_vs_static_ood": ("Adaptive QKRR (plug-in)", "Static QKRR", "ood"),
    "adaptive_vs_static_id": ("Adaptive QKRR (plug-in)", "Static QKRR", "id"),
    "static_int_vs_static_ood": ("Static QKRR (intercept)", "Static QKRR", "ood"),
    "static_int_vs_mean_ood": ("Static QKRR (intercept)", "Mean predictor", "ood"),
    "adaptive_int_vs_static_int_ood": ("Adaptive QKRR (plug-in, intercept)", "Static QKRR (intercept)", "ood"),
    "adaptive_int_vs_static_int_id": ("Adaptive QKRR (plug-in, intercept)", "Static QKRR (intercept)", "id"),
    "plugin_vs_oracle_sigma_ood": ("Adaptive QKRR (plug-in)", "Adaptive QKRR (oracle)", "ood"),
    "tt60_vs_static_ood": ("TT k=60", "Static QKRR", "ood"),
    "tt10_vs_static_ood": ("TT k=10", "Static QKRR", "ood"),
    "tt4_vs_static_ood": ("TT k=4", "Static QKRR", "ood"),
    "dsd_vs_static_ood": ("DSD", "Static QKRR", "ood"),
    "cvbw_vs_static_ood": ("Static QKRR (CV bandwidth)", "Static QKRR", "ood"),
    "oraclebw_vs_static_ood": ("Static QKRR (oracle bandwidth)", "Static QKRR", "ood"),
    "adaptive_vs_oraclebw_ood": ("Adaptive QKRR (plug-in)", "Static QKRR (oracle bandwidth)", "ood"),
    "rbfstd_vs_adaptive_ood": ("RBF (standardized)", "Adaptive QKRR (plug-in)", "ood"),
    "rbfstdcv_vs_adaptivecv_ood": ("RBF (standardized, CV gamma)", "Adaptive QKRR (plug-in, CV bandwidth)", "ood"),
    "rbf2d_vs_adaptive2d_ood": ("RBF (standardized, 2D CV)", "Adaptive QKRR (plug-in, 2D CV)", "ood"),
    "rbf2di_vs_adaptive2di_ood": ("RBF (standardized, 2D CV, intercept)", "Adaptive QKRR (plug-in, 2D CV, intercept)", "ood"),
    "rff2di_vs_adaptive2di_ood": ("RFF (standardized, 2D CV, intercept)", "Adaptive QKRR (plug-in, 2D CV, intercept)", "ood"),
    "xgbstd_vs_adaptive_ood": ("XGBoost (standardized)", "Adaptive QKRR (plug-in)", "ood"),
    "xgbstd_vs_adaptive2di_ood": ("XGBoost (standardized)", "Adaptive QKRR (plug-in, 2D CV, intercept)", "ood"),
}
R["paired"] = {k: paired(*v) for k, v in PAIRS.items()}
R["static_ood_over_id"] = R["summary"]["Static QKRR"]["ood"][0] / R["summary"]["Static QKRR"]["id"][0]
R["plugin_log_err_sd"] = float(np.std(np.log(S["Sigma_ood_plugin"] / S["Sigma_ood_oracle"])))
R["plugin_log_err_mean"] = float(np.mean(np.log(S["Sigma_ood_plugin"] / S["Sigma_ood_oracle"])))

if os.environ.get("QK_MAIN_ONLY"):
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
    print("DONE (main only)")
    sys.exit(0)

# ================================================================== Robustness (alpha=0.5, beta=0.25)
rows_r = []
for s in range(nseed):
    d = seed_data(s)
    for name, m in qk_models(d, ALPHA_R, BETA_R, full=False).items():
        rows_r.append(dict(model=name, seed=s, **m))
dfr = pd.DataFrame(rows_r)
dfr.to_csv(f"{OUT}/benchmark_raw_alpha{ALPHA_R}_beta{BETA_R}.csv", index=False)
R["robust"] = {
    m: {c: (float(dfr[dfr.model == m][c].mean()), float(dfr[dfr.model == m][c].std(ddof=1))) for c in ("id", "ood")}
    for m in dfr.model.unique()
}

def pr_df(df1, m1, df2, m2):
    a_ = df1[df1.model == m1].sort_values("seed")["ood"].values
    b_ = df2[df2.model == m2].sort_values("seed")["ood"].values
    dl = a_ - b_
    t975 = float(_st.t.ppf(0.975, len(dl) - 1))
    h = t975 * dl.std(ddof=1) / np.sqrt(len(dl))
    return dict(mean=float(dl.mean()), lo=float(dl.mean() - h), hi=float(dl.mean() + h), wins=int(np.sum(dl < 0)), n=int(len(dl)))

R["robust_paired_adaptive_vs_static"] = pr_df(dfr, "Adaptive QKRR (plug-in)", dfr, "Static QKRR")
R["robust_paired_adaptive_vs_rbfstd"] = pr_df(dfr, "Adaptive QKRR (plug-in)", df, "RBF (standardized)")
R["robust_paired_oracle_vs_rbfstd"] = pr_df(dfr, "Adaptive QKRR (oracle)", df, "RBF (standardized)")

# ================================================================== Lambda sweep
lam_rows = []
for lam in (1e-1, 1e-2, 1e-3, 1e-4):
    for s in range(nseed):
        d = seed_data(s)
        Z = lambda X, Sg: X / (Sg + 1e-12)
        St = states(d["X"], ALPHA, BETA); K = kern(St, St)
        a1 = evaluate(K, kern(states(d["Xi"], ALPHA, BETA), St), kern(states(d["Xo"], ALPHA, BETA), St), d["y"], d["yi"], d["yo"], lam=lam)
        St = states(Z(d["X"], d["Sg"]), ALPHA, BETA); K = kern(St, St)
        a2 = evaluate(K, kern(states(Z(d["Xi"], d["Sgi"]), ALPHA, BETA), St), kern(states(Z(d["Xo"], d["Sgo"]), ALPHA, BETA), St), d["y"], d["yi"], d["yo"], lam=lam)
        lam_rows.append(dict(lam=lam, seed=s, s_id=a1["id"], s_ood=a1["ood"], a_id=a2["id"], a_ood=a2["ood"]))
dl_ = pd.DataFrame(lam_rows)
R["lambda_sweep"] = {
    f"{lam:g}": {c: (float(dl_[dl_.lam == lam][c].mean()), float(dl_[dl_.lam == lam][c].std(ddof=1))) for c in ("s_id", "s_ood", "a_id", "a_ood")}
    for lam in sorted(dl_.lam.unique())
}

# ================================================================== Moment sweeps
rng = np.random.default_rng(42)
Q0 = lambda n: 0.5 * ((1 + 2 ** 0.5) * (2 + 2 * 2 ** 0.5) ** n + (1 - 2 ** 0.5) * (2 - 2 * 2 ** 0.5) ** n)
R["Q0_n8"] = int(round(Q0(8)))
R["Q0_n8_ratio"] = Q0(8) / 16 ** 8

def mc(n, sig, a, b, Ntr=100, M=2000):
    Xtr = rng.normal(size=(Ntr, n)); St = states(Xtr, a, b)
    X = rng.normal(size=(M, n)) * sig
    K = kern(states(X, a, b), St)
    m1, m2 = K.mean(1), (K ** 2).mean(1)
    return float(m1.mean()), float(m1.std(ddof=1) / np.sqrt(M)), float(m2.mean()), float(m2.std(ddof=1) / np.sqrt(M))

n = 8
r_grid = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0]
nu = np.linspace(0.80, 1.35, n)
pa = {"r": r_grid, "m1": [], "m2": [], "m2_aniso": [], "m2_sep": []}
for r in r_grid:
    pa["m1"].append(mc(n, r, ALPHA_R, BETA_R)[:2])
    pa["m2"].append(mc(n, r, ALPHA_R, BETA_R)[2:])
    pa["m2_aniso"].append(mc(n, r * nu, ALPHA_R, BETA_R)[2:])
    pa["m2_sep"].append(mc(n, r, ALPHA_R, 0.0)[2:])
R["panel_a"] = pa

n_list = list(range(2, 11)); SIGB = 10.0
pb = {"n": n_list, "ent": [], "sep": [], "lim_ent": [Q0(k) / 16 ** k for k in n_list], "lim_sep": [(3 / 8) ** k for k in n_list]}
for k in n_list:
    pb["ent"].append(mc(k, SIGB, ALPHA_R, BETA_R, Ntr=60, M=1500)[2:])
    pb["sep"].append(mc(k, SIGB, ALPHA_R, 0.0, Ntr=60, M=1500)[2:])
R["panel_b"] = pb

# Panel c: exact finite-scale second moment at n=3 (Lemma 3.1)
n3 = 3
Gg, _ = _grid(n3)
def Amat(z, w):
    A_ = np.zeros((n3, n3))
    for j in range(n3 - 1):
        A_[j, j + 1] = A_[j + 1, j] = 0.5 * (z[j] * z[j + 1] - w[j] * w[j + 1])
    return A_
x0 = np.random.default_rng(7).normal(size=n3)
us, evs, Vs, phs = [], [], [], []
for a_, b_, c_, d_ in itertools.product(range(8), repeat=4):
    z, w, p, q = Gg[a_], Gg[b_], Gg[c_], Gg[d_]
    A_ = Amat(z, w) + Amat(p, q); u = ALPHA_R * (z - w + p - q)
    e, V = np.linalg.eigh(A_)
    us.append(u); evs.append(e); Vs.append(V); phs.append(u @ x0 + BETA_R * x0 @ A_ @ x0)
us, evs, Vs, phs = map(np.array, (us, evs, Vs, phs))
Vtu = np.einsum("kji,kj->ki", Vs, us)

def exact_m2(sig):
    lam = 1 + 2j * BETA_R * sig ** 2 * evs
    val = np.prod(lam ** -0.5, axis=1) * np.exp(-0.5 * np.sum((sig * Vtu) ** 2 / lam, axis=1)) * np.exp(1j * phs)
    return float(val.sum().real / 16 ** n3)

sig_grid = [0.5, 0.75, 1.0, 1.5, 2.2, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0]
S0 = states(x0[None, :], ALPHA_R, BETA_R)
pc = {"sigma": sig_grid, "exact": [exact_m2(s_) for s_ in sig_grid], "mc": [], "limit": Q0(n3) / 16 ** n3}
for s_ in sig_grid:
    K = kern(states(rng.normal(size=(200000, n3)) * s_, ALPHA_R, BETA_R), S0)[:, 0]
    pc["mc"].append((float((K ** 2).mean()), float((K ** 2).std(ddof=1) / np.sqrt(len(K)))))
R["panel_c"] = pc
R["panel_c_max_abs_dev_in_se"] = float(max(abs(e - m[0]) / m[1] for e, m in zip(pc["exact"], pc["mc"])))

# ================================================================== Figures (all bugs fixed)
OI = dict(blue="#0072B2", verm="#D55E00", green="#009E73", purple="#CC79A7", orange="#E69F00", sky="#56B4E9", grey="#555555")
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
a_ = ax[0]
for key, lab, col, mk in (("m2", r"$\beta=0.25$, isotropic", OI["verm"], "s"), ("m2_aniso", r"$\beta=0.25$, anisotropic", OI["purple"], "d"), ("m2_sep", r"$\beta=0$ (separable)", OI["green"], "^")):
    v = np.array(pa[key])
    a_.errorbar(r_grid, v[:, 0], yerr=v[:, 1], fmt=mk + "-", ms=4, lw=1.2, color=col, label=r"$\widehat{\mathbb{E}}[K^2]$, " + lab, capsize=2)
a_.axhline(Q0(8) / 16 ** 8, color=OI["verm"], ls="--", lw=1)
a_.axhline((3 / 8) ** 8, color=OI["green"], ls=":", lw=1.2)
v = np.array(pa["m1"])
a_.errorbar(r_grid, v[:, 0], yerr=v[:, 1], fmt="o-", ms=4, lw=1.2, color=OI["blue"], label=r"$\widehat{\mathbb{E}}[K]$, $\beta=0.25$", capsize=2)
a_.axhline(2.0 ** -8, color=OI["blue"], ls="--", lw=1)
a_.set_yscale("log"); a_.set_xscale("log"); a_.set_xlabel(r"scale ratio $r=\tilde\sigma/\sigma$ ($n=8$)"); a_.set_ylabel("kernel moment")
a_.set_title("(a) scale sweep, $n=8$", fontsize=8); a_.legend(fontsize=5.3, loc="upper right", frameon=False)

a_ = ax[1]
for key, lab, col, mk, lim in (("ent", r"$\beta=0.25$", OI["verm"], "s", "lim_ent"), ("sep", r"$\beta=0$", OI["green"], "^", "lim_sep")):
    v = np.array(pb[key])
    a_.errorbar(n_list, v[:, 0], yerr=v[:, 1], fmt=mk, ms=5, color=col, label=r"MC $\widehat{\mathbb{E}}[K^2]$, " + lab, capsize=2)
    a_.plot(n_list, pb[lim], "-", color=col, lw=1.2)
a_.text(0.03, 0.04, r"solid: limits $|\mathcal{Q}_0|/16^n,\,(3/8)^n$", transform=a_.transAxes, fontsize=5.2)
a_.set_yscale("log"); a_.set_xlabel(r"qubits $n$ ($\tilde\sigma=10$)"); a_.set_title("(b) dimension sweep", fontsize=8); a_.legend(fontsize=5.5, frameon=False, loc="upper right")

a_ = ax[2]
a_.plot(sig_grid, pc["exact"], "-", color=OI["verm"], lw=1.4, label="exact finite-scale (Lemma 3.1)")
mcv = np.array(pc["mc"])
a_.errorbar(sig_grid, mcv[:, 0], yerr=mcv[:, 1], fmt="o", ms=4, color=OI["blue"], label="Monte Carlo", capsize=2)
a_.axhline(pc["limit"], color=OI["grey"], ls="--", lw=1, label=r"limit $|\mathcal{Q}_0|/16^3$")
a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel(r"scale $\tilde\sigma$ ($n=3$)"); a_.set_title("(c) exact vs. Monte Carlo, $n=3$", fontsize=8); a_.legend(fontsize=5.5, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_moments.png", dpi=300); plt.close()

show = [
    ("Static QKRR", "Static QKRR"),
    ("Static QKRR (intercept)", "Static QKRR (intercept)"),
    ("TT k=4", "TT, k=4"),
    ("Static QKRR (oracle bandwidth)", "Static QKRR (oracle bw)"),
    ("Adaptive QKRR (plug-in)", "Adaptive QKRR (plug-in)"),
    ("Adaptive QKRR (plug-in, 2D CV, intercept)", "Adaptive QKRR (2D CV, int.)"),
    ("RBF (raw)", "RBF (raw)"),
    ("RBF (standardized, 2D CV, intercept)", "RBF (std., 2D CV, int.)"),
    ("RFF (raw, intercept)", "RFF (raw, int.)"),
    ("RFF (standardized, 2D CV, intercept)", "RFF (std., 2D CV, int.)"),
    ("XGBoost (standardized)", f"{'XGBoost' if HAS_XGB else 'HGBT'} (standardized)"),
]
fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(show) + 0.8))
yy = np.arange(len(show))[::-1]
for i, (m, lab) in enumerate(show):
    mi, si = R["summary"][m]["id"]; mo, so = R["summary"][m]["ood"]
    ax.barh(yy[i] + 0.19, mi, 0.36, xerr=si, color=OI["blue"], label="in-distribution" if i == 0 else None, capsize=2)
    ax.barh(yy[i] - 0.19, mo, 0.36, xerr=so, color=OI["verm"], label=r"OOD ($r=2.2$)" if i == 0 else None, capsize=2)
ax.axvline(R["summary"]["Mean predictor"]["ood"][0], color=OI["grey"], ls="--", lw=1)
ax.text(R["summary"]["Mean predictor"]["ood"][0] + 0.004, yy[0] + 0.45, "mean predictor (OOD)", fontsize=7, color=OI["grey"])
ax.set_yticks(yy); ax.set_yticklabels([lab for _, lab in show], fontsize=8)
ax.set_xlabel(f"test MSE (mean $\\pm$ s.d. over {nseed} seeds)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_benchmark.png", dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(4.0, 2.9)); lams = sorted(dl_.lam.unique())
for key, lab, col, ls in (("s_ood", "Static QKRR, OOD", OI["verm"], "-"), ("a_ood", "Adaptive QKRR (plug-in), OOD", OI["blue"], "-"), ("s_id", "Static QKRR, ID", OI["verm"], "--"), ("a_id", "Adaptive QKRR (plug-in), ID", OI["blue"], "--")):
    mu_ = np.array([dl_[dl_.lam == l][key].mean() for l in lams])
    sd_ = np.array([dl_[dl_.lam == l][key].std(ddof=1) for l in lams])
    ax.plot(lams, mu_, ls, color=col, marker="o", ms=4, label=lab)
    ax.fill_between(lams, mu_ - sd_, mu_ + sd_, color=col, alpha=0.12)
ax.set_xscale("log"); ax.set_xlabel(r"regularization $\lambda$"); ax.set_ylabel("test MSE"); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_lambda.png", dpi=300); plt.close()

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
print("DONE")