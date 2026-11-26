"""Exact bias-variance decomposition for Setting 2 (well-specified RKHS target)
on an independent common 5,000-point standard Gaussian test sample across the 40 training seeds.
Usage: python3 check_bias_variance_s2.py <rkhs_npz> <out.json>"""
import sys, json
from pathlib import Path
import numpy as np
from common_qk import states, kern, g0_rkhs, krr_alpha

NPZ, OUTJ = sys.argv[1], sys.argv[2]
S = np.load(NPZ, allow_pickle=True)
ns, n = S["X_train"].shape[0], S["X_train"].shape[2]
noise_sd = 0.05

rng = np.random.default_rng(4242)
X_test = rng.standard_normal((5000, n))
f_true = g0_rkhs(X_test)
St_test = states(X_test)

lams = [1e-9, 1e-3]
out = {"n_seeds": int(ns), "n_test": int(len(X_test)), "noise_var": noise_sd ** 2, "results": {}}

for lam in lams:
    preds = np.zeros((ns, len(X_test)))
    for s in range(ns):
        X_tr, y_tr = S["X_train"][s], S["y_train"][s]
        St_tr = states(X_tr)
        K_tr = kern(St_tr, St_tr)
        K_te = kern(St_test, St_tr)
        preds[s] = K_te @ krr_alpha(K_tr, y_tr, lam)
    mean_pred = preds.mean(axis=0)
    bias2 = float(np.mean((mean_pred - f_true) ** 2))
    var = float(np.mean(np.var(preds, axis=0, ddof=0)))
    mse_noiseless = float(np.mean((preds - f_true[None, :]) ** 2))
    out["results"][f"{lam:g}"] = {
        "bias2": bias2,
        "var": var,
        "mse_noiseless": mse_noiseless,
        "mse_noisy": mse_noiseless + noise_sd ** 2,
        "bias_share_noiseless": bias2 / mse_noiseless,
    }

out_p = Path(OUTJ)
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
