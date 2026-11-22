"""Static QKRR in-distribution MSE versus lambda for the well-specified target (Setting 2): even the best lambda leaves ID MSE far above the noise floor 0.0025.
Usage: python3 lambda_best_setting2.py <rkhs_npz> <out.json>"""
import sys, json
import numpy as np
from common_qk import *
S = np.load(sys.argv[1], allow_pickle=True); ns = 10
lams = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]; res = {l: [] for l in lams}
for s in range(ns):
    X, y, Xi, yi = S["X_train"][s], S["y_train"][s], S["X_id"][s], S["y_id"][s]; St = states(X); K = kern(St, St); Kid = kern(states(Xi), St)
    for l in lams: res[l].append(float(np.mean((yi - Kid @ krr_alpha(K, y, l)) ** 2)))
out = {"lams": lams, "id_mse": [float(np.mean(res[l])) for l in lams]}
for l, v in zip(lams, out["id_mse"]): print(f"lambda={l:g}: static QKRR ID MSE {v:.4f}")
out["best"] = float(min(out["id_mse"])); json.dump(out, open(sys.argv[2], "w"), indent=1)
