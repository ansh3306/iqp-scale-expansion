"""Normalised deviation |E fhat^2(sigma) - a^T Ginf a| / a^T Ginf a versus test scale, for lambda in {1e-4,1e-3,1e-2}; first 10 seeds, misspecified target, n=8.
Usage: python3 scale_lambda.py <npz> <out.json>"""
import sys, json
import numpy as np
from common_qk import *
S = np.load(sys.argv[1], allow_pickle=True); grid = [2.2, 3.0, 5.0, 10.0, 20.0, 40.0, 100.0]; lams = [1e-4, 1e-3, 1e-2]; ns = 10
rng = np.random.default_rng(31); out = {"grid": grid, "lams": lams, "dev": {}, "asym": {}, "energy": {}}
dev = {l: np.zeros((ns, len(grid))) for l in lams}; asy = {l: np.zeros(ns) for l in lams}; en = {l: np.zeros((ns, len(grid))) for l in lams}
for s in range(ns):
    X, y = S["X_train"][s], S["y_train"][s]; St = states(X); K = kern(St, St); Gi = Ginf(X)
    Zs = {sg: states(sg * rng.standard_normal((6000, n))) for sg in grid}
    for l in lams:
        al = krr_alpha(K, y, l); asy[l][s] = al @ Gi @ al
        for k, sg in enumerate(grid):
            en[l][s, k] = np.mean((kern(Zs[sg], St) @ al) ** 2); dev[l][s, k] = abs(en[l][s, k] - asy[l][s]) / asy[l][s]
    print("seed", s, flush=True)
for l in lams:
    out["dev"][str(l)] = dev[l].mean(0).tolist(); out["asym"][str(l)] = float(asy[l].mean()); out["energy"][str(l)] = en[l].mean(0).tolist()
    print(l, "asym", asy[l].mean(), "dev", np.round(dev[l].mean(0), 3))
json.dump(out, open(sys.argv[2], "w"), indent=1)
