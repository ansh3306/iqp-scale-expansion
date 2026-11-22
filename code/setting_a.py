"""Setting A (regression function fixed in raw coordinates, f0(x)=g0(x), sigma_train=1): OOD labels y=g0(X_ood)+N(0,0.05^2); training/ID labels identical to Setting B.
Usage: python3 setting_a.py <npz> <out.json>"""
import sys, json
import numpy as np
from scipy import stats
from common_qk import *
S = np.load(sys.argv[1], allow_pickle=True); ns = S["X_train"].shape[0]; sig_t = float(S["sigma_test"][0])
def rbf(A_, B_, gm=1.0 / n):
    d2 = (A_ ** 2).sum(1)[:, None] + (B_ ** 2).sum(1)[None, :] - 2 * A_ @ B_.T; return np.exp(-gm * np.clip(d2, 0, None))
names = ["Zero predictor", "Mean predictor", "Static QKRR", "Adaptive QKRR (oracle sigma)", "RBF (raw)", "RBF (standardized, oracle sigma)"]
oodA = {m: [] for m in names}
for s in range(ns):
    X, y, Xo = S["X_train"][s], S["y_train"][s], S["X_ood"][s]; N = len(y)
    yo = g0_mis(Xo) + np.random.default_rng(3000 + s).normal(0, 0.05, len(Xo))
    St = states(X); K = kern(St, St); al = krr_alpha(K, y)
    pr = {"Static QKRR": kern(states(Xo), St) @ al, "Adaptive QKRR (oracle sigma)": kern(states(Xo / sig_t), St) @ al,
          "RBF (raw)": rbf(Xo, X) @ np.linalg.solve(rbf(X, X) + N * LAM * np.eye(N), y),
          "RBF (standardized, oracle sigma)": rbf(Xo / sig_t, X) @ np.linalg.solve(rbf(X, X) + N * LAM * np.eye(N), y),
          "Zero predictor": np.zeros(len(yo)), "Mean predictor": np.full(len(yo), y.mean())}
    for m in names: oodA[m].append(float(np.mean((yo - pr[m]) ** 2)))
rng = np.random.default_rng(9); Z = rng.standard_normal((2_000_000, n))
delta2 = float(np.mean((g0_mis(Z) - g0_mis(sig_t * Z)) ** 2))       # Delta_target^2 of Proposition 5.2(3)
out = {"n_seeds": ns, "ood_A": {m: (float(np.mean(v)), float(np.std(v, ddof=1))) for m, v in oodA.items()}, "delta_target": float(np.sqrt(delta2)), "Var_g0_at_scale": float(np.var(g0_mis(sig_t * Z)))}
for m in names: print(f"{m:34s} OOD MSE (Setting A) {out['ood_A'][m][0]:.4f} +- {out['ood_A'][m][1]:.4f}")
print("Delta_target =", out["delta_target"], " E g0(sigma z)^2 =", float(np.mean(g0_mis(sig_t * Z) ** 2)), " Var =", out["Var_g0_at_scale"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
