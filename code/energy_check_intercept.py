"""
Exact asymptotic energy and risk for INTERCEPTED static QKRR (1^T a = 0, c_a = 0):
  lim E(f_hat(X) - f_0(X))^2 = Var(g_0) + (E g_0 - b_hat)^2 + a^T G_perp a.
Usage (from code/):
  python3 energy_check_intercept.py ../data/synthetic_scale_shift_40.npz mis out/energy40_intercept_mis.json
  python3 energy_check_intercept.py ../data/synthetic_scale_shift_rkhs_40.npz rkhs out/energy40_intercept_rkhs.json
"""
import sys, json
import numpy as np
from common_qk import *

NPZ, TARGET, OUTJ = sys.argv[1], sys.argv[2], sys.argv[3]
S = np.load(NPZ, allow_pickle=True)
g0 = {"mis": g0_mis, "rkhs": g0_rkhs}[TARGET]

cperp = mult * (~(lin == 0).all(1))
def Gperp_mat(X):
    Phi = np.exp(1j * (a * X @ lin.T + b * (X[:, :-1] * X[:, 1:]) @ bnd.T))
    return ((Phi * cperp) @ Phi.conj().T).real / 16.0 ** n

def krr_intercept(K, y, lam=LAM):
    N = len(y)
    ev, V = np.linalg.eigh(K); ev = np.clip(ev, 0.0, None)
    inv_d = 1.0 / (ev + N * lam)
    Vt_y, Vt_1 = V.T @ y, V.T @ np.ones(N)
    b_hat = float(np.sum(Vt_1 * inv_d * Vt_y) / np.sum(Vt_1 * inv_d * Vt_1))
    al = V @ (inv_d * (Vt_y - b_hat * Vt_1))
    return al, b_hat

Zbig = np.random.default_rng(11).standard_normal((4_000_000, n))
gv = g0(Zbig); Eg, Vg = float(gv.mean()), float(gv.var()); del Zbig, gv

rng = np.random.default_rng(13)
out = {"target": TARGET, "Eg0": Eg, "Var_g0": Vg, "seeds": []}
for s in range(S["X_train"].shape[0]):
    X, y, Xo = S["X_train"][s], S["y_train"][s], S["X_ood"][s]
    St = states(X); K = kern(St, St)
    al, b_hat = krr_intercept(K, y, LAM)
    assert abs(al.sum()) < 1e-10
    Gp = Gperp_mat(X)
    perp = float(al @ Gp @ al)
    lim_mse = float(Vg + (Eg - b_hat) ** 2 + perp)
    fin_mse_r22 = float(np.mean(((b_hat + kern(states(Xo), St) @ al) - g0(Xo / float(S["sigma_test"][0]))) ** 2))
    row = dict(seed=s, b_hat=b_hat, bias_sq=float((Eg - b_hat) ** 2), perp=perp, limit_mse=lim_mse, finite_r22_risk=fin_mse_r22)
    if s == 0:
        mcm = {}
        for sig in (2.2, 10.0, 40.0, 150.0):
            vm = []
            for _ in range(5):
                Zt = rng.standard_normal((8000, n))
                f = b_hat + kern(states(sig * Zt), St) @ al
                vm.append(np.mean((f - g0(Zt)) ** 2))
            mcm[str(sig)] = (float(np.mean(vm)), float(np.std(vm, ddof=1) / np.sqrt(5)))
        row["mc_mse_seed0"] = mcm
    out["seeds"].append(row)

for k in ("b_hat", "bias_sq", "perp", "limit_mse", "finite_r22_risk"):
    v = np.array([r[k] for r in out["seeds"]])
    out[k + "_mean"] = float(v.mean()); out[k + "_sd"] = float(v.std(ddof=1))

json.dump(out, open(OUTJ, "w"), indent=1)
print({k: v for k, v in out.items() if k != "seeds"})
print("seed 0 MC check:", out["seeds"][0]["mc_mse_seed0"], "vs exact limit:", out["seeds"][0]["limit_mse"])