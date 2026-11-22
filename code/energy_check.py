"""Exact asymptotic predictor energy a^T G_inf a (Theorem 4.2), its split G_inf = 4^-n 11^T + G_perp, the exact asymptotic OOD risk
(Theorem 4.3) and the Loewner bound (Proposition 4.5), on the n=8 benchmark fits; Monte Carlo checks at large scale.
Usage: python3 energy_check.py <npz> <target: mis|rkhs> <out.json>"""
import sys, json, itertools
import numpy as np
from collections import Counter
NPZ, TARGET, OUTJ = sys.argv[1], sys.argv[2], sys.argv[3]
S = np.load(NPZ, allow_pickle=True)
n, a, b, lam = 8, 0.9, 0.55, 1e-3
G = np.array(list(itertools.product([1.0, -1.0], repeat=n))); ZZ = G[:, :-1] * G[:, 1:]
def states(X):
    return np.exp(-1j * (a * X @ G.T + b * (X[:, :-1] * X[:, 1:]) @ ZZ.T)) / np.sqrt(2.0 ** n)
def kern(A_, B_):
    ov = A_ @ B_.conj().T; return ov.real ** 2 + ov.imag ** 2
def g0_mis(Z):
    return 0.65 * np.sum(np.cos(2 * a * Z), 1) / np.sqrt(n) + 0.35 * np.sum(np.sin(2 * b * Z[:, :-1] * Z[:, 1:]), 1) / np.sqrt(n - 1)
def g0_rkhs(Z):
    P = np.concatenate([np.zeros((len(Z), 1)), Z, np.zeros((len(Z), 1))], 1)
    return np.sum(np.cos(2 * a * Z + 2 * b * Z * (P[:, :-2] + P[:, 2:])), 1) / np.sqrt(n)
g0 = {"mis": g0_mis, "rkhs": g0_rkhs}[TARGET]
lin = (G[:, None, :] - G[None, :, :]).reshape(-1, n); bnd = (ZZ[:, None, :] - ZZ[None, :, :]).reshape(-1, n - 1)
key = np.concatenate([lin, bnd], 1).astype(np.int8); neg = (-key).astype(np.int8)
cnt = Counter(key[i].tobytes() for i in range(len(key)))
c = np.array([cnt.get(neg[i].tobytes(), 0) for i in range(len(key))], dtype=float)
Q0 = int(c.sum()); assert Q0 == 356608, Q0
cperp = c * (~(lin == 0).all(1))
def Gmat(X, cc):
    Phi = np.exp(1j * (a * X @ lin.T + b * (X[:, :-1] * X[:, 1:]) @ bnd.T))
    return ((Phi * cc) @ Phi.conj().T).real / 16.0 ** n
rng = np.random.default_rng(3)
Zbig = np.random.default_rng(11).standard_normal((4_000_000, n)); gv = g0(Zbig)
Eg, Vg = float(gv.mean()), float(gv.var()); del Zbig, gv
out = {"Q0": Q0, "target": TARGET, "Eg0": Eg, "Var_g0": Vg, "seeds": []}
for s in range(S["X_train"].shape[0]):
    X, y, Xo, yo = S["X_train"][s], S["y_train"][s], S["X_ood"][s], S["y_ood"][s]
    St = states(X); K = kern(St, St); N = len(y)
    al = np.linalg.solve(K + N * lam * np.eye(N), y)
    Gf, Gp = Gmat(X, c), Gmat(X, cperp)
    asym = float(al @ Gf @ al); perp = float(al @ Gp @ al); cc = float(al.sum() / 2.0 ** n)
    assert abs(asym - cc ** 2 - perp) < 1e-9
    M = 2.0 ** (-(n + 2)) * (K - 2.0 ** (-n)) - Gp
    mineig = float(np.linalg.eigvalsh((M + M.T) / 2).min())
    fin = float(np.mean((kern(states(Xo), St) @ al) ** 2))          # finite scale r=2.2
    rk2 = float(al @ K @ al)
    row = dict(seed=s, asym=asym, c_sq=cc ** 2, perp=perp, c=cc, finite_r22=fin, cs_bound=float(N * al @ al * Q0 / 16 ** n),
               lam_bound=float(np.mean(y ** 2) / lam ** 2 * Q0 / 16 ** n), y_energy=float(np.mean(y ** 2)),
               ood_y_energy=float(np.mean(yo ** 2)), N_alpha_sq=float(N * al @ al),
               limit_mse=float(Vg + (Eg - cc) ** 2 + perp), loewner_min_eig=mineig, loewner_realised=2.0 ** (-(n + 2)) * rk2,
               loewner_apriori=float(np.mean(y ** 2) / (16 * lam * 2 ** n)), rkhs2=rk2)
    if s == 0:
        mc = {}; mcm = {}
        for sig in (2.2, 10.0, 40.0, 150.0):
            vals, vm = [], []
            for _ in range(5):
                Zt = rng.standard_normal((8000, n)); f = kern(states(sig * Zt), St) @ al
                vals.append(np.mean(f ** 2)); vm.append(np.mean((f - g0(Zt)) ** 2))
            mc[str(sig)] = (float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(5)))
            mcm[str(sig)] = (float(np.mean(vm)), float(np.std(vm, ddof=1) / np.sqrt(5)))
        row["mc_seed0"] = mc; row["mc_mse_seed0"] = mcm
    out["seeds"].append(row); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k not in ("mc_seed0", "mc_mse_seed0")}, flush=True)
for k in ("asym", "c_sq", "perp", "finite_r22", "cs_bound", "lam_bound", "y_energy", "N_alpha_sq", "limit_mse", "loewner_realised", "loewner_apriori", "rkhs2", "ood_y_energy"):
    v = np.array([r_[k] for r_ in out["seeds"]]); out[k + "_mean"] = float(v.mean()); out[k + "_sd"] = float(v.std(ddof=1))
out["loewner_min_eig_min"] = float(min(r_["loewner_min_eig"] for r_ in out["seeds"]))
json.dump(out, open(OUTJ, "w"), indent=1)
print({k: v for k, v in out.items() if k != "seeds"})
