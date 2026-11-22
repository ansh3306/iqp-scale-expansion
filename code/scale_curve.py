"""Finite-scale predictor energy and risk of static QKRR versus the test scale sigma~ (n=8), against the exact asymptotic values of Theorems 4.2 and 4.3.
Usage: python3 scale_curve.py <npz> <target mis|rkhs> <energy.json> <out.json>"""
import sys, json, itertools
import numpy as np
NPZ, TARGET, EJ, OUT = sys.argv[1:5]
S = np.load(NPZ, allow_pickle=True); E = json.load(open(EJ))
n, a, b, lam = 8, 0.9, 0.55, 1e-3
G = np.array(list(itertools.product([1.0, -1.0], repeat=n))); ZZ = G[:, :-1] * G[:, 1:]
states = lambda X: np.exp(-1j * (a * X @ G.T + b * (X[:, :-1] * X[:, 1:]) @ ZZ.T)) / np.sqrt(2.0 ** n)
def kern(A, B): ov = A @ B.conj().T; return ov.real ** 2 + ov.imag ** 2
def g0_mis(Z): return 0.65 * np.sum(np.cos(2 * a * Z), 1) / np.sqrt(n) + 0.35 * np.sum(np.sin(2 * b * Z[:, :-1] * Z[:, 1:]), 1) / np.sqrt(n - 1)
def g0_rkhs(Z):
    P = np.concatenate([np.zeros((len(Z), 1)), Z, np.zeros((len(Z), 1))], 1)
    return np.sum(np.cos(2 * a * Z + 2 * b * Z * (P[:, :-2] + P[:, 2:])), 1) / np.sqrt(n)
g0 = {"mis": g0_mis, "rkhs": g0_rkhs}[TARGET]
grid = [1.0, 1.5, 2.2, 3.0, 5.0, 10.0, 20.0, 40.0, 100.0]
rng = np.random.default_rng(21); En = np.zeros((S["X_train"].shape[0], len(grid))); Ri = np.zeros((S["X_train"].shape[0], len(grid)))
NS = S["X_train"].shape[0]
for s in range(NS):
    X, y = S["X_train"][s], S["y_train"][s]; N = len(y); St = states(X)
    al = np.linalg.solve(kern(St, St) + N * lam * np.eye(N), y)
    for k, sg in enumerate(grid):
        Zt = rng.standard_normal((6000, n)); f = kern(states(sg * Zt), St) @ al
        En[s, k] = np.mean(f ** 2); Ri[s, k] = np.mean((f - g0(Zt)) ** 2)
lim_en = np.array([r["asym"] for r in E["seeds"]]); lim_mse = np.array([r["limit_mse"] for r in E["seeds"]])
res = dict(grid=grid, energy_mean=En.mean(0).tolist(), energy_se=(En.std(0, ddof=1) / np.sqrt(S["X_train"].shape[0])).tolist(), risk_mean=Ri.mean(0).tolist(), risk_se=(Ri.std(0, ddof=1) / np.sqrt(S["X_train"].shape[0])).tolist(),
           limit_energy=float(lim_en.mean()), limit_mse=float(lim_mse.mean()), mean_pred_mse=float(E["Var_g0"]))
json.dump(res, open(OUT, "w"), indent=1)
for k, sg in enumerate(grid): print(f"sigma~={sg:6.1f}  energy {En[:, k].mean():.4f} (limit {lim_en.mean():.4f}, ratio {En[:, k].mean() / lim_en.mean():.2f})   risk {Ri[:, k].mean():.4f} (limit {lim_mse.mean():.4f}; Var g0 {E['Var_g0']:.4f})")
