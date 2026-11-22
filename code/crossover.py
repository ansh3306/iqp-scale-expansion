"""Crossover between the beta=0 and beta>0 second-moment regimes: E K^2 at fixed large alpha*sigma~ versus beta*sigma~^2 (n=6, alpha=0.5, sigma~=8).
Common random numbers across beta; 6e5 test points per beta. Usage: python3 crossover.py  (writes out/crossover.json)"""
import itertools, json, numpy as np
n, alpha, sig = 6, 0.5, 8.0
G = np.array(list(itertools.product([1.0, -1.0], repeat=n))); ZZ = G[:, :-1] * G[:, 1:]
def st(X, b): return np.exp(-1j * (alpha * X @ G.T + b * (X[:, :-1] * X[:, 1:]) @ ZZ.T)) / np.sqrt(2.0 ** n)
rng = np.random.default_rng(5); Xtr = rng.standard_normal((40, n)); chunks = [sig * rng.standard_normal((100000, n)) for _ in range(6)]
q_ent = 2 ** (n - 1) * ((1 + 2 ** .5) ** (n + 1) + (1 - 2 ** .5) ** (n + 1)) / 16 ** n; q_sep = (3 / 8) ** n
rows = []
for b in (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0):
    S_tr = st(Xtr, b); vals = []
    for Xc in chunks:
        ov = st(Xc, b) @ S_tr.conj().T; K = ov.real ** 2 + ov.imag ** 2; vals.append((K ** 2).mean(axis=0))
    per = np.mean(vals, axis=0); m2, se = float(per.mean()), float(per.std(ddof=1) / np.sqrt(len(per)))
    rows.append((b, b * sig ** 2, m2, se)); print(f"beta={b:<7g} beta*sigma^2={b * sig ** 2:8.4f}   E K^2 = {m2:.4e} +- {se:.1e}   /q_sep = {m2 / q_sep:.3f}   /q_ent = {m2 / q_ent:.3f}")
print(f"q_sep=(3/8)^n = {q_sep:.4e},  q_ent=|Q0(beta)|/16^n = {q_ent:.4e}")
json.dump(dict(rows=rows, q_sep=q_sep, q_ent=q_ent, n=n, alpha=alpha, sigma=sig), open("out/crossover.json", "w"))
