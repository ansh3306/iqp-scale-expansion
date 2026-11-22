"""Shared helpers: exact n=8 IQP statevectors / fidelity kernel, targets, stationary multiplicities and G_inf (Theorem 4.2)."""
import itertools
import numpy as np
from collections import Counter
n, a, b, LAM = 8, 0.9, 0.55, 1e-3
G = np.array(list(itertools.product([1.0, -1.0], repeat=n))); ZZ = G[:, :-1] * G[:, 1:]
def states(X): return np.exp(-1j * (a * X @ G.T + b * (X[:, :-1] * X[:, 1:]) @ ZZ.T)) / np.sqrt(2.0 ** n)
def kern(A_, B_): ov = A_ @ B_.conj().T; return ov.real ** 2 + ov.imag ** 2
def g0_mis(Z): return 0.65 * np.sum(np.cos(2 * a * Z), 1) / np.sqrt(n) + 0.35 * np.sum(np.sin(2 * b * Z[:, :-1] * Z[:, 1:]), 1) / np.sqrt(n - 1)
def g0_rkhs(Z):
    P = np.concatenate([np.zeros((len(Z), 1)), Z, np.zeros((len(Z), 1))], 1)
    return np.sum(np.cos(2 * a * Z + 2 * b * Z * (P[:, :-2] + P[:, 2:])), 1) / np.sqrt(n)
lin = (G[:, None, :] - G[None, :, :]).reshape(-1, n); bnd = (ZZ[:, None, :] - ZZ[None, :, :]).reshape(-1, n - 1)
_key = np.concatenate([lin, bnd], 1).astype(np.int8); _neg = (-_key).astype(np.int8)
_cnt = Counter(_key[i].tobytes() for i in range(len(_key)))
mult = np.array([_cnt.get(_neg[i].tobytes(), 0) for i in range(len(_key))], dtype=float)     # m(z,w)
assert int(mult.sum()) == 356608
def Ginf(X):
    Phi = np.exp(1j * (a * X @ lin.T + b * (X[:, :-1] * X[:, 1:]) @ bnd.T))
    return ((Phi * mult) @ Phi.conj().T).real / 16.0 ** n
def krr_alpha(K, y, lam=LAM): return np.linalg.solve(K + len(y) * lam * np.eye(len(y)), y)
