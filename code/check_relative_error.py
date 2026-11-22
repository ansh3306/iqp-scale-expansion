"""Exact RKHS dimension dim(H_K) = 1 + 2*U_n (n=2..8) and exact average finite-scale
E_{X, x_i}[K(X, x_i)^2] relative error (n=2..6, alpha=0.5, beta=0.25) for Section 2.4 and Remark 3.6."""
import itertools
from collections import Counter
import numpy as np

# 1. Exact RKHS dimension dim(H_K) = 1 + 2 * U_n
dims = {}
for n in range(2, 9):
    G = np.array(list(itertools.product([1, -1], repeat=n)), dtype=np.int8)
    ZZ = G[:, :-1] * G[:, 1:]
    seen = set()
    for i in range(len(G)):
        vec = np.concatenate([G[i] - G, ZZ[i] - ZZ], axis=1)
        for row in vec:
            nz = np.flatnonzero(row)
            if len(nz) == 0:
                continue
            if row[nz[0]] < 0:
                row = -row
            seen.add(row.tobytes())
    dims[n] = 1 + 2 * len(seen)
print("dim(H_K) for n=2..8:", [dims[n] for n in range(2, 9)])

# 2. Exact finite-scale E_{X, x_i}[K(X, x_i)^2] for x_i ~ N(0, I_n), X ~ N(0, r^2 I_n)
alpha, beta = 0.5, 0.25
for n in range(2, 7):
    G = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    ZZ = G[:, :-1] * G[:, 1:]
    lin = (G[:, None, :] - G[None, :, :]).reshape(-1, n).astype(np.int8)
    bnd = (ZZ[:, None, :] - ZZ[None, :, :]).reshape(-1, n - 1).astype(np.int8)
    pair_cnt = Counter(row.tobytes() for row in np.concatenate([lin, bnd], axis=1))
    K_half = (np.array([np.frombuffer(k, dtype=np.int8) for k in pair_cnt]) // 2).astype(np.int64)
    V_arr = np.array(list(pair_cnt.values()), dtype=np.int64)
    powers = 5 ** np.arange(K_half.shape[1], dtype=np.int64)
    codes_K = K_half @ powers
    offset = int(2 * np.sum(powers))
    counts = np.zeros(int(4 * np.sum(powers)) + 1, dtype=np.int64)
    for i in range(len(codes_K)):
        np.add.at(counts, codes_K[i] + codes_K + offset, V_arr[i] * V_arr)
    nz_codes = np.flatnonzero(counts)
    nz_mults = counts[nz_codes].astype(float)
    tmp = nz_codes.copy()
    q_half = np.empty((len(nz_codes), K_half.shape[1]), dtype=np.int8)
    for col in range(K_half.shape[1]):
        q_half[:, col] = (tmp % 5) - 2
        tmp //= 5
    q_vecs = (2 * q_half).astype(float)
    U = alpha * q_vecs[:, :n]
    B_off = 0.5 * q_vecs[:, n:]
    A_mats = np.zeros((len(q_vecs), n, n))
    for j in range(n - 1):
        A_mats[:, j, j + 1] = B_off[:, j]
        A_mats[:, j + 1, j] = B_off[:, j]
    ev, V = np.linalg.eigh(A_mats)
    Vtu = np.einsum("kji,kj->ki", V, U)
    def char_val(sig):
        lam = 1.0 + 2j * beta * (sig ** 2) * ev
        return np.prod(lam ** (-0.5), axis=1) * np.exp(-0.5 * np.sum(((sig * Vtu) ** 2) / lam, axis=1))
    c1 = char_val(1.0)
    lim = nz_mults[nz_codes == offset][0] / (16.0 ** n)
    ek2_80 = float(np.sum(nz_mults * char_val(80.0) * np.conj(c1)).real / (16.0 ** n))
    print(f"n={n}: (E[K^2]/lim - 1) * beta * 80^2 = {(ek2_80 / lim - 1) * beta * 6400:.2f}")
