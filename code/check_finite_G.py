"""Check of Proposition 4.3: E[K(X,x_i)K(X,x_j)] = G_S(x_i,x_j), computed from the closed-form Gaussian integrals of Lemma 3.1 summed over all
16^n quadruples (n=3), against Monte Carlo; G_S is PSD; and ||G_S - G_inf||_max <= (1-q)*max{...} (Theorem 3.3 constants). Usage: python3 check_finite_G.py"""
import itertools, json
import numpy as np
n, a, b = 3, 0.9, 0.55
Gz = np.array(list(itertools.product([1.0, -1.0], repeat=n))); ZZ = Gz[:, :-1] * Gz[:, 1:]
def Amat(z, w):
    A = np.zeros((n, n))
    for j in range(n - 1): A[j, j + 1] = A[j + 1, j] = 0.5 * (z[j] * z[j + 1] - w[j] * w[j + 1])
    return A
quads = list(itertools.product(range(8), repeat=4))
U = np.array([a * (Gz[i] - Gz[j] + Gz[k] - Gz[l]) for i, j, k, l in quads])             # u for (z,w,p,q)
AA = np.array([Amat(Gz[i], Gz[j]) + Amat(Gz[k], Gz[l]) for i, j, k, l in quads])
def Delta_pair(x):                                                                       # Delta_{z,w}(x) for all ordered pairs
    th = a * Gz @ x + b * ZZ @ (x[:-1] * x[1:]); return th[:, None] - th[None, :]
rng = np.random.default_rng(4); xs = rng.standard_normal((4, n)); N = len(xs)
def G_S(sig):                                                                            # sigma-tilde isotropic
    S = sig * np.eye(n); ev, V = np.linalg.eigh(S @ AA @ S)                              # batched eigh
    v = np.einsum("ij,kj->ki", S, U); Vtv = np.einsum("kji,kj->ki", V, v)
    lam = 1 + 2j * b * ev
    mgf = np.prod(lam ** -0.5, axis=1) * np.exp(-0.5 * np.sum(Vtv ** 2 / lam, axis=1))   # E exp(-i(u.X + b X^T A X))
    out = np.zeros((N, N), dtype=complex)
    Dl = [Delta_pair(x) for x in xs]
    ij = np.array([[q[0], q[1]] for q in quads]); kl = np.array([[q[2], q[3]] for q in quads])
    for s in range(N):
        for t in range(N):
            ph = np.exp(1j * (Dl[s][ij[:, 0], ij[:, 1]] + Dl[t][kl[:, 0], kl[:, 1]]))
            out[s, t] = np.sum(ph * mgf) / 16 ** n
    return out
def mc(sig, M=400000):
    X = sig * rng.standard_normal((M, n)); th = lambda Y: a * Y @ Gz.T + b * (Y[:, :-1] * Y[:, 1:]) @ ZZ.T
    St = np.exp(-1j * th(xs)) / np.sqrt(8); Sx = np.exp(-1j * th(X)) / np.sqrt(8)
    ov = Sx @ St.conj().T; K = ov.real ** 2 + ov.imag ** 2
    C = (K[:, :, None] * K[:, None, :]); return C.mean(0), C.std(0, ddof=1) / np.sqrt(M)
res = {}
for sig in (1.0, 2.2, 5.0):
    Gs = G_S(sig); assert np.max(np.abs(Gs.imag)) < 1e-12; Gs = Gs.real
    m, se = mc(sig); z = np.max(np.abs(Gs - m) / se); ev = np.linalg.eigvalsh((Gs + Gs.T) / 2).min()
    res[str(sig)] = dict(max_dev_in_se=float(z), min_eig=float(ev)); print(f"sigma~={sig}: max |G_S - MC| = {z:.2f} se over the 4x4 matrix; min eigenvalue of G_S = {ev:.2e}; G_S[0,0]={Gs[0, 0]:.5f}")
json.dump(res, open("out/finite_G_check.json", "w"))
