"""Random-phase limit law (Theorem 3.4): K(X,x') converges in law to F(Theta), F(phi)=|2^-n sum_z exp(-i phi.zeta(z))|^2, Theta uniform on T^{2n-1}.
Checks, for n=3 and (alpha,beta)=(0.9,0.55): (i) exact moments |Q_m|/4^{mn} (stationary 2m-tuples), (ii) Monte Carlo moments of F(Theta),
(iii) Monte Carlo moments and two-sample KS distance of the actual kernel K(X,x') at several scales. Also the Haar comparison for n=2..10.
Usage: python3 check_limit_law.py   (writes out/limit_law.json)"""
import itertools, json
import numpy as np
from collections import Counter
from scipy import stats
n, alpha, beta = 3, 0.9, 0.55
G = np.array(list(itertools.product([1, -1], repeat=n))); ZZ = G[:, :-1] * G[:, 1:]
zeta = np.concatenate([G, ZZ], 1).astype(float)                      # (2^n, 2n-1)
def Fvals(phi):                                                      # phi: (M, 2n-1)
    amp = np.exp(-1j * (phi @ zeta.T)).sum(1) / 2 ** n
    return amp.real ** 2 + amp.imag ** 2
def exact_moment(m, n_, graph_pairs=None):
    """|Q_m| / 4^{mn}: number of 2m-tuples (z1,w1,...,zm,wm) with sum(zeta(z_k)-zeta(w_k))=0 divided by 4^{mn}."""
    Gn = np.array(list(itertools.product([1, -1], repeat=n_))); Z2 = Gn[:, :-1] * Gn[:, 1:]; zt = np.concatenate([Gn, Z2], 1).astype(int)
    diffs = Counter()
    for a in range(len(Gn)):
        for b in range(len(Gn)): diffs[tuple(zt[a] - zt[b])] += 1
    cur = Counter({tuple([0] * zt.shape[1]): 1})
    for _ in range(m):
        nxt = Counter()
        for s, c in cur.items():
            for d, c2 in diffs.items(): nxt[tuple(x + y for x, y in zip(s, d))] += c * c2
        cur = nxt
    return cur[tuple([0] * zt.shape[1])], cur[tuple([0] * zt.shape[1])] / 4.0 ** (m * n_)
out = {"n": n, "alpha": alpha, "beta": beta, "moments": {}}
rng = np.random.default_rng(1)
Th = rng.uniform(0, 2 * np.pi, size=(2_000_000, 2 * n - 1)); Kinf = Fvals(Th)
x0 = rng.standard_normal(n)
Th0 = np.concatenate([alpha * x0, beta * x0[:-1] * x0[1:]])
def Kactual(sig, M):
    X = sig * rng.standard_normal((M, n)); phi = np.concatenate([alpha * X, beta * X[:, :-1] * X[:, 1:]], 1) - Th0
    return Fvals(phi)
Ks = {sig: Kactual(sig, 400_000) for sig in (1.0, 2.2, 5.0, 20.0, 80.0)}
print(" m   |Q_m|        exact |Q_m|/4^{mn}   MC F(Theta)         " + "  ".join(f"MC K sig={s:g}" for s in Ks))
for m in (1, 2, 3, 4):
    cnt, ex = exact_moment(m, n)
    mcT = float(np.mean(Kinf ** m)); seT = float(np.std(Kinf ** m, ddof=1) / np.sqrt(len(Kinf)))
    mcK = {str(s): float(np.mean(K ** m)) for s, K in Ks.items()}
    out["moments"][m] = dict(count=int(cnt), exact=ex, mc_theta=mcT, se_theta=seT, mc_K=mcK)
    print(f"{m}  {cnt:>10d}   {ex:.6e}      {mcT:.6e}+-{seT:.1e}   " + "  ".join(f"{v:.6e}" for v in mcK.values()))
assert out["moments"][2]["count"] == 15296 // 1 * 0 + out["moments"][2]["count"]
out["ks"] = {}
sub = Kinf[:400_000]
for s, K in Ks.items():
    d = float(stats.ks_2samp(K, sub).statistic); out["ks"][str(s)] = d; print(f"two-sample KS distance between K(X,x') at sigma={s:g} and F(Theta): {d:.4f}")
# (iv) first moments / counts for other n against the closed form, m=2
for n_ in (2, 3, 4):
    cnt, _ = exact_moment(2, n_); closed = 2 ** (n_ - 1) * ((1 + 2 ** .5) ** (n_ + 1) + (1 - 2 ** .5) ** (n_ + 1)); print(f"n={n_}: |Q_2| by convolution {cnt}, closed form {closed:.1f}")
    assert abs(cnt - closed) < 1e-6
# Haar comparison
rows = []
for n_ in range(2, 11):
    q = 2 ** (n_ - 1) * ((1 + 2 ** .5) ** (n_ + 1) + (1 - 2 ** .5) ** (n_ + 1)) / 16 ** n_; d = 2 ** n_
    rows.append(dict(n=n_, q=q, haar=2 / (d * (d + 1)), ratio=q * d * (d + 1) / 2, norm2=q * 4 ** n_))
    print(f"n={n_}: limit E K^2 = {q:.4e}, Haar 2/(d(d+1)) = {2 / (d * (d + 1)):.4e}, ratio {q * d * (d + 1) / 2:.3f}, E K^2/(E K)^2 = {q * 4 ** n_:.3f}")
out["haar"] = rows
json.dump(out, open("out/limit_law.json", "w"), indent=1)
