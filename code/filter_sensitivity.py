"""Sensitivity of the filters of Section 4: truncated Tikhonov (what earlier drafts called TSVD), conventional TSVD pseudo-inverse (not contractive),
and DSD with different floors rho_min. n=8 benchmark (misspecified target), static QKRR, lambda=1e-3.
Usage: python3 filter_sensitivity.py <npz> <out.json>"""
import sys, json
import numpy as np
from scipy import stats
from common_qk import *
S = np.load(sys.argv[1], allow_pickle=True); ns = S["X_train"].shape[0]
specs = [("Tikhonov", dict(kind="tik")), ("trunc-Tik k=60", dict(kind="tt", k=60)), ("trunc-Tik k=10", dict(kind="tt", k=10)), ("trunc-Tik k=4", dict(kind="tt", k=4)),
         ("TSVD tau=1e-4", dict(kind="pinv", tau=1e-4)), ("TSVD tau=1e-3", dict(kind="pinv", tau=1e-3)), ("TSVD tau=1e-2", dict(kind="pinv", tau=1e-2))] + \
        [(f"DSD floor={f:g}", dict(kind="dsd", floor=f)) for f in (1e-2, 1e-3, 1e-4, 1e-6, 1e-8)]
res = {nm: dict(id=[], ood=[], asym=[], Nalpha2=[], rkhs=[]) for nm, _ in specs}; binding = []
for s in range(ns):
    X, y, Xi, yi, Xo, yo = S["X_train"][s], S["y_train"][s], S["X_id"][s], S["y_id"][s], S["X_ood"][s], S["y_ood"][s]; N = len(y)
    St = states(X); K = kern(St, St); Kid = kern(states(Xi), St); Ko = kern(states(Xo), St); Gi = Ginf(X)
    mu, V = np.linalg.eigh(K / N); o = np.argsort(mu)[::-1]; mu = np.clip(mu[o], 0, None); V = V[:, o]
    delta = np.array([np.min(np.abs(mu[m] - np.delete(mu, m))) for m in range(N)]); rel = delta / (mu[0] + 1e-12); binding.append(float(np.mean(rel < 1e-4)))
    for nm, sp in specs:
        k_ = sp["kind"]
        if k_ == "tik": g = 1.0 / (mu + LAM)
        elif k_ == "tt": m_ = np.zeros(N); m_[:min(sp["k"], int(np.sum(mu > 1e-12)))] = 1; g = m_ / (mu + LAM)
        elif k_ == "pinv": g = np.where(mu > sp["tau"], 1.0 / np.maximum(mu, 1e-300), 0.0)
        else: rho = np.clip(rel, sp["floor"], 1.0); g = 1.0 / (mu + LAM / rho ** 2)
        al = V @ (g * (V.T @ y)) / N
        r = res[nm]; r["id"].append(float(np.mean((yi - Kid @ al) ** 2))); r["ood"].append(float(np.mean((yo - Ko @ al) ** 2)))
        r["asym"].append(float(al @ Gi @ al)); r["Nalpha2"].append(float(N * al @ al)); r["rkhs"].append(float(np.sqrt(max(al @ K @ al, 0))))
    print("seed", s, flush=True)
base = np.array(res["Tikhonov"]["ood"]); out = {"n_seeds": ns, "frac_gaps_below_1e-4": float(np.mean(binding)), "rows": {}}
for nm, _ in specs:
    r = res[nm]; d = np.array(r["ood"]) - base; sd = d.std(ddof=1); h = stats.t.ppf(0.975, ns - 1) * sd / np.sqrt(ns)
    p = float(2 * stats.t.sf(abs(d.mean() / (sd / np.sqrt(ns))), ns - 1)) if sd > 0 else 1.0
    out["rows"][nm] = dict(id=float(np.mean(r["id"])), ood=float(np.mean(r["ood"])), d_ood=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), p=p,
                           asym=float(np.mean(r["asym"])), Nalpha2=float(np.mean(r["Nalpha2"])), rkhs=float(np.mean(r["rkhs"])))
    print(f"{nm:18s} ID {out['rows'][nm]['id']:.4f} OOD {out['rows'][nm]['ood']:.4f}  d_ood {d.mean():+.4f} [{d.mean() - h:+.4f},{d.mean() + h:+.4f}]  a^T Ginf a {np.mean(r['asym']):.4f}  N|a|^2 {np.mean(r['Nalpha2']):.0f}  |f|_H {np.mean(r['rkhs']):.2f}")
print("fraction of eigen-gaps with delta/mu1 < 1e-4:", out["frac_gaps_below_1e-4"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
