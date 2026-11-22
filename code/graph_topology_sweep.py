"""
Empirical verification of Proposition 3.8 and Remark 3.9 across interaction graph topologies
(Empty, Path, Cycle, 2D Grid, Complete) vs. Haar fidelities.
Usage (from code/):  python3 graph_topology_sweep.py
Outputs: out/graph_topology.json, out/figures/fig_graphs.png
"""
import os, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("out/figures", exist_ok=True)
ALPHA, BETA = 0.5, 0.25

def comps(n, edges, U):
    seen = set(); c = 0
    adj = {j: [] for j in range(n)}
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    for s in U:
        if s in seen: continue
        c += 1; st = [s]; seen.add(s)
        while st:
            v = st.pop()
            for w in adj[v]:
                if w in U and w not in seen:
                    seen.add(w); st.append(w)
    return c

def Q0_graph(n, edges):
    tot = 0
    for r in range(n + 1):
        for U in itertools.combinations(range(n), r):
            tot += 2 ** comps(n, edges, set(U))
    return (2 ** n) * tot

def make_graphs(n):
    path = [(j, j + 1) for j in range(n - 1)]
    cycle = path + [(n - 1, 0)]
    complete = [(a, b) for a in range(n) for b in range(a + 1, n)]
    cols = n // 2
    grid2d = []
    for r in range(2):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols: grid2d.append((u, u + 1))
            if r + 1 < 2: grid2d.append((u, u + cols))
    return [
        ("empty", "Empty ($\\beta=0$)", []),
        ("path", "Path $P_n$", path),
        ("cycle", "Cycle $C_n$", cycle),
        ("grid", f"Grid $2\\times {cols}$", grid2d),
        ("complete", "Complete $K_n$", complete),
    ]

out = {"alpha": ALPHA, "beta": BETA, "exact_table": {}, "n8_sweep": {}}

# Exact counts for n=6 and n=8
for n in (6, 8):
    d = 2 ** n
    haar = 2.0 / (d * (d + 1))
    rows = []
    for key, label, E in make_graphs(n):
        q = Q0_graph(n, E)
        lim = q / (16.0 ** n)
        rows.append(dict(key=key, label=label, n_edges=len(E), Q0=int(q), limit=float(lim), ratio_haar=float(lim / haar)))
    out["exact_table"][str(n)] = dict(haar=float(haar), rows=rows)

# Monte Carlo scale sweep at n=8 across all 5 graphs
n = 8
G = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
rng = np.random.default_rng(123)
Xtr = rng.standard_normal((50, n))
sig_grid = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
M_test = 6000
Z_chunks = [rng.standard_normal((M_test, n)) for _ in sig_grid]

out["n8_sweep"]["sigma"] = sig_grid
out["n8_sweep"]["haar"] = float(2.0 / (256 * 257))
out["n8_sweep"]["graphs"] = {}

for key, label, E in make_graphs(n):
    E_arr = np.array(E, dtype=int) if E else np.zeros((0, 2), dtype=int)
    ZZ = G[:, E_arr[:, 0]] * G[:, E_arr[:, 1]] if len(E) else None
    def st(X):
        ph = ALPHA * X @ G.T
        if len(E):
            ph = ph + BETA * (X[:, E_arr[:, 0]] * X[:, E_arr[:, 1]]) @ ZZ.T
        return np.exp(-1j * ph) / np.sqrt(2.0 ** n)
    St_tr = st(Xtr)
    means, ses = [], []
    for sig, Zc in zip(sig_grid, Z_chunks):
        ov = st(sig * Zc) @ St_tr.conj().T
        K2 = (ov.real ** 2 + ov.imag ** 2) ** 2
        per_te = K2.mean(axis=1)
        means.append(float(per_te.mean()))
        ses.append(float(per_te.std(ddof=1) / np.sqrt(M_test)))
    lim = Q0_graph(n, E) / (16.0 ** n)
    out["n8_sweep"]["graphs"][key] = dict(label=label, n_edges=len(E), limit=float(lim), mc_mean=means, mc_se=ses)
    print(f"{key:10s} (|E|={len(E):2d}): exact={lim:.4e}  MC(sig=64)={means[-1]:.4e} +- {ses[-1]:.2e}  ratio={means[-1]/lim:.3f}")

json.dump(out, open("out/graph_topology.json", "w"), indent=1)

# Plot
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
cols = {"empty": "#009E73", "path": "#D55E00", "cycle": "#E69F00", "grid": "#0072B2", "complete": "#CC79A7"}
mks = {"empty": "^", "path": "s", "cycle": "o", "grid": "D", "complete": "v"}

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for key, d_ in out["n8_sweep"]["graphs"].items():
    ax[0].errorbar(sig_grid, d_["mc_mean"], yerr=d_["mc_se"], fmt=mks[key] + "-", ms=4, lw=1.2, color=cols[key], label=d_["label"], capsize=2)
    ax[0].axhline(d_["limit"], color=cols[key], ls="--", lw=0.8, alpha=0.8)
ax[0].axhline(out["n8_sweep"]["haar"], color="k", ls=":", lw=1.1, label="Haar $2/(d(d+1))$")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel(r"test scale $\tilde\sigma$ ($n=8$)"); ax[0].set_ylabel(r"$\mathbb{E}[K_G(X,x')^2]$")
ax[0].set_title("(a) scale sweep across topologies", fontsize=8.5)
ax[0].legend(fontsize=6.2, frameon=False, loc="upper right")

rows8 = out["exact_table"]["8"]["rows"]
labels = [r["label"] for r in rows8]
ratios = [r["ratio_haar"] for r in rows8]
mc_ratios = [out["n8_sweep"]["graphs"][r["key"]]["mc_mean"][-1] / out["n8_sweep"]["haar"] for r in rows8]
mc_errs = [out["n8_sweep"]["graphs"][r["key"]]["mc_se"][-1] / out["n8_sweep"]["haar"] for r in rows8]
x = np.arange(len(rows8))
ax[1].bar(x - 0.18, ratios, 0.34, color="#0072B2", label=r"exact $|\mathcal{Q}_0(G)|/16^n$ / Haar")
ax[1].bar(x + 0.18, mc_ratios, 0.34, yerr=mc_errs, color="#D55E00", capsize=2, label=r"MC ($\tilde\sigma=64$) / Haar")
ax[1].axhline(1.0, color="k", ls=":", lw=1.0)
ax[1].set_yscale("log")
ax[1].set_xticks(x); ax[1].set_xticklabels(["Empty", "Path", "Cycle", "Grid", "Complete"], fontsize=7.5)
ax[1].set_ylabel("ratio to Haar second moment")
ax[1].set_title("(b) locality drives divergence from Haar ($n=8$)", fontsize=8.5)
ax[1].legend(fontsize=6.2, frameon=False, loc="upper right")

plt.tight_layout()
plt.savefig("out/figures/fig_graphs.png", dpi=300)
plt.close()
print("saved out/graph_topology.json and out/figures/fig_graphs.png")