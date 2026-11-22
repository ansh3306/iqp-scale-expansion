"""Figure: approach to the asymptotic regime. Usage: python3 make_scale_figure.py  (reads out/scale_curve_*.json, out/scale_lambda.json; writes out/figures/fig_scale.png)"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SC1, SC2, SL = (json.load(open(f)) for f in ("out/scale_curve_mis.json", "out/scale_curve_rkhs.json", "out/scale_lambda.json"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
cols = {"Setting 1 (misspecified)": "#1f5aa6", "Setting 2 (RKHS target)": "#c4570c"}
for (lab, c), SC in zip(cols.items(), (SC1, SC2)):
    g = np.array(SC["grid"]); e = np.array(SC["energy_mean"]) / SC["limit_energy"]; se = np.array(SC["energy_se"]) / SC["limit_energy"]
    ax[0].plot(g, e, "o-", color=c, ms=3.5, label=lab); ax[0].fill_between(g, e - se, e + se, color=c, alpha=0.25)
    r = np.array(SC["risk_mean"]); rs = np.array(SC["risk_se"])
    ax[1].plot(g, r, "o-", color=c, ms=3.5, label=lab); ax[1].fill_between(g, r - rs, r + rs, color=c, alpha=0.25)
    ax[1].axhline(SC["limit_mse"], color=c, ls="--", lw=1); ax[1].axhline(SC["mean_pred_mse"], color=c, ls=":", lw=1.2)
ax[0].axhline(1, color="k", ls="--", lw=1); ax[0].set_yscale("log"); ax[0].set_ylabel(r"mean energy / mean $a^\top G_\infty a$"); ax[0].set_title("(a) predictor energy", fontsize=9)
ax[1].set_ylabel("risk against the target"); ax[1].set_title("(b) out-of-distribution risk", fontsize=9)
ax[1].text(1.02, SC2["limit_mse"] + 0.02, "asymptotic risk (dashed)", fontsize=7, color="0.25"); ax[1].text(1.02, SC2["mean_pred_mse"] + 0.02, r"Var $g_0$ (dotted)", fontsize=7, color="0.25")
gl = np.array(SL["grid"])
for lam, c, mk in zip(SL["lams"], ("#2a7f62", "#7a3e9d", "#a0522d"), ("o", "s", "^")):
    ax[2].plot(gl, SL["dev"][str(lam)], mk + "-", color=c, ms=3.5, label=fr"$\lambda={lam:g}$")
ax[2].axhspan(1e-3, 0.03, color="0.88", zorder=0); ax[2].text(2.3, 0.0012, "Monte Carlo noise level", fontsize=7, color="0.3")
ax[2].set_yscale("log"); ax[2].set_ylim(1e-3, 5); ax[2].set_ylabel("normalised deviation"); ax[2].set_title(r"(c) $|\mathbb{E}\,\hat{f}^{\,2}-a^\top G_\infty a|/a^\top G_\infty a$", fontsize=9)
for a in ax:
    a.set_xscale("log"); a.set_xlabel(r"test scale $\tilde\sigma$"); a.axvline(2.2, color="0.5", lw=0.8); a.grid(alpha=0.25, which="both", lw=0.4)
ax[0].legend(frameon=False, fontsize=7.5); ax[2].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig("out/figures/fig_scale.png", dpi=220); print("saved")
