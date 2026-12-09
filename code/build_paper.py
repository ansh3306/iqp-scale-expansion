"""Fills paper_template.tex with all numbers, tables and figures -> out/paper/paper.tex.
Usage (from code/): python3 build_paper.py
Reads new outputs from rep40_full/out/results.json, run_rkhs40/out/results.json,
out/graph_topology.json, out/energy40_intercept_{mis,rkhs}.json, and existing JSONs
from out/ (with automatic fallback to ../results/)."""
import json, re, os, shutil
import numpy as np

def load_json(*candidates):
    for p in candidates:
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(f"None of {candidates} found")

R   = load_json("rep40_full/out/results.json", "../results/rep40_full/results.json")
R2  = load_json("run_rkhs40/out/results.json", "../results/run_rkhs40/results.json")
GT  = load_json("out/graph_topology.json", "../results/graph_topology.json")
EI1 = load_json("out/energy40_intercept_mis.json", "../results/energy40_intercept_mis.json")
EI2 = load_json("out/energy40_intercept_rkhs.json", "../results/energy40_intercept_rkhs.json")
E1  = load_json("out/energy40_mis.json", "../results/energy40_mis.json")
E2  = load_json("out/energy40_rkhs.json", "../results/energy40_rkhs.json")
SC1 = load_json("out/scale_curve_mis.json", "../results/scale_curve_mis.json")
SC2 = load_json("out/scale_curve_rkhs.json", "../results/scale_curve_rkhs.json")
BV2 = load_json("out/bias_variance_s2.json", "../results/bias_variance_s2.json")
SL, LB, LL, CR, FS, SA = (
    load_json(f"out/{f}.json", f"../results/{f}.json")
    for f in ("scale_lambda", "lambda_best", "limit_law", "crossover", "filter_sens", "setting_a")
)

V = {}
NS = R["n_seeds"]
assert NS == 40 and R2["n_seeds"] == 40 and FS["n_seeds"] == 40 and SA["n_seeds"] == 40

def f3(v):
    s = f"{v:+.3f}"
    return f"{v:+.4f}" if round(v, 3) == 0 else s

def holm(ps):
    ks = sorted(ps, key=ps.get); m = len(ks); out = {}; run = 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out

def pf(p): return "$<10^{-3}$" if p < 1e-3 else f"${p:.3f}$"
def pn(p): return "<10^{-3}" if p < 1e-3 else f"={p:.3f}"
def pmse(x, se):
    d = max(0, int(-np.floor(np.log10(se))) + 1)
    return f"{x:.{d}f}\\pm{se:.{d}f}"
def ci(d): return f"$[{f3(d['lo'])},\\,{f3(d['hi'])}]$"
def sci(x, se=None):
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    if se is None: return f"${m:.2f}\\times10^{{{e}}}$"
    d = max(2, int(np.ceil(-np.log10(se / 10 ** e))))
    return f"$({m:.{d}f}\\pm{se / 10 ** e:.{d}f})\\times10^{{{e}}}$"
def sci_se(x, se, e): return f"({x / 10 ** e:.2f}\\pm{se / 10 ** e:.2f})\\times10^{{{e}}}"

# ---- GBT label (matches actual backend recorded in results.json)
has_xgb = bool(R.get("has_xgboost", False))
assert has_xgb == bool(R2.get("has_xgboost", False))
if has_xgb:
    V["GBT_SHORT"] = "XGBoost"
    V["GBT_DESC"]  = "XGBoost, 200 trees, depth 4, learning rate $0.05$"
else:
    V["GBT_SHORT"] = "HGBT"
    V["GBT_DESC"]  = "scikit-learn \\texttt{HistGradientBoostingRegressor}, 200 iterations, max depth 4, learning rate $0.05$"

# ---- Model aliases
al = {
    "z": "Zero predictor", "mn": "Mean predictor", "rg": "Ridge (standardized)",
    "st": "Static QKRR", "sti": "Static QKRR (intercept)",
    "t60": "TT k=60", "t10": "TT k=10", "t4": "TT k=4", "dsd": "DSD",
    "scv": "Static QKRR (CV bandwidth)", "s2di": "Static QKRR (2D CV, intercept)",
    "sor": "Static QKRR (oracle bandwidth)",
    "ad": "Adaptive QKRR (plug-in)", "adi": "Adaptive QKRR (plug-in, intercept)",
    "ao": "Adaptive QKRR (oracle)", "aoi": "Adaptive QKRR (oracle, intercept)",
    "acv": "Adaptive QKRR (plug-in, CV bandwidth)",
    "a2d": "Adaptive QKRR (plug-in, 2D CV)",
    "a2di": "Adaptive QKRR (plug-in, 2D CV, intercept)",
    "rr": "RBF (raw)", "rri": "RBF (raw, intercept)",
    "rs": "RBF (standardized)", "rsi": "RBF (standardized, intercept)",
    "rcv": "RBF (standardized, CV gamma)",
    "r2d": "RBF (standardized, 2D CV)",
    "r2di": "RBF (standardized, 2D CV, intercept)",
    "fr": "RFF (raw)", "fri": "RFF (raw, intercept)",
    "fs": "RFF (standardized)", "fsi": "RFF (standardized, intercept)",
    "f2di": "RFF (standardized, 2D CV, intercept)",
    "gbr": "XGBoost (raw)", "gbs": "XGBoost (standardized)",
}
SM, SM2 = R["summary"], R2["summary"]
for a, m in al.items():
    for col in ("train", "id", "ood"):
        V[f"{col}_{a}"] = f"{SM[m][col][0]:.3f}"
V["train_st"] = f"{SM['Static QKRR']['train'][0]:.4f}"
V["int_rri"]  = f"${SM['RBF (raw, intercept)']['intercept'][0]:+.3f}$"
V["int_fri"]  = f"${SM['RFF (raw, intercept)']['intercept'][0]:+.3f}$"

# ---- Paired contrasts & Holm adjustment (16 contrasts per table)
PK = [
    "adaptive_vs_static_ood",
    "adaptive_vs_static_id",
    "static_int_vs_static_ood",
    "static_int_vs_mean_ood",
    "adaptive_int_vs_static_int_ood",
    "plugin_vs_oracle_sigma_ood",
    "tt60_vs_static_ood",
    "tt10_vs_static_ood",
    "tt4_vs_static_ood",
    "cvbw_vs_static_ood",
    "oraclebw_vs_static_ood",
    "adaptive_vs_oraclebw_ood",
    "rbfstd_vs_adaptive_ood",
    "rbf2di_vs_adaptive2di_ood",
    "rff2di_vs_adaptive2di_ood",
    "xgbstd_vs_adaptive2di_ood",
]
H1 = holm({k: R["paired"][k]["p"] for k in PK})
H2 = holm({k: R2["paired"][k]["p"] for k in PK})

for k in R["paired"]:
    v = R["paired"][k]
    V["pdm_" + k] = f"${f3(v['mean'])}$"
    V["pda_" + k] = f"{abs(v['mean']):.3f}"
    V["pdci_" + k] = ci(v)
    V["pdw_" + k] = f"{v['wins']}/{v['n']}"
    if k in H1:
        V["pH_" + k] = pn(H1[k])

V["NSEED"], V["DF"] = str(NS), str(NS - 1)
V["NTR"], V["NID"], V["NOOD"] = str(R["N_train"]), str(R["N_id"]), str(R["N_ood"])
V["SIGTEST"] = f"{R['sigma_test'] / R['sigma_train']:g}"
V["ALPHA"], V["BETA"] = "0.9", "0.55"
V["PLUGSD"], V["PLUGMEAN"] = f"{R['plugin_log_err_sd']:.3f}", f"{R['plugin_log_err_mean']:.3f}"
V["S_RATIO"] = f"{R['static_ood_over_id']:.2f}"

st_ood = SM["Static QKRR"]["ood"][0]
fl_all = [abs(R["paired"][k]["mean"]) / st_ood * 100 for k in ("tt4_vs_static_ood", "tt10_vs_static_ood", "tt60_vs_static_ood", "dsd_vs_static_ood")]
fl_tt  = [abs(R["paired"][k]["mean"]) / st_ood * 100 for k in ("tt4_vs_static_ood", "tt10_vs_static_ood", "tt60_vs_static_ood")]
V["MAXFILTP"]  = f"{max(fl_all):.0f}"
V["MAXTT_PCT"] = f"{max(fl_tt):.1f}"
V["RBF2D_REL"] = f"{abs(R['paired']['rbf2di_vs_adaptive2di_ood']['mean']) / SM[al['a2di']]['ood'][0] * 100:.1f}"

# ---- Sanity assertions for Setting 1
P = R["paired"]
assert P["adaptive_vs_static_ood"]["mean"] < 0 and P["adaptive_vs_static_ood"]["wins"] == NS
assert P["adaptive_int_vs_static_int_ood"]["mean"] < 0 and P["adaptive_int_vs_static_int_ood"]["wins"] == NS
assert P["static_int_vs_static_ood"]["mean"] < 0 and H1["static_int_vs_mean_ood"] > 0.05
assert SM[al["rri"]]["ood"][0] > SM[al["rr"]]["ood"][0] and SM[al["rri"]]["intercept"][0] < 0
assert SM[al["fri"]]["ood"][0] > SM[al["fr"]]["ood"][0] and SM[al["fri"]]["intercept"][0] < 0
assert P["rbf2di_vs_adaptive2di_ood"]["mean"] < 0 and H1["rbf2di_vs_adaptive2di_ood"] < 0.05
assert P["rff2di_vs_adaptive2di_ood"]["mean"] > 0 and H1["rff2di_vs_adaptive2di_ood"] < 0.05
assert P["xgbstd_vs_adaptive2di_ood"]["mean"] < 0 and P["xgbstd_vs_adaptive2di_ood"]["wins"] == NS

# ---- Targets, uncentered & intercepted limit risks
V["EG1"], V["VG1"] = f"{E1['Eg0']:.3f}", f"{E1['Var_g0']:.3f}"
V["EG2"], V["VG2"] = f"{E2['Eg0']:.3f}", f"{E2['Var_g0']:.3f}"
V["LIMMSE"], V["S2_LIM"] = f"{E1['limit_mse_mean']:.3f}", f"{E2['limit_mse_mean']:.3f}"
V["LIMMSE_INT"], V["S2_LIM_INT"] = f"{EI1['limit_mse_mean']:.3f}", f"{EI2['limit_mse_mean']:.3f}"
V["CA1"] = f"{np.mean([r['c'] for r in E1['seeds']]):.3f}"
V["CA2"] = f"{np.mean([r['c'] for r in E2['seeds']]):.3f}"
V["BHAT1"], V["BHAT2"] = f"{EI1['b_hat_mean']:.3f}", f"{EI2['b_hat_mean']:.3f}"
V["IBIAS1"], V["IBIAS2"] = f"{EI1['bias_sq_mean']:.4f}", f"{EI2['bias_sq_mean']:.4f}"
V["IPERP1"], V["IPERP2"] = f"{EI1['perp_mean']:.4f}", f"{EI2['perp_mean']:.4f}"
V["IFIN1"], V["IFIN2"] = f"{EI1['finite_r22_risk_mean']:.3f}", f"{EI2['finite_r22_risk_mean']:.3f}"
V["VARPCT1"]  = f"{EI1['Var_g0'] / EI1['limit_mse_mean'] * 100:.1f}"
V["VARPCT2"]  = f"{EI2['Var_g0'] / EI2['limit_mse_mean'] * 100:.1f}"
V["PERPPCT1"] = f"{EI1['perp_mean'] / EI1['limit_mse_mean'] * 100:.1f}"
V["PERPPCT2"] = f"{EI2['perp_mean'] / EI2['limit_mse_mean'] * 100:.1f}"

# ---- Seed 0 MC checks (uncentered + intercepted)
s0 = E1["seeds"][0]; mc, mcm = s0["mc_seed0"], s0["mc_mse_seed0"]
for k, nm in (("2.2", "MC22"), ("10.0", "MC10"), ("40.0", "MC40"), ("150.0", "MC150")):
    V[nm] = f"{mc[k][0]:.5f}\\pm{mc[k][1]:.5f}"
for k, nm in (("10.0", "MR10"), ("40.0", "MR40"), ("150.0", "MR150")):
    V[nm] = f"{mcm[k][0]:.4f}\\pm{mcm[k][1]:.4f}"
V["ASYM0"], V["LIM0"] = f"{s0['asym']:.5f}", f"{s0['limit_mse']:.4f}"
V["MCTOL"] = f"{max(abs(mc[k][0] - s0['asym']) / mc[k][1] for k in ('40.0', '150.0')):.1f}"
V["MRTOL"] = f"{max(abs(mcm[k][0] - s0['limit_mse']) / mcm[k][1] for k in ('40.0', '150.0')):.1f}"

is0 = EI1["seeds"][0]; imcm = is0["mc_mse_seed0"]
for k, nm in (("10.0", "IMR10"), ("40.0", "IMR40"), ("150.0", "IMR150")):
    V[nm] = f"{imcm[k][0]:.4f}\\pm{imcm[k][1]:.4f}"
V["ILIM0"] = f"{is0['limit_mse']:.4f}"

# ---- Scale curves
g = SC1["grid"]; i22 = g.index(2.2)
V["EN22RATIO"] = f"{SC1['energy_mean'][i22] / SC1['limit_energy']:.1f}"
V["RISK22"]    = f"{SC1['risk_mean'][i22]:.3f}"
V["RISK22PCT"] = f"{SC1['risk_mean'][i22] / SC1['limit_mse'] * 100:.0f}"
dv = {l: SL["dev"][str(l)] for l in SL["lams"]}; gl = SL["grid"]
V["SL10"]   = f"{dv[0.001][gl.index(10.0)]:.2f}"
V["SL22LO"] = f"{min(d[0] for d in dv.values()):.2f}"
V["SL22HI"] = f"{max(d[0] for d in dv.values()):.2f}"

# ---- Moment sweeps, limit law, Haar, crossover
pa, pb, pc = R["panel_a"], R["panel_b"], R["panel_c"]
V["K_r20"]   = sci_se(*pa["m1"][-1], -3)
V["M2_r20"]  = sci_se(*pa["m2"][-1], -5)
V["M2a_r20"] = sci_se(*pa["m2_aniso"][-1], -5)
V["M2s_r20"] = sci_se(*pa["m2_sep"][-1], -4)
i2 = pa["r"].index(2.0); V["M2_r2"] = f"{pa['m2'][i2][0] / 1e-4:.1f}\\times10^{{-4}}"
V["PC_DEV"] = f"{R['panel_c_max_abs_dev_in_se']:.1f}"
i22c, i40c = pc["sigma"].index(2.2), pc["sigma"].index(40.0)
V["PC_E22"], V["PC_E40"], V["PC_R22"] = f"{pc['exact'][i22c]:.4f}", f"{pc['exact'][i40c]:.4f}", f"{pc['exact'][i22c] / pc['limit']:.1f}"
sep_r = [m[0] / l for m, l in zip(pb["sep"], pb["lim_sep"])]
sep_dev = [abs(m[0] - l) / m[1] for m, l in zip(pb["sep"], pb["lim_sep"])]
V["SEP_MIN"], V["SEP_MAX"], V["SEP_DEV"] = f"{min(sep_r):.2f}", f"{max(sep_r):.2f}", f"{max(sep_dev):.1f}"

M = LL["moments"]; ks = LL["ks"]
for k, nm in (("1.0", "KS1"), ("2.2", "KS22"), ("5.0", "KS5"), ("20.0", "KS20"), ("80.0", "KS80")):
    V[nm] = f"{ks[k]:.4f}"
kscrit = 1.358 * np.sqrt(2 / 400000)  # check_limit_law.py compares 4e5 vs 4e5 draws
V["KSCRIT"] = f"{kscrit:.4f}"
H = {h["n"]: h for h in LL["haar"]}
V["HAAR2"], V["HAAR8"] = f"{H[2]['ratio']:.2f}", f"{H[8]['ratio']:.2f}"

rows_cr = CR["rows"]; qs, qe = CR["q_sep"], CR["q_ent"]
V["CR_LOW"]  = f"{max(abs(r[2] / qs - 1) for r in rows_cr if r[1] <= 0.02) * 100:.1f}"
V["CR_HIGH"] = f"{abs(rows_cr[-1][2] / qe - 1) * 100:.1f}"

# ---- Graph topology sweep
gt8 = {r["key"]: r for r in GT["exact_table"]["8"]["rows"]}
gt_errs = [abs(GT["n8_sweep"]["graphs"][k]["mc_mean"][-1] - gt8[k]["limit"]) / gt8[k]["limit"] * 100 for k in gt8]
V["GT_MAXERR"] = f"{max(gt_errs):.1f}"
V["GT_EMP_H"]  = f"{gt8['empty']['ratio_haar']:.2f}"
V["GT_PATH_H"] = f"{gt8['path']['ratio_haar']:.2f}"
V["GT_CYC_H"]  = f"{gt8['cycle']['ratio_haar']:.2f}"
V["GT_GRID_H"] = f"{gt8['grid']['ratio_haar']:.2f}"
V["GT_COMP_H"] = f"{gt8['complete']['ratio_haar']:.3f}"

# ---- Filter sensitivity & Setting A
rowsF = FS["rows"]; asyms = {k: v["asym"] for k, v in rowsF.items()}; tik = asyms["Tikhonov"]
V["FSMIN"], V["FSMAX"], V["FSTIK"] = f"{min(asyms.values()):.4f}", f"{max(asyms.values()):.4f}", f"{tik:.4f}"
V["TSVDMAX"] = f"{max(abs(v['d_ood']) for k, v in rowsF.items() if k.startswith('TSVD')) / rowsF['Tikhonov']['ood'] * 100:.0f}"
V["GAPFRAC"] = f"{FS['frac_gaps_below_1e-4'] * 100:.0f}"

V["SA_ZERO"], V["SA_MEAN"], V["SA_ST"], V["SA_AD"], V["SA_RAW"], V["SA_RS"] = (
    f"{SA['ood_A'][k][0]:.3f}"
    for k in ("Zero predictor", "Mean predictor", "Static QKRR", "Adaptive QKRR (oracle sigma)", "RBF (raw)", "RBF (standardized, oracle sigma)")
)
V["SA_DELTA"] = f"{SA['delta_target']:.2f}"

# ---- Robustness
V["rb_id_st"]  = f"{R['robust']['Static QKRR']['id'][0]:.3f}"
V["rb_ood_st"] = f"{R['robust']['Static QKRR']['ood'][0]:.3f}"
V["rb_ood_ad"] = f"{R['robust']['Adaptive QKRR (plug-in)']['ood'][0]:.3f}"
rp = R["robust_paired_adaptive_vs_static"]
V["RB_PAIR"] = f"${f3(rp['mean'])}$ (interval {ci(rp)}; adaptive better in {rp['wins']}/{rp['n']} seeds)"

# ---- Setting 2
P2 = R2["paired"]
V["S2_ID"]      = f"{SM2['Static QKRR']['id'][0]:.3f}"
V["S2_OOD"]     = f"{SM2['Static QKRR']['ood'][0]:.3f}"
V["S2_STI"]     = f"{SM2['Static QKRR (intercept)']['ood'][0]:.3f}"
V["S2_INT_DROP"]= f"{abs(P2['static_int_vs_static_ood']['mean']):.3f}"
V["S2_INT_MEAN_P"] = pn(H2["static_int_vs_mean_ood"])
V["S2_RATIO"]   = f"{R2['static_ood_over_id']:.2f}"
V["S2_MEAN"]    = f"{SM2['Mean predictor']['ood'][0]:.3f}"
V["S2_AD_OOD"]  = f"{SM2['Adaptive QKRR (plug-in)']['ood'][0]:.3f}"
V["S2_ADI_OOD"] = f"{SM2['Adaptive QKRR (plug-in, intercept)']['ood'][0]:.3f}"
V["S2_A2DI"]    = f"{SM2['Adaptive QKRR (plug-in, 2D CV, intercept)']['ood'][0]:.3f}"
V["S2_R2DI"]    = f"{SM2['RBF (standardized, 2D CV, intercept)']['ood'][0]:.3f}"
V["S2_R2DI_PD"] = f"${f3(P2['rbf2di_vs_adaptive2di_ood']['mean'])}$"
V["S2_R2DI_P"]  = pn(H2["rbf2di_vs_adaptive2di_ood"])
V["S2_F2DI"]    = f"{SM2['RFF (standardized, 2D CV, intercept)']['ood'][0]:.3f}"
V["S2_F2DI_P"]  = pn(H2["rff2di_vs_adaptive2di_ood"])
V["S2_GBS"]     = f"{SM2['XGBoost (standardized)']['ood'][0]:.3f}"
V["S2_GBS_PD"]  = f"${f3(P2['xgbstd_vs_adaptive2di_ood']['mean'])}$"
V["S2_GBS_P"]   = pn(H2["xgbstd_vs_adaptive2di_ood"])
V["S2_BV_BIAS_L9"] = f"{BV2['results']['1e-09']['bias2']:.3f}"
V["S2_BV_VAR_L9"]  = f"{BV2['results']['1e-09']['var']:.3f}"
V["S2_BV_BIAS_L3"] = f"{BV2['results']['0.001']['bias2']:.3f}"
V["S2_BV_VAR_L3"]  = f"{BV2['results']['0.001']['var']:.3f}"
V["S2_BV_NTEST"]   = f"{BV2['n_test']:,}"
V["S2_DSD"]     = f"{P2['dsd_vs_static_ood']['mean']:.3f}"
V["S2_DSD_OOD"] = f"{SM2['DSD']['ood'][0]:.3f}"
V["S2_RG_ID"]   = f"{SM2['Ridge (standardized)']['id'][0]:.3f}"
V["S2_RG_OOD"]  = f"{SM2['Ridge (standardized)']['ood'][0]:.3f}"
i3 = LB["lams"].index(1e-3)
V["S2_L3"], V["S2_LAMBEST"] = f"{LB['id_mse'][i3]:.3f}", f"{LB['best']:.3f}"

assert P2["rbf2di_vs_adaptive2di_ood"]["mean"] > 0 and H2["rbf2di_vs_adaptive2di_ood"] < 0.05
assert P2["rff2di_vs_adaptive2di_ood"]["mean"] > 0 and H2["rff2di_vs_adaptive2di_ood"] < 0.05
assert P2["xgbstd_vs_adaptive2di_ood"]["mean"] < 0

# =============================================================== Tables
def cell(S, a, col, d=3):
    s = S[al[a]]; return f"${s[col][0]:.{d}f}\\pm{s[col][1]:.{d}f}$" if col in s else "--"
def num(S, a, col, d=3):
    s = S[al[a]]; return f"{s[col][0]:.{d}f}" if col in s else "--"
TT = lambda k: f"\\quad + TT, $k={k}$"
gbt_lab = V["GBT_SHORT"]

rows_main = [
    ("z", "Zero predictor"), ("mn", "Mean predictor"), "mid",
    ("st", "Static QKRR ($c=1$, uncentered)"),
    ("sti", "Static QKRR ($c=1$, intercept)"),
    ("t60", TT(60)), ("t10", TT(10)), ("t4", TT(4)),
    ("scv", "Static QKRR, 1D CV bandwidth"),
    ("s2di", "Static QKRR, 2D CV (intercept)"),
    ("sor", "Static QKRR, oracle bandwidth$^\\dagger$"), "mid",
    ("ad", "Adaptive QKRR (plug-in $\\hat\\sigma$)"),
    ("adi", "Adaptive QKRR (plug-in, intercept)"),
    ("ao", "Adaptive QKRR (oracle $\\sigma$)"),
    ("acv", "Adaptive QKRR (plug-in), 1D CV"),
    ("a2di", "Adaptive QKRR (plug-in), 2D CV (intercept)"), "mid",
    ("rr", "RBF (raw)"), ("rri", "RBF (raw, intercept)"),
    ("rs", "RBF (standardized)"),
    ("r2di", "RBF (standardized), 2D CV (intercept)"), "mid",
    ("fr", "RFF (raw, $D=256$)"), ("fri", "RFF (raw, intercept)"),
    ("fs", "RFF (standardized)"),
    ("f2di", "RFF (standardized), 2D CV (intercept)"), "mid",
    ("gbr", f"{gbt_lab} (raw)"),
    ("gbs", f"{gbt_lab} (standardized)"),
]

L = ["\\begin{table}[tbp]", "\\centering\\small\\setlength{\\tabcolsep}{4pt}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lccccc}", "\\toprule",
     "Model & ID MSE & OOD MSE & $\\tau_{\\rm rms}$ (OOD) & $\\tau_{\\max}$ (OOD) & $\\|\\hat f\\|_{\\RKHS}$ \\\\", "\\midrule"]
for r in rows_main:
    if r == "mid": L.append("\\midrule"); continue
    a, lab = r
    L.append(f"{lab} & {cell(SM, a, 'id')} & {cell(SM, a, 'ood')} & {num(SM, a, 'rms_ood')} & {num(SM, a, 'max_ood')} & {num(SM, a, 'rkhs', 2)} \\\\")
L += ["\\bottomrule", "\\end{tabular}}",
      "\\caption{Setting~1 benchmark ($n=8$, $N=" + V["NTR"] + "$, scale ratio " + V["SIGTEST"] + ", " + V["NSEED"] + " seeds, default $\\lambda=10^{-3}$, $(\\alpha,\\beta)=(0.9,0.55)$; mean $\\pm$ s.d.\\ over seeds). TT: truncated Tikhonov; 2D CV tunes bandwidth and $\\lambda$ jointly via 5-fold CV. $\\tau_{\\rm rms}=(\\text{mean of }K^2)^{1/2}$ and $\\tau_{\\max}=$ mean over test points of $\\max_i K(x,x_i)$ on the OOD sample. $^\\dagger$Oracle bandwidth chosen on OOD labels (not a valid estimator). DSD and linear ridge are in \\cref{app:filters}.}",
      "\\label{tab:main}", "\\end{table}"]
V["T_MAIN"] = "\n".join(L)

plab = [
    ("adaptive_vs_static_ood", "Adaptive (plug-in) $-$ Static, OOD"),
    ("adaptive_vs_static_id", "Adaptive (plug-in) $-$ Static, ID"),
    ("static_int_vs_static_ood", "Static (intercept) $-$ Static (uncentered), OOD"),
    ("static_int_vs_mean_ood", "Static (intercept) $-$ Mean predictor, OOD"),
    ("adaptive_int_vs_static_int_ood", "Adaptive (plug-in, int.) $-$ Static (int.), OOD"),
    ("plugin_vs_oracle_sigma_ood", "Adaptive (plug-in) $-$ Adaptive (oracle $\\sigma$), OOD"),
    ("tt60_vs_static_ood", "TT $k=60$ $-$ Static, OOD"),
    ("tt10_vs_static_ood", "TT $k=10$ $-$ Static, OOD"),
    ("tt4_vs_static_ood", "TT $k=4$ $-$ Static, OOD"),
    ("cvbw_vs_static_ood", "Static (1D CV bw) $-$ Static, OOD"),
    ("oraclebw_vs_static_ood", "Static (oracle bw) $-$ Static, OOD"),
    ("adaptive_vs_oraclebw_ood", "Adaptive (plug-in) $-$ Static (oracle bw), OOD"),
    ("rbfstd_vs_adaptive_ood", "RBF (std.) $-$ Adaptive (plug-in), OOD, untuned"),
    ("rbf2di_vs_adaptive2di_ood", "RBF (std., 2D CV, int.) $-$ Adaptive (2D CV, int.), OOD"),
    ("rff2di_vs_adaptive2di_ood", "RFF (std., 2D CV, int.) $-$ Adaptive (2D CV, int.), OOD"),
    ("xgbstd_vs_adaptive2di_ood", f"{gbt_lab} (std.) $-$ Adaptive (2D CV, int.), OOD"),
]
assert [k for k, _ in plab] == PK

def ptable(PR, HH, cap, lab):
    L = ["\\begin{table}[tbp]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lcccc}", "\\toprule",
         "Contrast (first $-$ second) & Mean difference & 95\\% interval & First better & Holm $p$ \\\\", "\\midrule"]
    for k, l_ in plab:
        d = PR[k]
        L.append(f"{l_} & ${f3(d['mean'])}$ & $[{f3(d['lo'])},\\,{f3(d['hi'])}]$ & {d['wins']}/{d['n']} & {pf(HH[k])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\caption{" + cap + "}", "\\label{" + lab + "}", "\\end{table}"]
    return "\n".join(L)

common = f"negative values favour the first model; $95\\%$ $t$-intervals ({V['DF']} d.f.); \\emph{{Holm $p$}}: two-sided paired-$t$ $p$-value adjusted by Holm's step-down procedure over the {len(PK)} contrasts of this table."
V["T_PAIRED"] = ptable(R["paired"], H1, "Paired differences in test MSE across the " + V["NSEED"] + " seeds of \\cref{tab:main}; " + common, "tab:paired")
V["T_SET2P"]  = ptable(R2["paired"], H2, "Paired differences in test MSE across the " + V["NSEED"] + " seeds of \\cref{tab:set2} (Setting~2); " + common, "tab:set2p")

L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{lcc}", "\\toprule", "Model & ID MSE & OOD MSE \\\\", "\\midrule"]
for r in rows_main:
    if r == "mid": L.append("\\midrule"); continue
    a, l_ = r; L.append(f"{l_} & {cell(SM2, a, 'id')} & {cell(SM2, a, 'ood')} \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      "\\caption{Setting~2 (well-specified target $g_0^{\\rm rkhs}$), same protocol and parameters as \\cref{tab:main}; " + V["NSEED"] + " seeds, mean $\\pm$ s.d.\\ over seeds.}",
      "\\label{tab:set2}", "\\end{table}"]
V["T_SET2"] = "\n".join(L)

# Robustness table
rbm = {"st": "Static QKRR", "sti": "Static QKRR (intercept)", "t60": "TT k=60", "t10": "TT k=10", "t4": "TT k=4",
       "ad": "Adaptive QKRR (plug-in)", "adi": "Adaptive QKRR (plug-in, intercept)", "ao": "Adaptive QKRR (oracle)"}
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{lcc}", "\\toprule", "Model & ID MSE & OOD MSE \\\\", "\\midrule"]
for a, lab in (("st", "Static QKRR"), ("sti", "Static QKRR (intercept)"), ("t60", TT(60)), ("t10", TT(10)), ("t4", TT(4)),
               ("ad", "Adaptive QKRR (plug-in $\\hat\\sigma$)"), ("adi", "Adaptive QKRR (plug-in, intercept)"), ("ao", "Adaptive QKRR (oracle $\\sigma$)")):
    m = rbm[a]
    L.append(f"{lab} & ${R['robust'][m]['id'][0]:.3f}\\pm{R['robust'][m]['id'][1]:.3f}$ & ${R['robust'][m]['ood'][0]:.3f}\\pm{R['robust'][m]['ood'][1]:.3f}$ \\\\")
L += ["\\midrule", f"RBF (standardized), reference & {cell(SM, 'rs', 'id')} & {cell(SM, 'rs', 'ood')} \\\\", "\\bottomrule", "\\end{tabular}",
      "\\caption{Robustness on Setting~1 with $(\\alpha,\\beta)=(0.5,0.25)$ ($\\lambda=10^{-3}$, " + V["NSEED"] + " seeds, mean $\\pm$ s.d.\\ over seeds). The RBF row does not depend on $(\\alpha,\\beta)$.}",
      "\\label{tab:robust}", "\\end{table}"]
V["T_ROBUST"] = "\n".join(L)

# Dimension sweep table
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{cccccc}", "\\toprule",
     "$n$ & MC $\\E K^2$, $\\beta=0.25$ & $|\\Qset|/16^n$ & ratio & MC $\\E K_{\\rm sep}^2$ & $(3/8)^n$ \\\\", "\\midrule"]
for n_, e_, s_, le, ls_ in zip(pb["n"], pb["ent"], pb["sep"], pb["lim_ent"], pb["lim_sep"]):
    L.append(f"{n_} & {sci(e_[0], e_[1])} & {sci(le)} & {e_[0] / le:.2f} & {sci(s_[0], s_[1])} & {sci(ls_)} \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      "\\caption{Dimension sweep at $\\tilde\\sigma=10$ ($\\alpha=0.5$, $\\beta=0.25$; $60$ training points, $1500$ test points; $\\pm1$ s.e.\\ across test points).}",
      "\\label{tab:panelb}", "\\end{table}"]
V["T_PANELB"] = "\n".join(L)

# Limit law table
L = ["\\begin{table}[tbp]", "\\centering\\small\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{ccccccc}", "\\toprule",
     "$m$ & $|\\mathcal Q_m|$ & exact $|\\mathcal Q_m|/64^m$ & MC $\\E F(\\Omega)^m$ & MC $\\E K^m$, $\\tilde\\sigma=20$ & MC $\\E K^m$, $\\tilde\\sigma=80$ & MC $\\E K^m$, $\\tilde\\sigma=1$ \\\\", "\\midrule"]
for m_, d in M.items():
    L.append(f"{m_} & {d['count']} & {d['exact']:.5g} & ${pmse(d['mc_theta'], d['se_theta'])}$ & {d['mc_K']['20.0']:.5g} & {d['mc_K']['80.0']:.5g} & {d['mc_K']['1.0']:.4g} \\\\")
L += ["\\bottomrule", "\\end{tabular}}",
      "\\caption{Limit law at $n=3$, $(\\alpha,\\beta)=(0.9,0.55)$: exact moments $|\\mathcal Q_m|/64^m$ against Monte Carlo moments of $F(\\Omega)$ ($2\\times10^6$ draws; $\\pm1$ s.e.) and of $K(X,x')$ ($4\\times10^5$ Gaussian points per scale).}",
      "\\label{tab:law}", "\\end{table}"]
V["T_LAW"] = "\n".join(L)

# Crossover table
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{ccccc}", "\\toprule",
     "$\\beta$ & $\\beta\\tilde\\sigma^2$ & MC $\\E K^2$ & ratio to $(3/8)^6$ & ratio to $|\\Qset(0^+)|/16^6$ \\\\", "\\midrule"]
for b_, bs, m2, se in rows_cr:
    L.append(f"{b_:g} & {bs:g} & ${sci(m2, se)[1:-1]}$ & {m2 / qs:.3f} & {m2 / qe:.2f} \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      "\\caption{Crossover between product-kernel and entangled limits ($n=6$, $\\alpha=0.5$, $\\tilde\\sigma=8$, $40$ training points, $6\\times10^5$ test points with common random numbers; $\\pm1$ s.e.\\ across training points). $(3/8)^6=" + sci(qs)[1:-1] + "$, $|\\Qset(0^+)|/16^6=" + sci(qe)[1:-1] + "$ (where $|\\Qset(0^+)|:=|\\Qset(\\beta)|$ for any $\\beta>0$).}",
      "\\label{tab:cross}", "\\end{table}"]
V["T_CROSS"] = "\n".join(L)

# Haar table
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{ccccc}", "\\toprule",
     "$n$ & $|\\Qset(\\beta)|/16^n$ & Haar $2/(d(d+1))$ & ratio & $\\E K^2/(\\E K)^2$ \\\\", "\\midrule"]
for h in LL["haar"]:
    L.append(f"{h['n']} & {sci(h['q'])} & {sci(h['haar'])} & {h['ratio']:.2f} & {h['norm2']:.2f} \\\\")
L += ["\\bottomrule", "\\end{tabular}",
      "\\caption{Limiting second moment of the path-circuit kernel versus Haar-random fidelities ($d=2^n$); the last column is the normalised second moment $4^n|\\Qset(\\beta)|/16^n$.}",
      "\\label{tab:haar}", "\\end{table}"]
V["T_HAAR"] = "\n".join(L)

# Graph topology table
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lccccc}", "\\toprule",
     "Interaction graph $G$ ($n=8$) & $|E|$ & $|\\Qset(G)|$ & Exact $|\\Qset(G)|/16^8$ & MC $\\E K_G^2$ ($\\tilde\\sigma=64$) & Exact / Haar \\\\", "\\midrule"]
for r in GT["exact_table"]["8"]["rows"]:
    k = r["key"]; g_ = GT["n8_sweep"]["graphs"][k]
    L.append(f"{r['label']} & {r['n_edges']} & {r['Q0']:,} & {sci(r['limit'])} & {sci(g_['mc_mean'][-1], g_['mc_se'][-1])} & {r['ratio_haar']:.3f} \\\\")
L += ["\\midrule", f"Haar-random ($d=256$) & -- & -- & {sci(GT['exact_table']['8']['haar'])} & -- & 1.000 \\\\",
      "\\bottomrule", "\\end{tabular}}",
      "\\caption{Interaction-graph topology sweep at $n=8$ ($\\alpha=0.5$, $\\beta=0.25$; $50$ training points, $6000$ test points at $\\tilde\\sigma=64$, $\\pm1$ s.e.). Exact counts follow \\cref{prop:graphs}.}",
      "\\label{tab:graphs}", "\\end{table}"]
V["T_GRAPHS"] = "\n".join(L)

# Energy table (uncentered + intercepted decomposition)
def es(E, k, d=4, scale=1.0): return f"${E[k + '_mean'] * scale:.{d}f}\\pm{E[k + '_sd'] * scale:.{d}f}$"
cs_ = lambda E: (np.mean([r["c"] for r in E["seeds"]]), np.std([r["c"] for r in E["seeds"]], ddof=1))
def row(lab, k, d=4, scale=1.0): return f"{lab} & {es(E1, k, d, scale)} & {es(E2, k, d, scale)} \\\\"
def rowI(lab, k, d=4): return f"{lab} & {es(EI1, k, d)} & {es(EI2, k, d)} \\\\"

L = ["\\begin{table}[tbp]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lcc}", "\\toprule",
     "Quantity (static QKRR, $n=8$, $\\lambda=10^{-3}$) & Setting 1 & Setting 2 \\\\", "\\midrule",
     row("Label energy $\\|\\bm y\\|_{\\mu_N}^2$ (training)", "y_energy", 3),
     row("Uncentered asymptotic energy $\\bm a^\\top\\Ginf\\bm a$ (\\cref{thm:energy})", "asym"),
     row("\\quad constant part $c_{\\bm a}^2$", "c_sq"),
     row("\\quad orthogonal part $\\bm a^\\top\\Gperp\\bm a$", "perp"),
     row("Finite-scale OOD energy at $r=2.2$ (uncentered)", "finite_r22"),
     row("RKHS bound $2^{-n}\\|\\hat f\\|_{\\RKHS}^2$ (\\cref{prop:loewner}(3), realised)", "rkhs2", 4, 1 / 256),
     row("Bound $2^{-(n+2)}\\|\\hat f\\|_{\\RKHS}^2$ on $\\bm a^\\top\\Gperp\\bm a$ (realised)", "loewner_realised"),
     row("\\quad a-priori bound $\\|\\bm y\\|_{\\mu_N}^2/(16\\lambda2^n)$", "loewner_apriori"),
     row("Cauchy--Schwarz bound $N\\|\\bm a\\|^2|\\Qset|/16^n$", "cs_bound", 3),
     row("$\\lambda^{-2}$ bound $\\|\\bm y\\|_{\\mu_N}^2\\lambda^{-2}|\\Qset|/16^n$", "lam_bound", 1),
     "\\midrule",
     f"$\\E g_0$ & ${E1['Eg0']:.3f}$ & ${E2['Eg0']:.3f}$ \\\\",
     f"Risk $\\Var g_0$ of optimal constant & ${E1['Var_g0']:.3f}$ & ${E2['Var_g0']:.3f}$ \\\\",
     f"Uncentered limit constant $c_{{\\bm a}}$ & ${cs_(E1)[0]:.3f}\\pm{cs_(E1)[1]:.3f}$ & ${cs_(E2)[0]:.3f}\\pm{cs_(E2)[1]:.3f}$ \\\\",
     row("Uncentered asymptotic risk (\\cref{thm:orth})", "limit_mse", 3),
     "\\midrule",
     rowI("Intercepted fitted intercept $\\hat b$ \\eqref{eq:krr_int}", "b_hat", 3),
     rowI("Intercepted residual bias $(\\E g_0-\\hat b)^2$", "bias_sq", 4),
     rowI("Intercepted orthogonal noise $\\bm a^\\top\\Gperp\\bm a$", "perp", 4),
     rowI("Intercepted finite-scale risk at $r=2.2$ (noise-free)", "finite_r22_risk", 3),
     rowI("Intercepted asymptotic risk (\\cref{thm:orth})", "limit_mse", 3),
     "\\bottomrule", "\\end{tabular}}",
     "\\caption{Predictor energy and asymptotic risk decomposition for uncentered and intercepted static QKRR; mean $\\pm$ s.d.\\ over " + V["NSEED"] + " seeds. $\\E g_0$ and $\\Var g_0$ use $4\\times10^6$ Gaussian draws.}",
     "\\label{tab:energy}", "\\end{table}"]
V["T_ENERGY"] = "\n".join(L)

# Scale table
L = ["\\begin{table}[tbp]", "\\centering\\small", "\\begin{tabular}{crcrc}", "\\toprule",
     "& \\multicolumn{2}{c}{Setting 1} & \\multicolumn{2}{c}{Setting 2} \\\\",
     "$\\tilde\\sigma$ & energy / limit & risk & energy / limit & risk \\\\", "\\midrule"]
for i, s_ in enumerate(SC1["grid"]):
    assert s_ == SC2["grid"][i]
    L.append(f"{s_:g} & {SC1['energy_mean'][i] / SC1['limit_energy']:.2f} & ${SC1['risk_mean'][i]:.3f}\\pm{SC1['risk_se'][i]:.3f}$ & {SC2['energy_mean'][i] / SC2['limit_energy']:.2f} & ${SC2['risk_mean'][i]:.3f}\\pm{SC2['risk_se'][i]:.3f}$ \\\\")
L += ["\\midrule", f"limit & 1 & {SC1['limit_mse']:.3f} & 1 & {SC2['limit_mse']:.3f} \\\\",
      f"$\\Var g_0$ & & {SC1['mean_pred_mse']:.3f} & & {SC2['mean_pred_mse']:.3f} \\\\",
      "\\bottomrule", "\\end{tabular}",
      "\\caption{Mean predictor energy relative to mean $\\bm a^\\top\\Ginf\\bm a$, and mean risk $\\E(\\hat f-g_0)^2$ ($\\pm1$ s.e.\\ across the " + V["NSEED"] + " seed-level estimates, distinct from per-seed test-set Monte Carlo error), for uncentered static QKRR ($n=8$, $\\lambda=10^{-3}$); $6000$ test points per seed and scale. Underlying data of \\cref{fig:scale}.}",
      "\\label{tab:scale}", "\\end{table}"]
V["T_SCALE"] = "\n".join(L)

# Filter sensitivity table (Appendix A)
HF = holm({k: v["p"] for k, v in rowsF.items() if k != "Tikhonov"})
names = {"Tikhonov": "Tikhonov (static QKRR)", "trunc-Tik k=60": "TT, $k=60$", "trunc-Tik k=10": "TT, $k=10$",
         "trunc-Tik k=4": "TT, $k=4$", "TSVD tau=1e-4": "TSVD, $\\tau=10^{-4}$",
         "TSVD tau=1e-3": "TSVD, $\\tau=10^{-3}$", "TSVD tau=1e-2": "TSVD, $\\tau=10^{-2}$"}
for f_ in ("0.01", "0.001", "0.0001", "1e-06", "1e-08"):
    names[f"DSD floor={f_}"] = f"DSD, floor $10^{{{int(round(np.log10(float(f_))))}}}$"
L = ["\\begin{table}[!htbp]", "\\centering\\small\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lccccc}", "\\toprule",
     "Filter & ID MSE & OOD MSE & $\\Delta$ OOD vs.\\ Tikhonov [95\\% interval] & Holm $p$ & $\\bm a^\\top\\Ginf\\bm a$ \\\\", "\\midrule"]
for k, v in rowsF.items():
    dd = "--" if k == "Tikhonov" else f"${f3(v['d_ood'])}$ $[{f3(v['lo'])},\\,{f3(v['hi'])}]$"
    pp_ = "--" if k == "Tikhonov" else pf(HF[k])
    L.append(f"{names[k]} & {v['id']:.4f} & {v['ood']:.4f} & {dd} & {pp_} & {v['asym']:.5f} \\\\")
    if k in ("trunc-Tik k=4", "TSVD tau=1e-2"): L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}}",
      "\\caption{Filter sensitivity on Setting~1 (" + V["NSEED"] + " seeds, static QKRR, $\\lambda=10^{-3}$): TT (contractive), TSVD pseudo-inverse (not contractive), and DSD across floors $\\rho_{\\min}$. Holm-adjusted $p$-values over 11 contrasts.}",
      "\\label{tab:filt}", "\\end{table}"]
V["T_FILT"] = "\n".join(L)

# =============================================================== Fill template & copy figures
t = open("paper_template.tex").read()
keys = set(re.findall(r"@@(\w+)@@", t))
missing = keys - set(V)
assert not missing, f"Missing placeholders: {sorted(missing)}"
t = re.sub(r"@@(\w+)@@", lambda m_: V[m_.group(1)], t)

os.makedirs("out/paper/figures", exist_ok=True)
def copy_fig(fname, *src_dirs):
    for d in src_dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            shutil.copy(p, f"out/paper/figures/{fname}")
            return
    raise FileNotFoundError(f"Figure {fname} not found in {src_dirs}")

for f in ("fig_moments.png", "fig_benchmark.png", "fig_lambda.png"):
    copy_fig(f, "rep40_full/out/figures", "../paper/figures")
copy_fig("fig_scale.png", "out/figures", "../paper/figures")
copy_fig("fig_graphs.png", "out/figures", "../paper/figures")

open("out/paper/paper.tex", "w").write(t)
print("built; placeholders filled:", len(keys), "| unused V keys:", len(set(V) - keys))