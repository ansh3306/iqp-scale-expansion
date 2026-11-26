#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/code"

mkdir -p "$ROOT/data" out/figures rep40_full run_rkhs40

# 1. Regenerate 40-seed synthetic datasets (Setting 1 and Setting 2)
python3 make_dataset_40.py ../data/synthetic_scale_shift_40.npz
python3 make_rkhs_dataset.py ../data/synthetic_scale_shift_40.npz ../data/synthetic_scale_shift_rkhs_40.npz

# 2. Theory checks and exact/MC sweeps
python3 verify_theory.py
python3 check_relative_error.py
python3 check_graphs.py
python3 check_finite_G.py
python3 check_limit_law.py
python3 crossover.py
python3 graph_topology_sweep.py

# 3. Energy, scale-curve, filter sensitivity, Setting A, and lambda diagnostics
python3 energy_check.py ../data/synthetic_scale_shift_40.npz mis out/energy40_mis.json
python3 energy_check.py ../data/synthetic_scale_shift_rkhs_40.npz rkhs out/energy40_rkhs.json
python3 energy_check_intercept.py ../data/synthetic_scale_shift_40.npz mis out/energy40_intercept_mis.json
python3 energy_check_intercept.py ../data/synthetic_scale_shift_rkhs_40.npz rkhs out/energy40_intercept_rkhs.json
python3 scale_curve.py ../data/synthetic_scale_shift_40.npz mis out/energy40_mis.json out/scale_curve_mis.json
python3 scale_curve.py ../data/synthetic_scale_shift_rkhs_40.npz rkhs out/energy40_rkhs.json out/scale_curve_rkhs.json
python3 scale_lambda.py ../data/synthetic_scale_shift_40.npz out/scale_lambda.json
python3 make_scale_figure.py
python3 filter_sensitivity.py ../data/synthetic_scale_shift_40.npz out/filter_sens.json
python3 setting_a.py ../data/synthetic_scale_shift_40.npz out/setting_a.json
python3 lambda_best_setting2.py ../data/synthetic_scale_shift_rkhs_40.npz out/lambda_best.json
python3 check_bias_variance_s2.py ../data/synthetic_scale_shift_rkhs_40.npz out/bias_variance_s2.json

# 4. Main 40-seed benchmarks (Setting 1 full; Setting 2 main + paired contrasts)
(cd rep40_full && python3 ../run_experiments.py ../../data/synthetic_scale_shift_40.npz)
(cd run_rkhs40 && QK_MAIN_ONLY=1 python3 ../run_experiments.py ../../data/synthetic_scale_shift_rkhs_40.npz)

# 5. Assemble and compile paper.pdf
bash assemble.sh
