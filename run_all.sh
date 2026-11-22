#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/code"

python3 make_dataset_40.py
python3 make_rkhs_dataset.py
python3 verify_theory.py
python3 check_relative_error.py
python3 check_limit_law.py
python3 crossover.py
python3 check_finite_G.py
python3 check_graphs.py
python3 graph_topology_sweep.py
python3 run_experiments.py
python3 energy_check.py
python3 energy_check_intercept.py
python3 scale_curve.py
python3 scale_lambda.py
python3 make_scale_figure.py
python3 filter_sensitivity.py
python3 setting_a.py
python3 lambda_best_setting2.py
bash assemble.sh
