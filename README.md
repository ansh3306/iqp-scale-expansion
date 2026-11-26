# Random-Phase Limits of Quadratic IQP Fidelity Kernels under Gaussian Scale Expansion

Code, synthetic datasets, precomputed summaries, raw per-seed benchmark CSVs, and LaTeX source for:

> Ansh Droch, *Random-Phase Limits of Quadratic IQP Fidelity Kernels under Gaussian Scale Expansion: Exact Moments, Predictor Energy and Asymptotic Risk* (2026).

## Structure
- `paper/`: assembled `paper.tex`, compiled `paper.pdf`, and `figures/`.
- `data/`: 40-seed synthetic datasets used in all reported experiments (`synthetic_scale_shift_40.npz` for Setting 1; `synthetic_scale_shift_rkhs_40.npz` for Setting 2).
- `results/`: precomputed JSON summaries, raw per-seed benchmark CSVs (`rep40_full/benchmark_raw_*.csv`, `run_rkhs40/benchmark_raw_*.csv`), and `environment.json`.
- `code/`: exact statevector simulations, theory verifiers, plotting scripts, and paper build pipeline (`parts/`, `build_paper.py`, `assemble.sh`). Note: `code/make_dataset_40.py` imports only the synthetic generator from `code/extract_dataset.py`; the real-financial-data loader in `code/extract_dataset.py` is unused.

## Quick Reproduction
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Rebuild paper.pdf from archived results (~5 s):
cd code && bash assemble.sh

# Regenerate all synthetic datasets, experiments, figures, and paper.pdf from scratch:
bash run_all.sh
```
