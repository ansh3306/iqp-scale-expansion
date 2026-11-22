# Random-Phase Limits of Quadratic IQP Fidelity Kernels under Gaussian Scale Expansion

Code, datasets, precomputed results, and LaTeX source for:

> Ansh Droch, *Random-Phase Limits of Quadratic IQP Fidelity Kernels under Gaussian Scale Expansion: Exact Moments, Predictor Energy and Asymptotic Risk* (2026).

## Structure
- `paper/`: assembled `paper.tex`, compiled `paper.pdf`, and `figures/`.
- `data/`: 40-seed synthetic datasets for Setting 1 (misspecified) and Setting 2 (well-specified RKHS).
- `results/`: precomputed JSON outputs for all tables and figures.
- `code/`: statevector simulations, theory verifiers, plotting scripts, and paper build pipeline (`parts/`, `build_paper.py`, `assemble.sh`).

## Quick Reproduction
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Rebuild paper.pdf from precomputed results (~5 s):
cd code && bash assemble.sh

# Or regenerate all datasets, experiments, figures, and paper.pdf from scratch:
bash run_all.sh
```
