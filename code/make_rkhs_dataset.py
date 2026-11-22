"""Setting 2 (well-specified target): same covariates / plug-in scales as the supplied benchmark, new labels
y = g0_RKHS(z) + N(0, 0.05^2),  g0_RKHS(z) = n^{-1/2} sum_j cos(2 a z_j + 2 b z_j (z_{j-1}+z_{j+1})),  z_0 = z_{n+1} = 0, (a,b)=(0.9,0.55).
Usage: python3 make_rkhs_dataset.py synthetic_scale_shift.npz synthetic_scale_shift_rkhs.npz"""
import sys, numpy as np
S = np.load(sys.argv[1], allow_pickle=True); a, b = 0.9, 0.55
def g0(Z):
    n = Z.shape[1]; P = np.concatenate([np.zeros((len(Z), 1)), Z, np.zeros((len(Z), 1))], 1)
    return np.sum(np.cos(2 * a * Z + 2 * b * Z * (P[:, :-2] + P[:, 2:])), 1) / np.sqrt(n)
D = {k: S[k] for k in S.files}
ns = S["X_train"].shape[0]
for k in ("y_train", "y_id", "y_ood"): D[k] = np.zeros_like(S[k])
for s in range(ns):
    rng = np.random.default_rng(2000 + s)
    for X, Y, sg in (("X_train", "y_train", "sigma_train"), ("X_id", "y_id", "sigma_train"), ("X_ood", "y_ood", "sigma_test")):
        Z = S[X][s] / float(S[sg][0])
        D[Y][s] = g0(Z) + rng.normal(0.0, 0.05, size=len(Z))
np.savez_compressed(sys.argv[2], **D)
print("saved", sys.argv[2], {k: D[k].shape for k in ("y_train", "y_id", "y_ood")})
