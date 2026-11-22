"""Generate the 40-seed Setting-1 dataset with the supplied generator (seeds 1000..1039; the first ten coincide with the supplied
synthetic_scale_shift.npz up to floating-point rounding).  Usage: python3 make_dataset_40.py <out.npz>
Only the generator function is imported; the (network-dependent) financial-data part of extract_dataset.py is NOT run."""
import sys, numpy as np
from extract_dataset import generate_synthetic_scale_shift_dataset
D = generate_synthetic_scale_shift_dataset(n_seeds=40)
np.savez_compressed(sys.argv[1], **D); print("saved", sys.argv[1], D["X_train"].shape)
