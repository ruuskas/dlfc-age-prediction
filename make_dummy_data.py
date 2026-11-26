"""Create dummy FC data with a trivial mapping to subject age.

Every (90, 90, 32) sample is the subject's min-max normalized age broadcast
over the whole tensor, plus optional Gaussian noise. Matrices are symmetric
with a zero diagonal, like the real combined matrices. A working deep
learning pipeline should reach (near) perfect age prediction on this data;
if it can't, the bug is in the pipeline, not in the data.

Saved to a separate "dummy_fc_data" folder so the real data is never
overwritten. To train on it:
    python make_dummy_data.py
    python dl_02_create_tfrecord_file.py --data-ids dummy_12folds
    python dl_03_train_dl_models.py <model_name> <index of dummy_12folds> <run_idx>
"""

import numpy as np
import pandas as pd

from config import analysis_root
from filenames import FileNames

N_NODES = 90
N_FREQS = 32
NOISE_SD = 0.0   # 0.0 = perfectly trivial; try 0.05-0.2 for a noisy version
SEED = 42

fn = FileNames(analysis_root)
rng = np.random.default_rng(SEED)

participants = pd.read_csv(fn.included_subjects, header=0, index_col=0)
ages = participants["age"].to_numpy(dtype=float)
n_subjects = len(ages)
assert n_subjects == 576, f"Expected 576 subjects, got {n_subjects}"

# Age scaled to [0, 1]; this is the value every entry of a sample is built from
age_norm = (ages - ages.min()) / (ages.max() - ages.min())

# (n_subjects, 1, 1, 1) broadcast to (n_subjects, N_NODES, N_NODES, N_FREQS)
shape = (n_subjects, N_NODES, N_NODES, N_FREQS)
data = np.broadcast_to(age_norm[:, None, None, None], shape).astype(np.float32)

if NOISE_SD > 0:
    noise = rng.normal(0, NOISE_SD, size=shape).astype(np.float32)
    # Symmetrize the noise so each matrix is symmetric
    noise = (noise + noise.transpose(0, 2, 1, 3)) / 2
    data = data + noise
else:
    data = data.copy()  # broadcast_to returns a read-only view

# Zero diagonal, as in the real connectivity matrices
diag = np.arange(N_NODES)
data[:, diag, diag, :] = 0.0

np.save(fn.dummy_fc_data, data)
np.save(fn.dummy_ages, ages)  # raw ages (same as real labels)

print(f"Saved {data.shape} {data.dtype} to {fn.dummy_data_dir}")
print(f"Size: {data.nbytes / 1e9:.2f} GB")
print(f"Ages: min={ages.min():.1f}, max={ages.max():.1f}")