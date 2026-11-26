"""Baseline that predicts the mean training age, in the nested cross-validation.

Mirrors the DL and ML procedure: for each outer fold, the 11 inner "models"
predict the mean age of their inner training folds, and the outer-fold
prediction is the average of these (the ensemble).
"""

import numpy as np
import pandas as pd

from filenames import FileNames
import config
from utils import N_FOLDS, outer_split


fn = FileNames(config.analysis_root)
ages = np.load(fn.ages_all_subjects)

maes = []
for outer_fold in range(N_FOLDS):
    inner, outer = outer_split(fn, len(ages), outer_fold)
    inner_means = [
        np.mean(ages[np.concatenate([f for i, f in enumerate(inner)
                                     if i != val_ix])])
        for val_ix in range(len(inner))]
    prediction = np.mean(inner_means)
    maes.append(np.mean(np.abs(ages[outer] - prediction)))

# Per-fold rows, then "mean" and "std" summary rows (as in the ml_02 results)
results = pd.DataFrame({"fold": np.arange(N_FOLDS), "mae_folds": maes})
mean, std = results["mae_folds"].mean(), results["mae_folds"].std()
results = pd.concat([results, pd.DataFrame(
    {"fold": ["mean", "std"], "mae_folds": [mean, std]})], ignore_index=True)
print(f"Dummy model MAE over {N_FOLDS} outer folds: {mean:.2f} ± {std:.2f}")
results.to_csv(fn.dummy_model_results, index=False)
