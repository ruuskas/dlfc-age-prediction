"""Helper functions: scaling, cross-validation folds and statistics."""

import csv
import re

import numpy as np
from scipy import stats


def min_max_scale(arr):
    """Min-max scale the non-zero entries of arr to [0, 1], in place.

    The zeros (the empty triangle and diagonal of the FC matrices) stay
    zero. Returns arr.
    """
    nonzero_mask = ~np.isclose(arr, 0)
    arr_nonzero = arr[nonzero_mask]
    arr_min = np.min(arr_nonzero)
    arr_max = np.max(arr_nonzero)
    if arr_max - arr_min == 0:
        return np.zeros(arr.shape)
    arr[nonzero_mask] = (arr_nonzero - arr_min) / (arr_max - arr_min)
    return arr


# Nested cross-validation folds shared by the DL and ML models: one 12-fold
# partition of the subjects. Each fold is the outer test set once; the other
# 11 folds are the inner folds (training/validation, DL early stopping, ML
# grid search).
N_FOLDS = 12
SPLIT_SEED = 1


def subject_order(fn, n_subjects, create=False):
    """Load the fixed random subject order used for the TFRecords.

    The subjects in included_subjects.csv are sorted by age, so the DL data
    is written in this shuffled order. With create=True, a new order is made
    and saved if none exists yet (only dl_02 should do this).
    """
    path = fn.tfr_subject_order
    if path.exists():
        perm = np.load(path)
        if len(perm) != n_subjects:
            raise ValueError(f"{path} has {len(perm)} subjects, expected "
                             f"{n_subjects}. Delete it and rerun dl_02.")
        return perm
    if not create:
        raise FileNotFoundError(f"{path} not found. Run "
                                "dl_02_create_tfrecord_file.py first.")
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_subjects)
    np.save(path, perm)
    print(f"Saved new subject order to {path}")
    return perm


def fold_positions(n_subjects, n_folds=N_FOLDS):
    """Contiguous folds over the shuffled subject order.

    Returns n_folds arrays of positions in the shuffled data. Fold sizes match
    mneflow's _split_indices, so leftover subjects (if n_subjects is not
    divisible by n_folds) are not used.
    """
    fold_size = n_subjects // n_folds
    return [np.arange(i * fold_size, (i + 1) * fold_size)
            for i in range(n_folds)]


def outer_split_positions(n_subjects, outer_fold):
    """Inner folds and outer test fold as positions in the shuffled data.

    Returns
    -------
    inner : list of np.ndarray
        The N_FOLDS - 1 folds other than outer_fold, in order.
    outer : np.ndarray
        The outer test fold.
    """
    folds = fold_positions(n_subjects)
    if not 0 <= outer_fold < len(folds):
        raise ValueError(f"outer_fold must be in 0..{len(folds) - 1}, got "
                         f"{outer_fold}")
    inner = [f for i, f in enumerate(folds) if i != outer_fold]
    return inner, folds[outer_fold]


def outer_split(fn, n_subjects, outer_fold):
    """Like outer_split_positions, as subject indices (rows of
    included_subjects.csv), using the saved subject order."""
    perm = subject_order(fn, n_subjects)
    inner, outer = outer_split_positions(n_subjects, outer_fold)
    return [perm[pos] for pos in inner], perm[outer]


def outer_data_id(data_id, outer_fold):
    """Name of the TFRecords of one outer fold of a dataset."""
    return f"{data_id}_outer{outer_fold:02d}"


def corrected_ttest(scores_a, scores_b, test_train_ratio=None):
    """Nadeau & Bengio (2003) corrected resampled t-test for CV scores.

    Compares two models evaluated on the same CV folds. The folds share
    training data, so the fold scores are not independent and a plain paired
    t-test is too liberal; the variance of the fold differences is inflated
    by n_test / n_train to account for this.

    Parameters
    ----------
    scores_a, scores_b : array-like, shape (n_folds,)
        Per-fold scores of the two models, paired by fold.
    test_train_ratio : float, optional
        n_test / n_train of one fold. Defaults to 1 / (n_folds - 1), the
        ratio for K-fold CV.

    Returns
    -------
    t : float
        Corrected t statistic (positive if scores_a is larger on average).
    p : float
        Two-sided p-value with n_folds - 1 degrees of freedom.
    """
    diff = np.asarray(scores_a, float) - np.asarray(scores_b, float)
    k = len(diff)
    if test_train_ratio is None:
        test_train_ratio = 1 / (k - 1)
    var = np.var(diff, ddof=1)
    t = diff.mean() / np.sqrt((1 / k + test_train_ratio) * var)
    p = 2 * stats.t.sf(np.abs(t), df=k - 1)
    return t, p


def corrected_ttest_summary(scores_a, scores_b, test_train_ratio=None,
                            confidence=0.95):
    """corrected_ttest with the details of the test and effect sizes.

    Returns a dict with:
    - n_folds, df (n_folds - 1), test_train_ratio
    - mean_a, mean_b, sd_a, sd_b: mean and SD (ddof=1) of each model's fold
      scores
    - mean_diff (a - b), sd_diff: mean and SD of the fold differences
    - se_corrected: the Nadeau & Bengio standard error of mean_diff,
      sqrt((1 / n_folds + test_train_ratio) * sd_diff**2)
    - ci_low, ci_high: confidence interval of mean_diff from the corrected
      standard error and the t distribution with df degrees of freedom
    - t, p: as corrected_ttest
    - cohens_d: mean_diff / sqrt((sd_a**2 + sd_b**2) / 2), the difference in
      units of the average SD of the two models' fold scores (d_av)
    - cohens_dz: mean_diff / sd_diff, the paired-samples d (d_z). The fold
      scores share training data, so this is descriptive only and tends to
      be large when the two models vary together across folds.
    """
    a = np.asarray(scores_a, float)
    b = np.asarray(scores_b, float)
    diff = a - b
    k = len(diff)
    if test_train_ratio is None:
        test_train_ratio = 1 / (k - 1)
    t, p = corrected_ttest(a, b, test_train_ratio)
    sd_a, sd_b, sd_diff = (np.std(x, ddof=1) for x in (a, b, diff))
    se = np.sqrt((1 / k + test_train_ratio) * sd_diff ** 2)
    half_width = stats.t.ppf(0.5 + confidence / 2, df=k - 1) * se
    return {
        "n_folds": k, "df": k - 1, "test_train_ratio": test_train_ratio,
        "mean_a": a.mean(), "mean_b": b.mean(), "sd_a": sd_a, "sd_b": sd_b,
        "mean_diff": diff.mean(), "sd_diff": sd_diff, "se_corrected": se,
        "ci_low": diff.mean() - half_width, "ci_high": diff.mean() + half_width,
        "t": t, "p": p,
        "cohens_d": diff.mean() / np.sqrt((sd_a ** 2 + sd_b ** 2) / 2),
        "cohens_dz": diff.mean() / sd_diff,
    }


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input).

    The k-th smallest p-value is multiplied by (m - k + 1), m the number of
    tests; the adjusted values are made non-decreasing in that order and
    capped at 1. Controls the family-wise error rate like Bonferroni, and
    rejects at least as many hypotheses.
    """
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * p[i])
        adjusted[i] = min(running_max, 1.0)
    return adjusted


def dl_validation_mae(fn, model_id, data_id, run_idx):
    """Mean validation MAE of the inner models of one DL run, from the
    run's mneflow log (NaN if missing). fn: FileNames; data_id: the run's
    name in FileNames.dl_run_dir (the outer-fold data id).

    The models are trained with loss MAE and no regularization (dl_01), so
    the logged validation losses (cv_losses) are the inner models' MAEs.
    """
    run_dir = fn.dl_run_dir(model_id, data_id, run_idx)
    logs = list((run_dir / "models").glob("*_log.csv"))
    if len(logs) != 1:
        print(f"Warning: expected one mneflow log for {model_id}, {data_id}, "
              f"run {run_idx}, found {len(logs)}")
        return np.nan
    with open(logs[0], newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.nan
    # The last row is the latest training (a rerun appends a row)
    last = rows[-1]
    if last.get("loss") != "MAE":
        print(f"Warning: {logs[0]} has loss {last.get('loss')}, not MAE")
        return np.nan
    # e.g. "[7.4, 7.2]" or "[np.float64(7.4), ...]"
    losses = [float(x) for x in re.findall(
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
        last["cv_losses"].replace("np.float64", ""))]
    if len(losses) != N_FOLDS - 1:
        print(f"Warning: {logs[0]} has {len(losses)} validation losses, "
              f"expected {N_FOLDS - 1}")
    return np.mean(losses) if losses else np.nan
