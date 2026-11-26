"""Collect the nested cross-validation results of the DL and ML models into
results_runs, results_folds and results_summary CSVs.

All models use the same 12 outer folds (utils.outer_split). For each outer
fold, the outer test subjects are predicted by the average of the 11 inner
models (the ensemble); the fold scores (MAE, RMSE, R²) are computed from these
predictions. For ML, the scores of the model refitted on all inner folds are
also collected (mae_refit), as a sensitivity analysis.

For DL, mae_validation is the mean validation MAE of the 11 inner models (each
on its inner validation fold, the loss mneflow logs as cv_losses). Early
stopping uses these folds, so it is an optimistic estimate; compare it with
mae to see how much.

The DL and ML models use the same per-subject min-max scaled FC; the
outputs are FileNames.results_folds etc. (results_folds_mlminmax.csv).
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import FC_LABELS, analysis_root
from filenames import FileNames
from utils import N_FOLDS, dl_validation_mae, outer_data_id

fn = FileNames(analysis_root)

DL_FEATURES = {"m1_depthwise": "Depthwise",
               "m2_sym3d": "Symmetric",
               "m3_conv3d": "3D Convolution"}
ML_MODELS = {"ridge": "Ridge", "svr": "SVR", "rf": "RF", "gbr": "GBR"}
LEVELS = ["Sensor", "Source"]
FOLD_COLUMNS = ["fold", "mae_folds", "rmse_folds", "r2_folds",
                "mae_refit_folds", "mae_validation_folds"]


def scores(y_true, y_pred):
    return (mean_absolute_error(y_true, y_pred),
            np.sqrt(mean_squared_error(y_true, y_pred)),
            r2_score(y_true, y_pred))


def row(model, fc, features, level, run, folds, mae, rmse, r2, mae_pooled,
        mae_refit=None, mae_refit_pooled=np.nan, mae_validation=None):
    """One results row: means over folds plus the per-fold arrays."""
    mae_refit = (np.full(len(folds), np.nan) if mae_refit is None
                 else np.asarray(mae_refit, float))
    mae_validation = (np.full(len(folds), np.nan) if mae_validation is None
                      else np.asarray(mae_validation, float))
    return {"model": model, "fc": fc, "features": features, "level": level,
            "run": run, "n_folds": len(folds),
            "mae": np.mean(mae), "rmse": np.mean(rmse), "r2": np.mean(r2),
            "mae_pooled": mae_pooled,
            "mae_refit": (np.nan if np.isnan(mae_refit).all()
                          else np.mean(mae_refit)),
            "mae_refit_pooled": mae_refit_pooled,
            "mae_validation": (np.nan if np.isnan(mae_validation).all()
                               else np.nanmean(mae_validation)),
            "fold": np.asarray(folds), "mae_folds": np.asarray(mae),
            "rmse_folds": np.asarray(rmse), "r2_folds": np.asarray(r2),
            "mae_refit_folds": mae_refit,
            "mae_validation_folds": mae_validation}


records = []

# DL results: one predictions CSV per model, dataset, outer fold and run
# (dl_03), with the outer test subjects' ensemble predictions
n_dl = 0
for model_id, features in DL_FEATURES.items():
    # dl_03's run_idx indexes this list, one entry per run
    with open(fn.hyperparam_file(model_id)) as f:
        n_runs = len(json.load(f))
    for level in LEVELS:
        for fc_key, fc in FC_LABELS.items():
            data_id = f"{level.lower()}_{fc_key}_minmax_scaled_12folds"
            for run_idx in range(n_runs):
                folds, maes, rmses, r2s, pooled = [], [], [], [], []
                val_maes = []
                for outer_fold in range(N_FOLDS):
                    path = fn.dl_predictions(
                        model_id, outer_data_id(data_id, outer_fold), run_idx)
                    if not path.exists():
                        continue
                    pred = pd.read_csv(path)
                    mae, rmse, r2 = scores(pred["age"], pred["pred_ensemble"])
                    val_maes.append(dl_validation_mae(
                        fn, model_id, outer_data_id(data_id, outer_fold),
                        run_idx))
                    folds.append(outer_fold)
                    maes.append(mae)
                    rmses.append(rmse)
                    r2s.append(r2)
                    pooled.append(pred)
                name = f"{model_id}, {data_id}, run {run_idx}"
                if not folds:
                    print(f"Warning: no DL results for {name}")
                    continue
                if len(folds) < N_FOLDS:
                    missing = sorted(set(range(N_FOLDS)) - set(folds))
                    print(f"Warning: {name} is missing outer folds {missing}")
                pooled = pd.concat(pooled)
                mae_pooled = mean_absolute_error(pooled["age"],
                                                 pooled["pred_ensemble"])
                records.append(row("DL", fc, features, level, run_idx + 1,
                                   folds, maes, rmses, r2s, mae_pooled,
                                   mae_validation=val_maes))
                n_dl += 1
print("Number of DL results collected:", n_dl)

# ML results, one CSV per model/metric/features/level (ml_02). Per-fold rows
# have integer indices; "mean", "std" and "pooled" are summary rows.
n_ml = 0
for model_key, model in ML_MODELS.items():
    for metric in ["wpli", "aec"]:
        fc = FC_LABELS[f"{metric}_{metric}"]
        for all_freqs in [False, True]:
            metric_str = f"{metric}_freqs" if all_freqs else metric
            for use_graph in [False, True]:
                features = "FC + Graph" if use_graph else "FC"
                if all_freqs:
                    features += " (all freqs)"
                for level in LEVELS:
                    path = fn.ml_results(model_key, metric_str,
                                         sensor_space=level == "Sensor",
                                         use_graph_features=use_graph)
                    if not path.exists():
                        print(f"Warning: no ML results at {path.name}")
                        continue
                    df = pd.read_csv(path, index_col=0)
                    is_fold = df.index.astype(str).str.fullmatch(r"\d+")
                    folds = df[is_fold].copy()
                    folds.index = folds.index.astype(int)
                    folds = folds.sort_index()
                    if len(folds) < N_FOLDS:
                        print(f"Warning: {path.name} has only {len(folds)} "
                              "outer folds")

                    def col(name):
                        return pd.to_numeric(folds[name],
                                             errors="coerce").to_numpy(float)

                    pooled = df.loc["pooled"]
                    records.append(row(
                        model, fc, features, level, "N/A",
                        folds.index.to_numpy(), col("mae_test"),
                        np.sqrt(col("mse_test")), col("r2_test"),
                        float(pooled["mae_test"]),
                        mae_refit=col("mae_refit"),
                        mae_refit_pooled=float(pooled["mae_refit"])))
                    n_ml += 1
print("Number of ML results collected:", n_ml)

if not records:
    raise SystemExit("No results found, nothing saved.")
results = pd.DataFrame(records)
results.to_csv(fn.results_runs, index=False)

results_folds = results.explode(FOLD_COLUMNS, ignore_index=True)
results_folds = results_folds.drop(
    columns=["n_folds", "mae", "rmse", "r2", "mae_pooled", "mae_refit",
             "mae_refit_pooled", "mae_validation"])
results_folds[FOLD_COLUMNS] = results_folds[FOLD_COLUMNS].astype(float)
results_folds["fold"] = results_folds["fold"].astype(int)
results_folds.to_csv(fn.results_folds, index=False)

stats = ["mean", "std", "median", "min", "max"]
summary = results_folds.groupby(["model", "fc", "features", "level"]).agg({
    "mae_folds": stats, "rmse_folds": stats, "r2_folds": stats,
    "mae_refit_folds": stats, "mae_validation_folds": stats,
}).sort_values(by=("mae_folds", "mean"))
summary.to_csv(fn.results_summary)
print(summary[[("mae_folds", "mean"), ("mae_validation_folds", "mean"),
               ("mae_refit_folds", "mean")]]
      .round(2).to_string())
