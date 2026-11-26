"""Run standard machine learning models (ridge regression, SVR, random forest,
gradient boosting) on functional connectivity features to predict age.

Nested cross-validation on the same folds as the DL models (utils.outer_split):
for each of the 12 outer folds, the hyperparameters are chosen by grid search
over the same 11 inner folds as the DL models use, and the outer fold is
predicted by the average of the 11 inner models at the best hyperparameters
(the ensemble, as for DL). The model refitted on all 11 inner folds is also
evaluated, as a sensitivity analysis.

Each model is: StandardScaler + PCA on the FC features (graph features, if
used, are passed through), then a final StandardScaler (or none) and the
regressor. The PCA fraction is one of the grid parameters. The scaler and PCA
are fitted only on the data each model is trained on.

FC values: the per-subject min-max scaled connections, the same input as
the DL models; the StandardScaler then z-scores each connection x frequency
(or band) feature with the training set's statistics.

The grid search is equivalent to GridSearchCV over that pipeline, but the
scaler and PCA are fitted once per training set instead of once per parameter
combination: PCA with a variance fraction computes the full decomposition and
keeps its first k components, so the PCA fitted at the largest fraction
contains the components of every smaller fraction (k from the same rule as
sklearn's PCA). The grid then only refits the final scaler and regressor on
the reduced data.
"""

import argparse
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import xarray as xr

from config import analysis_root
from filenames import FileNames
from utils import N_FOLDS, outer_split

# PCA: fraction of variance kept (a grid parameter)
PCA_N_COMPONENTS = [0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.95, 0.99]
PCA_PARAM = "preprocess__fc__pca__n_components"
MODEL_NAMES = ["ridge", "svr", "rf", "gbr"]


def make_regressor(model_name, fold_ix):
    """The regressor and its hyperparameter grid."""
    if model_name == "ridge":
        regressor = Ridge()
        model_grid = {"model__alpha": np.geomspace(1e-3, 1e5, 120)}
    elif model_name == "svr":
        regressor = SVR()
        # Includes the defaults (C=1, gamma='scale', epsilon=0.1).
        model_grid = {
            "model__C": np.geomspace(1, 1e3, 13),
            "model__kernel": ["rbf"],
            "model__gamma": ["scale"] + list(np.geomspace(1e-4, 1e-1, 7)),
            "model__epsilon": [0.1],
        }
    elif model_name == 'rf':
        from sklearn.ensemble import RandomForestRegressor
        regressor = RandomForestRegressor(criterion="squared_error",
                                          random_state=fold_ix,
                                          n_estimators=500)
        # The grid reaches the natural limits (all features, leaves of 1,
        # no depth limit)
        model_grid = {
            "model__max_features": [0.3, 0.5, 1.0],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_depth": [None, 10],
        }
    elif model_name == 'gbr':
        from sklearn.ensemble import GradientBoostingRegressor
        regressor = GradientBoostingRegressor(loss="absolute_error",
                                              n_estimators=300,
                                              random_state=fold_ix)
        model_grid = {
            "model__learning_rate": [0.03, 0.1, 0.2],
            "model__max_depth": [2, 3, 4, 6],
            "model__min_samples_leaf": [5, 10, 20, 40],
            "model__subsample": [0.5, 0.7],
        }
    else:
        raise ValueError(f"Invalid model name: {model_name}. "
                         f"Must be one of {MODEL_NAMES}.")
    return regressor, model_grid


def make_param_grid(model_name, model_grid):
    """Grid over the PCA fraction, the final scaler and the model."""
    if model_name in ["ridge", "svr"]:
        scaler_options = [StandardScaler(), "passthrough"]
    else:
        scaler_options = [StandardScaler()]
    return {
        PCA_PARAM: PCA_N_COMPONENTS,
        "scaler": scaler_options,
        **model_grid,
    }


class Reduced:
    """Scaler + PCA fitted on one training set, and that set reduced.

    The PCA is fitted at the largest fraction; k[fraction] is the number of
    components sklearn's PCA(n_components=fraction) would keep on the same
    data, which are the first ones.
    """

    def __init__(self, X_train, n_fc_features):
        self.n_fc = n_fc_features
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=max(PCA_N_COMPONENTS))
        fc = self.scaler.fit_transform(X_train[:, :self.n_fc])
        self.Z_train = self.pca.fit_transform(fc)
        self.G_train = X_train[:, self.n_fc:]
        cumsum = np.cumsum(self.pca.explained_variance_ratio_)
        self.k = {}
        for fraction in PCA_N_COMPONENTS:
            k = int(np.searchsorted(cumsum, fraction, side="right") + 1)
            if k > self.pca.n_components_:
                raise RuntimeError(f"PCA fraction {fraction} needs {k} "
                                   "components, more than were computed")
            self.k[fraction] = k

    def transform(self, X):
        """(PCA scores, graph features) of new data."""
        fc = self.scaler.transform(X[:, :self.n_fc])
        return self.pca.transform(fc), X[:, self.n_fc:]


def features(Z, G, k):
    """Model input: the first k PCA components, then the graph features."""
    return np.hstack([Z[:, :k], G])


def make_head(regressor, params):
    """Final scaler + regressor with the given grid parameters (unfitted)."""
    head = Pipeline([("scaler", StandardScaler()), ("model", regressor)])
    head_params = {k: v for k, v in params.items() if k != PCA_PARAM}
    # Clone the parameter values (e.g. the scaler object), as GridSearchCV does
    return clone(head).set_params(**clone(head_params, safe=False))


def inner_mae(regressor, params, splits):
    """Mean validation MAE over the inner splits for one parameter set."""
    maes = []
    for split in splits:
        k = split["k"][params[PCA_PARAM]]
        head = make_head(regressor, params)
        head.fit(features(split["Z_train"], split["G_train"], k),
                 split["y_train"])
        y_pred = head.predict(features(split["Z_val"], split["G_val"], k))
        maes.append(mean_absolute_error(split["y_val"], y_pred))
    return np.mean(maes)


def fit_outer_fold(X_train, y_train, X_test, inner_splits, regressor,
                   param_grid, n_fc_features, n_jobs=-1):
    """Nested CV for one outer fold.

    inner_splits: (train, validation) positions within X_train.
    Returns the best parameters, their mean inner MAE, the number of PCA
    components of the refit model, and the ensemble and refit predictions
    for X_test.
    """
    # Only the reduced data is kept (and sent to the grid workers): the
    # fitted PCA holds a components x features matrix, which can be large
    splits = []
    for train, val in inner_splits:
        reduced = Reduced(X_train[train], n_fc_features)
        Z_val, G_val = reduced.transform(X_train[val])
        Z_test, G_test = reduced.transform(X_test)
        splits.append({"k": reduced.k,
                       "Z_train": reduced.Z_train, "G_train": reduced.G_train,
                       "y_train": y_train[train],
                       "Z_val": Z_val, "G_val": G_val, "y_val": y_train[val],
                       "Z_test": Z_test, "G_test": G_test})
        del reduced

    # Grid search. Like GridSearchCV: the best is the lowest mean validation
    # MAE, the first in grid order on ties.
    candidates = list(ParameterGrid(param_grid))
    scores = Parallel(n_jobs=n_jobs)(
        delayed(inner_mae)(regressor, params, splits) for params in candidates)
    best = int(np.argmin(scores))
    best_params = candidates[best]
    fraction = best_params[PCA_PARAM]

    # Ensemble: the inner models at the best parameters, averaged
    inner_preds = []
    for split in splits:
        k = split["k"][fraction]
        head = make_head(regressor, best_params)
        head.fit(features(split["Z_train"], split["G_train"], k),
                 split["y_train"])
        inner_preds.append(
            head.predict(features(split["Z_test"], split["G_test"], k)))
    y_ensemble = np.mean(inner_preds, axis=0)

    # Refit on all inner folds (sensitivity analysis)
    reduced = Reduced(X_train, n_fc_features)
    k = reduced.k[fraction]
    head = make_head(regressor, best_params)
    head.fit(features(reduced.Z_train, reduced.G_train, k), y_train)
    y_refit = head.predict(features(*reduced.transform(X_test), k))

    return {"best_params": best_params, "inner_mae": scores[best],
            "n_pca_components": k,
            "y_ensemble": y_ensemble, "y_refit": y_refit}


def inner_positions(inner):
    """(train, validation) positions within the concatenated inner folds."""
    bounds = np.cumsum([0] + [len(f) for f in inner])
    n = bounds[-1]
    splits = []
    for k in range(len(inner)):
        val = np.arange(bounds[k], bounds[k + 1])
        splits.append((np.setdiff1d(np.arange(n), val), val))
    return splits


def main():
    parser = argparse.ArgumentParser(
        description="Train ridge, SVR, random forest or gradient boosting "
                    "models.")
    parser.add_argument('model_name', type=str, choices=MODEL_NAMES,
                        help="Name of the model to train.")
    parser.add_argument("metric", type=str, choices=["wpli", "aec"],
                        help="Functional connectivity metric to use.")
    parser.add_argument("--use-graph-features", action="store_true",
                        help="Use graph features in addition to the flat FC "
                             "features.")
    parser.add_argument("--sensor-space", action="store_true",
                        help="Use sensor space features instead of source "
                             "space.")
    parser.add_argument("--use-all-freqs", action="store_true",
                        help="Use all frequencies instead of canonical "
                             "frequency bands.")
    args = parser.parse_args()
    model_name = args.model_name
    metric = args.metric
    use_graph_features = args.use_graph_features
    sensor_space = args.sensor_space

    # Use all frequencies instead of canonical frequency bands if specified
    if args.use_all_freqs:
        metric = f"{metric}_freqs"

    # Load features and labels
    fn = FileNames(analysis_root)
    y = pd.read_csv(fn.included_subjects, header=0, index_col=0)["age"].values
    X_fc = xr.open_dataarray(fn.con_features(metric, sensor_space=sensor_space),
                             engine="netcdf4")
    X_fc = X_fc.stack(
        feature=("fband", "connection")
    ).transpose("subject", "feature").values
    n_fc_features = X_fc.shape[1]

    if use_graph_features:
        X_graph = xr.open_dataarray(
            fn.graph_features(metric, sensor_space=sensor_space),
            engine="netcdf4")
        X_graph = X_graph.stack(
            feature=("fband", "metric")
        ).transpose("subject", "feature").values
        # FC columns first, graph columns after: Reduced relies on this
        # ordering.
        X = np.hstack((X_fc, X_graph))
    else:
        X = X_fc

    results = pd.DataFrame(columns=["best_params", "n_pca_components",
                                    "inner_mae",
                                    "mse_test", "r2_test", "mae_test",
                                    "mse_refit", "r2_refit", "mae_refit"])
    print(f"Training {model_name} model with {metric} features "
          f"{'including graph features ' if use_graph_features else ''}"
          f"in {'sensor space' if sensor_space else 'source space'}...")
    predictions = []
    start_time = time.time()
    for fold_ix in range(N_FOLDS):
        print(f"    Outer fold {fold_ix + 1}/{N_FOLDS}...")
        inner, test_ix = outer_split(fn, len(y), fold_ix)
        train_ix = np.concatenate(inner)
        regressor, model_grid = make_regressor(model_name, fold_ix)
        res = fit_outer_fold(
            X[train_ix], y[train_ix], X[test_ix], inner_positions(inner),
            regressor, make_param_grid(model_name, model_grid), n_fc_features)
        y_test = y[test_ix]
        y_test_pred, y_refit_pred = res["y_ensemble"], res["y_refit"]

        predictions.append(pd.DataFrame({
            "subject": test_ix, "outer_fold": fold_ix, "age": y_test,
            "pred_ensemble": y_test_pred, "pred_refit": y_refit_pred}))
        results.loc[fold_ix] = {
            "best_params": res["best_params"],
            "n_pca_components": res["n_pca_components"],
            "inner_mae": res["inner_mae"],
            "mse_test": mean_squared_error(y_test, y_test_pred),
            "r2_test": r2_score(y_test, y_test_pred),
            "mae_test": mean_absolute_error(y_test, y_test_pred),
            "mse_refit": mean_squared_error(y_test, y_refit_pred),
            "r2_refit": r2_score(y_test, y_refit_pred),
            "mae_refit": mean_absolute_error(y_test, y_refit_pred),
        }
    print("Training completed in "
          f"{(time.time() - start_time) / 60:.2f} minutes.")
    numeric = results.select_dtypes(include="number")
    results.loc["mean"] = numeric.mean()
    results.loc["std"] = numeric.std()

    # Pooled over all subjects (each is in exactly one outer test fold)
    pred_df = pd.concat(predictions).sort_values("subject")
    results.loc["pooled"] = pd.Series({
        "mse_test": mean_squared_error(pred_df["age"], pred_df["pred_ensemble"]),
        "r2_test": r2_score(pred_df["age"], pred_df["pred_ensemble"]),
        "mae_test": mean_absolute_error(pred_df["age"],
                                        pred_df["pred_ensemble"]),
        "mse_refit": mean_squared_error(pred_df["age"], pred_df["pred_refit"]),
        "r2_refit": r2_score(pred_df["age"], pred_df["pred_refit"]),
        "mae_refit": mean_absolute_error(pred_df["age"], pred_df["pred_refit"]),
    })

    results_path = fn.ml_results(model_name, metric, sensor_space=sensor_space,
                                 use_graph_features=use_graph_features)
    results.to_csv(results_path)
    pred_df.to_csv(str(results_path).replace(".csv", "_predictions.csv"),
                   index=False)
    print("Results saved to CSV at: ", results_path)
    print("Done!")


if __name__ == "__main__":
    main()
