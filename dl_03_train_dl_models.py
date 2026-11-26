"""Train one DL model on one outer fold of the nested cross-validation.

Each call trains the 11 inner-fold models of one (model, dataset, outer fold)
with early stopping on their inner validation fold, and saves their
predictions for the outer test fold and their average (the ensemble) to
FileNames.dl_predictions. Each inner model's weights are saved too
(mneflow's fold_weights_path), for --no-train and --occlusion.
sh/train_dl_models_{source,sensor}.sh run all combinations as array jobs.

For a trained SymmetricModel (m2_sym3d):
- --no-train recomputes the input covariance of each inner model from its
  validation fold, and extracts the standardized row-col spatial and
  frequency patterns of the 11 inner models and their ROIs
  (pattern_utils.roi_labels) to FileNames.dl_run_patterns
  (sh/extract_patterns.sh).
- --occlusion predicts the outer test fold with the trained inner models
  (no retraining) while the connections of a parcel set are occluded
  (replaced by their mean over the outer training subjects): the ROIs and
  N_OCCLUSION_RANDOM random sets of the same size.
  Saves the ensemble's MAE and R^2 per set to
  FileNames.dl_occlusion_results (sh/occlusion.sh).
"""

import argparse
import json
import os

import dill
import mneflow
from mneflow.fc_models import Conv3DModel, WeightedSum3dModel, SymmetricModel
import tensorflow as tf
import numpy as np

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from config import analysis_root, models, data_ids
from filenames import FileNames
from pattern_utils import (N_OCCLUSION_RANDOM, OCCLUSION_SEED,
                           ROI_PERCENTILE, SEED_INDEX, STANDARDIZED, occlude,
                           random_sets, roi_labels)
from utils import N_FOLDS, outer_data_id, outer_split

parser = argparse.ArgumentParser(description="Run DL models for a given set of "
                                 "hyperparameters and data.")
parser.add_argument('model_name', type=str,
                    help="Name of the model to run (e.g., 'm3_conv3d', "
                    "m2_sym3d', 'm1_depthwise).")
parser.add_argument('dataset_idx', type=int,
                    help="Index of the dataset to use")
parser.add_argument('outer_fold', type=int,
                    help=f"Outer fold to use as the test set (0-{N_FOLDS - 1})")
parser.add_argument('run_idx', type=int,
                    help="Index of the run to execute (for different random "
                         "seeds)")
parser.add_argument('--no-train', dest='train', action='store_false',
                    default=True)
parser.add_argument('--occlusion', action='store_true', default=False,
                    help="Occlusion analysis of the trained model (no "
                         "training): occlude the ROIs and random sets of "
                         "the same size in the outer test fold")

args = parser.parse_args()

N_EPOCHS = 500

model_name = args.model_name
dataset_idx = args.dataset_idx
outer_fold = args.outer_fold
run_idx = args.run_idx
if args.occlusion and not args.train:
    raise ValueError("Use --occlusion alone (it doesn't train)")
train = args.train and not args.occlusion
if model_name not in models:
    raise ValueError(f"Invalid model name: {model_name}. Must be one of: "
                     f"{models}")
if not train and model_name != "m2_sym3d":
    raise ValueError("Patterns and occlusion are implemented for "
                     "m2_sym3d (SymmetricModel) only")

# Load hyperparameters from JSON file
fn = FileNames(analysis_root)
hyperparam_file = fn.hyperparam_file(model_name)
with open(hyperparam_file, 'r') as f:
    hyperparameters = json.load(f)

# Select the hyperparameters for the specified run
hyperparameters = hyperparameters[run_idx]
if hyperparameters['model_id'] != model_name:
    raise ValueError(f"Model ID in hyperparameters "
                     f"({hyperparameters['model_id']}) "
                     f"does not match the specified model name ({model_name}).")
params = dict(
    nonlin=tf.nn.relu,
    stride=1,
    l1_scope=[],
    l2_scope=[],
    l2_lambda=0.,
    model_id=model_name,
    trainable_pointwise_kernel=True
)
hyperparameters.update(params)

# The following hyperparameters are specific to sensor space data
if "sensor" in data_ids[dataset_idx]:
    hyperparameters.update(dict(
        stddev=0.15,
        dropout=0.2
    ))

print(f"Training with hyperparameters: {hyperparameters}")

# Import data and labels from TFRecord files
data_id = outer_data_id(data_ids[dataset_idx], outer_fold)
import_opt = dict(
    path=fn.tfr_dir,
    data_id=data_id,  # TFRecords of this outer fold (dl_02)
    fs=1,
    input_type='fconn',
    target_type='float',
    scale=False,
    crop_baseline=False,
    scale_interval=None,
    n_folds=N_FOLDS - 1,  # inner folds
    overwrite=False,
    segment=False,
    test_set='holdout'
)
# Own folder for each run.
run_dir = fn.dl_run_dir(model_name, data_id, run_idx)
if train:
    meta = mneflow.produce_tfrecords(None, **import_opt)
else:
    # This run's metadata, saved by mneflow after training
    if not (run_dir / f"{data_id}_meta.pkl").exists():
        raise FileNotFoundError(f"No trained model in {run_dir}. Train it "
                                "first (without --no-train).")
    meta = mneflow.load_meta(str(run_dir), data_id=data_id)
    # Disable mneflow metadata writing to avoid overwriting the trained model's
    # metadata.
    meta.save = lambda *args, **kwargs: None
meta.data['path'] = str(run_dir)
meta.update(model_specs=hyperparameters)
dataset = mneflow.Dataset(meta, train_batch=hyperparameters['batch_size'])

# Build model
if model_name == "m1_depthwise":
    model = WeightedSum3dModel(meta=meta, dataset=dataset, specs_prefix=True)
elif model_name == "m2_sym3d":
    model = SymmetricModel(meta=meta, dataset=dataset, specs_prefix=True)
elif model_name == "m3_conv3d":
    model = Conv3DModel(meta=meta, dataset=dataset, specs_prefix=True)
else:
    raise ValueError(f"Invalid model name: {model_name}. Must be one of: "
                     f"{models}")


def build(m):
    """Compile model m with the loss and metric of the hyperparameters."""
    if hyperparameters['loss'] == 'MAE':
        m.build(
            learn_rate=hyperparameters['learn_rate'],
            loss='MAE',
            metrics='RootMeanSquaredError',
        )
    elif hyperparameters['loss'] == 'MSE':
        m.build(
            learn_rate=hyperparameters['learn_rate'],
            loss='MSE',
            metrics='MAE',
        )
    else:
        raise ValueError(f"Invalid loss function: {hyperparameters['loss']}. "
                         f"Must be one of: ['MAE', 'MSE']")


def save_predictions(m, m_meta, predictions_file):
    """Save the inner-fold models' predictions for the outer test fold, and
    their average (the ensemble).

    The test samples come in the order of m_meta.data['test_fold']
    (positions in the shuffled subject order).
    """
    ages = np.load(fn.ages_all_subjects)
    _, outer_subjects = outer_split(fn, len(ages), outer_fold)
    test_positions = np.asarray(m_meta.data['test_fold'])
    subjects = np.load(fn.tfr_subject_order)[test_positions]
    if not np.array_equal(np.sort(subjects), np.sort(outer_subjects)):
        raise RuntimeError("The test set does not match outer fold "
                           f"{outer_fold}; rebuild the TFRecords (dl_02).")
    predictions = pd.DataFrame({'subject': subjects, 'age': ages[subjects]})
    for fold, fold_pred in enumerate(m.cv_test_predictions):
        if not np.allclose(np.ravel(fold_pred['y_true']), ages[subjects]):
            raise RuntimeError("Test predictions are not in test_fold "
                               "order")
        predictions[f'pred_inner{fold:02d}'] = np.ravel(fold_pred['y_pred'])
    inner_cols = [c for c in predictions if c.startswith('pred_inner')]
    predictions['pred_ensemble'] = predictions[inner_cols].mean(axis=1)
    predictions.to_csv(predictions_file, index=False)
    print("Saved the outer-fold predictions to", predictions_file)


def load_patterns():
    patterns_file = fn.dl_run_patterns(model_name, data_id, run_idx)
    if not patterns_file.exists():
        raise FileNotFoundError(f"No {patterns_file}; extract the patterns "
                                "first (--no-train).")
    with open(patterns_file, 'rb') as f:
        return dill.load(f)


def roi_parcels():
    """Parcel indices of the ROIs (standardized row-col)."""
    labels = load_patterns()['roi_labels']
    if STANDARDIZED not in labels:
        raise ValueError("No standardized row-col ROIs in patterns.pkl: "
                         "extract the patterns with the current code "
                         "(--no-train)")
    return np.asarray(labels[STANDARDIZED])


def random_parcel_sets(n_sets):
    """n_sets random parcel sets of the size of the ROIs, the same for
    every call (seeded by dataset and outer fold, pattern_utils.SEED_INDEX)."""
    seed = (SEED_INDEX[data_ids[dataset_idx]], outer_fold, OCCLUSION_SEED)
    return random_sets(meta.data['n_seq'], len(roi_parcels()), n_sets,
                       seed=seed)


def load_records(paths, batch=48):
    """Inputs and targets of TFRecord files, in file order."""
    n = sum(1 for _ in tf.data.TFRecordDataset(paths))
    # Not shuffled; repeats, so take the batches that cover the files once
    data = dataset._build_dataset(paths, split=False, train_batch=batch)
    X, y = [], []
    for X_batch, y_batch in data.take(int(np.ceil(n / batch))):
        X.append(X_batch.numpy())
        y.append(np.ravel(y_batch.numpy()))
    return np.concatenate(X), np.concatenate(y)


def occlusion_analysis():
    """Scores of the ensemble on the outer test fold with each parcel set
    occluded (see the module docstring); saved to
    FileNames.dl_occlusion_results."""
    # The weights of each inner model (saved during training)
    weight_files = [model.fold_weights_path(k) for k in range(N_FOLDS - 1)]
    missing = [f for f in weight_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"No weights of {len(missing)} inner models "
                                f"(e.g. {missing[0]}); retrain the run.")

    # Outer test fold, in the order of meta.data['test_fold']
    X_test, y_test = load_records(dataset.h_params['test_paths'])
    ages = np.load(fn.ages_all_subjects)
    _, outer_subjects = outer_split(fn, len(ages), outer_fold)
    subjects = np.load(fn.tfr_subject_order)[
        np.asarray(meta.data['test_fold'])]
    if (not np.array_equal(np.sort(subjects), np.sort(outer_subjects))
            or not np.allclose(y_test, ages[subjects])):
        raise RuntimeError("The test records don't match outer fold "
                           f"{outer_fold}; rebuild the TFRecords (dl_02).")
    # Occlusion value: the mean over the outer training subjects
    fill = load_records(dataset.h_params['train_paths'])[0].mean(0)

    sets = {'none': ('none', np.array([], int))}
    sets[STANDARDIZED] = (STANDARDIZED, roi_parcels())
    for k, parcels in enumerate(random_parcel_sets(N_OCCLUSION_RANDOM)):
        sets[f'{STANDARDIZED}_random{k:02d}'] = (f'{STANDARDIZED}_random',
                                                 parcels)

    preds = np.zeros((len(sets), len(weight_files), len(y_test)))
    for m, weight_file in enumerate(weight_files):
        model.km.load_weights(weight_file)
        for s, (_, parcels) in enumerate(sets.values()):
            X = occlude(X_test, parcels, fill)
            preds[s, m] = np.ravel(model.km(X, training=False).numpy())
    rows = []
    for s, (name, (kind, parcels)) in enumerate(sets.items()):
        ensemble = preds[s].mean(0)
        rows.append({
            'set': name, 'kind': kind, 'n_parcels': len(parcels),
            'parcels': ' '.join(map(str, parcels)),
            'mae': mean_absolute_error(y_test, ensemble),
            'r2': r2_score(y_test, ensemble),
            'mae_inner_mean': np.mean([mean_absolute_error(y_test, p)
                                       for p in preds[s]]),
            'n_models': len(weight_files), 'n_test': len(y_test),
            'fill': 'train_mean'})
    results = pd.DataFrame(rows)
    out_file = fn.dl_occlusion_results(model_name, data_id, run_idx)
    results.to_csv(out_file, index=False)
    print(results.groupby('kind', sort=False)[['n_parcels', 'mae', 'r2']].mean()
          .round(3).to_string())
    print("Saved occlusion results to", out_file)


build(model)
if args.occlusion:
    occlusion_analysis()
elif train:
    # The 11 inner models, with their test predictions and weights
    model.train(n_epochs=N_EPOCHS, eval_step=hyperparameters['iterations'],
                early_stopping=hyperparameters['early_stop'], mode='cv',
                collect_patterns=True, store_test_predictions=True,
                save_fold_weights=True)
    save_predictions(model, meta,
                     fn.dl_predictions(model_name, data_id, run_idx))
else:
    # The trained model saved by mneflow (last inner fold).
    model.km.load_weights(os.path.join(model.model_path,
                                       model.model_name + '.h5'))
    model.cv_patterns = meta.patterns
    model.meta = meta
    # The input covariance of each inner model.
    model.recompute_input_covariance()
    # Standardized row-col patterns.
    combined = model.extract_combined_patterns()
    patterns = model.extract_patterns(
        standardized=dict(pointwise=combined['pointwise_standardized'],
                          pair_sd=combined['pair_sd']))
    standardized_patterns = {key: dict(patterns[key]) for key in
                             ('spatial_patterns', 'freq_patterns',
                              'freq_inds', 'comp_inds')}
    labels, averages = roi_labels(standardized_patterns['spatial_patterns'],
                                  percentile=ROI_PERCENTILE)
    patterns_file = fn.dl_run_patterns(model_name, data_id, run_idx)
    with open(patterns_file, 'wb') as f:
        dill.dump({'standardized_patterns': standardized_patterns,
                   'average_pattern': averages,
                   'roi_labels': labels,
                   'percentile': ROI_PERCENTILE}, f)
    print("Saved patterns and ROI labels to", patterns_file)
    for name, inds in labels.items():
        print(f"  {name}: {len(inds)} parcels")
