#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compile the data into TFRecord files for nested cross-validation of the
deep learning models.

The subjects are split into utils.N_FOLDS (12) folds. For each outer fold k,
a separate set of TFRecords (data id utils.outer_data_id(data_id, k)) holds
fold k as the holdout (outer test) set and the other 11 folds as the inner
CV folds. dl_03 trains one outer fold per call (one array task each).

The subjects are put in a fixed random order (saved to
FileNames.tfr_subject_order) and the folds are contiguous blocks of that order,
so the folds are random subsets of subjects (included_subjects.csv is sorted by
age). All datasets and the ML models (utils.outer_split) use the same folds.
mneflow (the ruuskas/mneflow fork) also writes the training records in random
order.

The FC values are the per-subject min-max scaled matrices of fc_02
(..._minmax_scaled_12folds). AEC and wPLI as separate channels
(..._aec_cat_wpli_...): the min-max scaled AEC and wPLI stacked along the
frequency axis: 32 AEC + 32 wPLI = 64 channels.

By default all datasets in config.data_ids and all outer folds are built.
Use --data-ids and --outer-folds to build only some of them, e.g. the dummy
data from make_dummy_data.py:
    python dl_02_create_tfrecord_file.py --data-ids dummy_12folds
"""

import argparse

import mneflow
import numpy as np

from config import analysis_root, data_ids
from filenames import FileNames
from utils import N_FOLDS, outer_data_id, outer_split_positions, subject_order

parser = argparse.ArgumentParser(description="Create TFRecord files.")
parser.add_argument("--data-ids", nargs="+", default=data_ids,
                    choices=data_ids, metavar="DATA_ID",
                    help="Datasets to build (default: all in config.data_ids)")
parser.add_argument("--outer-folds", nargs="+", type=int,
                    default=list(range(N_FOLDS)), metavar="K",
                    help=f"Outer folds to build (default: all, 0..{N_FOLDS - 1})")
args = parser.parse_args()

fn = FileNames(analysis_root)
labels = np.load(fn.ages_all_subjects)
n_subjects = len(labels)

# Fixed random subject order, created once so every rebuild uses the same one
perm = subject_order(fn, n_subjects, create=True)


for data_id in args.data_ids:
    print("Loading data for data_id:", data_id)
    if data_id.startswith("dummy"):
        data = np.load(fn.dummy_fc_data)
        y = np.load(fn.dummy_ages)
        # The dummy ages must be the real ages in the same subject order
        if not np.array_equal(y, labels):
            raise ValueError("Dummy ages do not match the real ages in "
                             f"{fn.ages_all_subjects}. Rerun "
                             "make_dummy_data.py.")
    else:
        y = labels
        sensor_space = data_id.startswith("sensor")
        if "aec_cat_wpli" in data_id:
            # AEC and wPLI stacked as channels: AEC, then wPLI
            metrics = ("aec", "wpli")
        elif "wpli_wpli" in data_id:
            metrics = ("wpli",)
        elif "aec_aec" in data_id:
            metrics = ("aec",)
        else:
            raise ValueError(f"Invalid data_id: {data_id}")
        parts = [np.load(fn.fc_data(m, m, sensor_space=sensor_space))
                 for m in metrics]
        data = parts[0] if len(parts) == 1 else np.concatenate(parts, -1)
        del parts
    if len(data) != n_subjects:
        raise ValueError(f"{data_id} has {len(data)} subjects, expected "
                         f"{n_subjects}.")
    data = data[perm]
    y = y[perm]

    for outer_fold in args.outer_folds:
        # Inner folds first, the outer test fold last: produce_tfrecords
        # uses the last fold of the split as the holdout set
        inner, outer = outer_split_positions(n_subjects, outer_fold)
        fold_data_id = outer_data_id(data_id, outer_fold)
        print("Making TFRecord files for", fold_data_id)
        import_opt = dict(
            path=fn.tfr_dir,  # path where TFR files will be saved
            data_id=fold_data_id,  # name of TFRecords files
            fs=1,
            input_type='fconn',
            target_type='float',
            scale=False,  # apply baseline_scaling
            crop_baseline=False,  # remove baseline interval after scaling
            n_folds=N_FOLDS - 1,  # inner folds; +1 holdout fold
            overwrite=True,
            segment=False,
            test_set='holdout')
        # mneflow pops folds from this list, so pass a fresh copy every time
        split = [[f.copy() for f in inner] + [outer.copy()]]
        mneflow.produce_tfrecords((data, y), predefined_split=split,
                                  **import_opt)
    del data
    print("TFRecord files created for data_id:", data_id)
