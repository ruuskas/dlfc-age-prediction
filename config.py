"""Set global configuration variables."""

from pathlib import Path

import numpy as np

# Directory paths
prefix = Path("/m/nbe/scratch/restmeg")
bids_dir = prefix / "data/camcan-bids"  # Cam-CAN, BIDS
source_data_dir = bids_dir / "processed/analysis/"
subjects_dir = bids_dir / "derivatives/recon"
analysis_root = prefix / "dlfc_age"

# Parcellation
source_parc = "aparc_nimeg"

# The frequency grid of the FC estimates (Hz)
freqs = np.geomspace(1, 100, 32)

fbands = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 100)
}

data_ids = [
    f"{space}_{fc}_minmax_scaled_12folds"
    for space in ("source", "sensor")
    for fc in ("wpli_wpli", "aec_aec", "aec_cat_wpli")
] + [
    "dummy_12folds"  # Sanity check data from make_dummy_data.py
]
# Labels of the FC inputs in the results, statistics and figures
FC_LABELS = {"wpli_wpli": "wPLI", "aec_aec": "AEC",
             "aec_cat_wpli": "AEC + wPLI"}
COMBINED_LABEL = FC_LABELS["aec_cat_wpli"]

models = [
    "m1_depthwise",
    "m2_sym3d",
    "m3_conv3d"
]
