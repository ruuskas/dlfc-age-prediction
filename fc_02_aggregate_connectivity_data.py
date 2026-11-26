"""Collect functional connectivity matrices for all subjects.

1. Load the individual AEC and wPLI lower triangle matrices for all subjects.
2. Min-max scale each subject's matrices (each metric separately).
3. Symmetrize and save the matrices of all subjects, and the labels (ages).
"""

import numpy as np
import pandas as pd

from config import source_data_dir, analysis_root
from filenames import SubFileNames, FileNames
from utils import min_max_scale

# Init filenames
fn = FileNames(analysis_root)

# Load the list of included subjects
participants = pd.read_csv(fn.included_subjects, header=0, index_col=0)
subjects = participants["subject"].to_list()

# Save labels (participant ages)
labels = participants["age"].to_numpy()
n_subjects = len(labels)
np.save(fn.ages_all_subjects, labels)

# Load the AEC and WPLI data for all subjects
# Loop to reduce memory load
for sensor_space in [True, False]:
    aec_all = []
    wpli_all = []
    for subject in subjects:
        fn_sub = SubFileNames(source_data_dir, analysis_root, subject)
        if sensor_space:
            aec = np.load(fn_sub.sensor_aec)
            wpli = np.load(fn_sub.sensor_wpli)
        else:
            aec = np.load(fn_sub.source_aec)
            wpli = np.load(fn_sub.source_wpli)
        aec_all.append(min_max_scale(aec))
        wpli_all.append(min_max_scale(wpli))
    aec_all = np.array(aec_all)
    wpli_all = np.array(wpli_all)

    # Symmetric matrices
    wpli_wpli = wpli_all + wpli_all.transpose(0, 2, 1, 3)
    np.save(fn.fc_data("wpli", "wpli", sensor_space=sensor_space), wpli_wpli)
    del wpli_all, wpli_wpli

    aec_aec = aec_all + aec_all.transpose(0, 2, 1, 3)
    np.save(fn.fc_data("aec", "aec", sensor_space=sensor_space), aec_aec)
    del aec_all, aec_aec
