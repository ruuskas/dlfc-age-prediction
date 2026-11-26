"""Average functional connectivity in canonical frequency bands.

Flattens the FC (lower triangle) at all frequencies and averaged in the
canonical bands (FileNames.fc_flat), from the per-subject min-max scaled FC
(the input of both the DL and the ML models).
"""

import numpy as np

from config import analysis_root, freqs, fbands
from filenames import FileNames

fn = FileNames(analysis_root)
# The highest band includes its upper edge: the frequency grid ends there
top = max(upper for _, upper in fbands.values())

# One level and metric at a time, to reduce the memory load
for sensor_space in [True, False]:
    for metric in ["wpli", "aec"]:
        # shape (n_subjects, n_nodes, n_nodes, n_freqs)
        con_all = np.load(fn.fc_data(metric, metric,
                                     sensor_space=sensor_space))
        tril_indices = np.tril_indices(con_all.shape[1], k=-1)
        # shape (n_subjects, n_connections, n_freqs)
        con_all = con_all[:, tril_indices[0], tril_indices[1], :]
        np.save(fn.fc_flat(metric, 'freqs', sensor_space=sensor_space),
                con_all)

        for fband, (fmin, fmax) in fbands.items():
            # Bands are [fmin, fmax), except the highest, [fmin, fmax]
            below_max = freqs <= fmax if fmax == top else freqs < fmax
            in_band = (freqs >= fmin) & below_max
            np.save(fn.fc_flat(metric, fband, sensor_space=sensor_space),
                    con_all[..., in_band].mean(axis=-1))
