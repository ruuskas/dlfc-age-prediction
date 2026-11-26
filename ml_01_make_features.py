"""Make features for the machine learning models.

The FC features (FileNames.con_features) and the graph features
(FileNames.graph_features), from the per-subject min-max scaled FC (fc_03).
The graph features come from each subject's strongest connections, which
the min-max scaling (a positive affine map of the subject's values) doesn't
change: they are the same as those of the unscaled FC.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
import networkx as nx
from joblib import Parallel, delayed

from config import analysis_root, fbands, freqs
from filenames import FileNames

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))

def binarize_top(fc_s, n_keep):
    """Return a 0/1 vector with ones at the n_keep strongest connections.

    Works on a new array, so the input is left untouched.
    """
    binary = np.zeros(fc_s.shape, dtype=int)
    binary[np.argsort(fc_s)[-n_keep:]] = 1
    return binary


def graph_metrics(binary, n_nodes, tril_indices):
    """Global efficiency, average shortest path length, transitivity."""
    square = np.zeros((n_nodes, n_nodes))
    square[tril_indices] = binary
    square = square + square.T  # explicit symmetric adjacency matrix
    graph = nx.from_numpy_array(square)

    if nx.is_connected(graph):
        component = graph
    else:
        largest = max(nx.connected_components(graph), key=len)
        component = graph.subgraph(largest)

    return (
        nx.global_efficiency(graph),
        nx.average_shortest_path_length(component),
        nx.transitivity(graph),
    )


def subject_metrics(fc_s, n_keep, n_nodes):
    """Binarize one subject's FC vector and compute its graph metrics."""
    tril_indices = np.tril_indices(n_nodes, k=-1)  # cheap, avoids pickling it per task
    return graph_metrics(binarize_top(fc_s, n_keep), n_nodes, tril_indices)


# Init filenames
fn = FileNames(analysis_root)

# Load the list of included subjects
participants = pd.read_csv(fn.included_subjects, header=0, index_col=0)
subjects = participants["subject"].to_list()

target_density = 0.10

for sensor_space in [True, False]:
    n_nodes = 204 if sensor_space else 90
    n_expected = n_nodes * (n_nodes - 1) // 2

    for metric in ["wpli", "aec"]:
        for freq_domain in ["fbands", "freqs"]:
            if freq_domain == "freqs":
                freq_list = list(freqs)
                fc_flat_all = np.load(fn.fc_flat(metric, "freqs", sensor_space))
            else:
                freq_list = list(fbands.keys())

            graph_features = xr.DataArray(
                np.zeros((len(subjects), 3, len(freq_list))),
                dims=["subject", "metric", "fband"],
                coords=dict(
                    subject=subjects,
                    metric=["ge", "avgspl", "transitivity"],
                    fband=freq_list,
                ),
            )
            con_features = []

            for f_idx, fband in enumerate(freq_list):
                if freq_domain == "fbands":
                    fc_flat = np.load(fn.fc_flat(metric, fband, sensor_space))
                else:
                    fc_flat = fc_flat_all[..., f_idx]
                # shape of fc_flat is (n_subjects, n_connections)

                n_connections = fc_flat.shape[1]
                assert n_connections == n_expected, (
                    f"Expected {n_expected} connections, got {n_connections}")

                con_features.append(fc_flat.copy())

                n_keep = int(target_density * n_connections)
                results = Parallel(n_jobs=N_JOBS)(
                    delayed(subject_metrics)(fc_s, n_keep, n_nodes) for fc_s in
                    fc_flat
                )
                graph_features[:, :, f_idx] = np.array(
                    results)  # (n_subjects, 3)

            output_metric = f"{metric}_freqs" if freq_domain == "freqs" else metric
            graph_features.to_netcdf(
                fn.graph_features(output_metric, sensor_space),
                engine='netcdf4')

            # shape (n_subjects, n_fbands, n_connections)
            con_features = np.array(con_features).transpose(1, 0, 2)
            con_features = xr.DataArray(
                con_features,
                dims=["subject", "fband", "connection"],
                coords=dict(subject=subjects, fband=freq_list),
            )
            con_features.to_netcdf(
                fn.con_features(output_metric, sensor_space),
                engine='netcdf4')
