"""ROI selection and stability measures for the SymmetricModel spatial patterns.

The patterns are mneflow's standardized row-col patterns
(SymmetricModel.extract_patterns(standardized=...), docs/pattern_methods.tex):
for each inner model, the component pair with the largest weight in the
first dense layer and its frequency with the largest pointwise weight, with
the weights per standard deviation of what they act on (the dense weights
times each pair value's SD, the pointwise weights without the batch
normalization's 1/sigma_f), so that the scale of a frequency's features
doesn't choose it. For each component ('row', 'col', 'diag'): an array of
shape (n_parcels, n_inner), one activation pattern per inner model. In
patterns.pkl and the outputs the components are named 'standardized_row',
'standardized_col', 'standardized_diag', and the ROIs 'standardized'.

ROI rule (as mneflow's get_roi_labels with selection_method='activation'):
z-score each inner model's pattern over parcels, average over the inner
models, and select the parcels above the 80th percentile of that average.
One change: the absolute patterns are z-scored. The spatial layer computes
w^T X w, so a pattern's sign is arbitrary, and signed patterns of different
inner models could cancel in the average. The ROIs are the union of the row
and col ROIs.
"""

import numpy as np

COMPONENTS = ('row', 'col', 'diag')
# The ROI method: the name of its ROIs, and the prefix of its components
STANDARDIZED = 'standardized'
# ROIs: parcels above this percentile of the average activation pattern
ROI_PERCENTILE = 80
# Number of random parcel sets for the occlusion control (dl_03 --occlusion)
N_OCCLUSION_RANDOM = 100

# Seeds of the random draws, fixed to those of the analysis in the paper
# (where these datasets and components had other positions among more
# inputs and ROI methods), so the results are reproduced exactly:
# - SEED_INDEX: per data id (without the outer fold), the first number of
#   the seeds of the occlusion random sets and the Jaccard chance level
# - OCCLUSION_SEED: the last number of the occlusion random sets' seed
# - JACCARD_SEED: the second number of the Jaccard chance level's seed (of
#   the ROIs)
SEED_INDEX = {'source_wpli_wpli_minmax_scaled_12folds': 0,
              'source_aec_aec_minmax_scaled_12folds': 2,
              'source_aec_cat_wpli_minmax_scaled_12folds': 7}
OCCLUSION_SEED = 3
JACCARD_SEED = 12


def average_pattern(patterns):
    """Average activation pattern of the inner models.

    patterns: (n_parcels, n_inner). Returns (n_parcels,), the mean over the
    inner models of the z-scored absolute patterns: a parcel ranks high if
    its activation is strong in either direction. (|z| of the signed
    pattern ranked the weakest parcels high too, whenever a pattern had a
    common sign, as most do.)
    """
    magnitude = np.abs(np.asarray(patterns, float))
    z = (magnitude - magnitude.mean(0)) / magnitude.std(0)
    return z.mean(-1)


def top_parcels(avg, percentile=ROI_PERCENTILE):
    """Parcels above the given percentile of the average pattern."""
    return np.where(avg > np.percentile(avg, percentile))[0]


def roi_labels(spatial_patterns, percentile=ROI_PERCENTILE):
    """ROIs of the standardized row-col patterns.

    spatial_patterns: {'row': (n_parcels, n_inner), ...}, as in
    extract_patterns(standardized=...)['spatial_patterns'].
    Returns ({name: parcel indices}, {component: average pattern}), with
    the components 'standardized_row', 'standardized_col',
    'standardized_diag' and the ROIs 'standardized' (the union of row and
    col).
    """
    averages = {f'{STANDARDIZED}_{key}': average_pattern(spatial_patterns[key])
                for key in COMPONENTS if key in spatial_patterns}
    labels = {key: top_parcels(avg, percentile)
              for key, avg in averages.items()}
    labels[STANDARDIZED] = np.union1d(labels[f'{STANDARDIZED}_row'],
                                      labels[f'{STANDARDIZED}_col'])
    return labels, averages


def rowcol_average(averages):
    """Average pattern for the ROIs: the larger of the row and col
    averages at each parcel."""
    return np.maximum(averages[f'{STANDARDIZED}_row'],
                      averages[f'{STANDARDIZED}_col'])


def random_sets(n_parcels, size, n_sets, seed):
    """n_sets random parcel sets of the given size (sorted indices).

    seed: an int or a sequence of ints (e.g. (dataset, outer fold)); the same
    seed always gives the same sets.
    """
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n_parcels, size, replace=False))
            for _ in range(n_sets)]


def occlude(X, parcels, fill):
    """Inputs X with the connections of the given parcels occluded.

    X: (n_samples, n_parcels, n_parcels, n_freqs). The rows and columns of
    the parcels, i.e. all their connections, are replaced by fill (shape
    (n_parcels, n_parcels, n_freqs), e.g. the mean over the training
    subjects), so they no longer differ between subjects. Returns a copy.
    """
    X = np.array(X, copy=True)
    parcels = np.asarray(parcels, dtype=int)
    if parcels.size:
        X[:, parcels] = fill[parcels]
        X[:, :, parcels] = fill[:, parcels]
    return X


def pairwise(values, func):
    """func(values[i], values[j]) for all pairs i < j."""
    return np.array([func(values[i], values[j])
                     for i in range(len(values) - 1)
                     for j in range(i + 1, len(values))])


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def mean_pairwise_jaccard(masks):
    """Mean Jaccard index over all pairs of rows of a boolean array
    (n_sets, n_parcels), one row per set."""
    masks = np.asarray(masks, float)
    inter = masks @ masks.T
    sizes = masks.sum(1)
    union = sizes[:, None] + sizes[None, :] - inter
    i, j = np.triu_indices(len(masks), k=1)
    return float(np.mean(np.where(union[i, j] > 0,
                                  inter[i, j] / np.maximum(union[i, j], 1),
                                  1.0)))


def jaccard_chance(n_parcels, sizes, n_perm=10000, seed=0):
    """Null distribution of the mean pairwise Jaccard index.

    Draws random sets with the observed sizes (one per outer fold) n_perm
    times and returns the mean pairwise Jaccard index of each draw.
    """
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        masks = np.zeros((len(sizes), n_parcels), bool)
        for row, size in enumerate(sizes):
            masks[row, rng.choice(n_parcels, size, replace=False)] = True
        null[i] = mean_pairwise_jaccard(masks)
    return null
