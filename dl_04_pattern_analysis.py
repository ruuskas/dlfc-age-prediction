"""Stability of the spatial patterns, the selected frequencies and the
occlusion results of m2_sym3d (standardized row-col ROIs, pattern_utils).

Reads the patterns of the source-level m2_sym3d runs (dl_03 --no-train,
sh/extract_patterns.sh) and the occlusion results (dl_03 --occlusion,
sh/occlusion.sh). Each outer fold is represented by its ensemble: the
average activation pattern and the ROIs of its 11 inner models
(pattern_utils).

Outputs (FileNames.pattern_stats):
- stability: per dataset, for the ROIs ('standardized', the union of the
  row and col ROIs), the Pearson r between the outer folds' average
  activation patterns and the Jaccard index of their ROI sets, over all
  pairs of outer folds (mean, SD, min, max), with the chance level of the
  Jaccard index (random sets of the same sizes) and its permutation p-value
  (jaccard_p; jaccard_p_holm: Holm-corrected across the datasets).
- stability_pairs: the Pearson r and Jaccard index of each pair of outer
  folds (the values behind the stability means; Fig. 6).
- parcels: per dataset and parcel, for the ROIs, the mean and SD over
  outer folds of the average activation pattern, and the selection
  frequency (the share of outer folds whose ROIs include the parcel). For
  the brain plots (plot_fig5_patterns).
- freqs: per dataset, how often each frequency was the selected one, over
  all inner models (component standardized_row; the col component shares
  its pair's frequency weights, so its selected frequencies are the same).
- occlusion_folds: per dataset and outer fold, the ensemble's MAE and R^2
  without occlusion and with the ROIs or their random sets (mean over the
  sets) occluded, and their change (d_mae, d_r2). On the ROI row, the
  share of random sets whose occlusion changed the score less.
- occlusion_tests: corrected resampled t-tests on the 12 paired outer
  folds, per dataset, of the R^2 with the ROIs occluded vs with their random
  sets occluded (mean over the sets per fold); the same as comparing their
  decreases of R^2, since both are paired with the same unoccluded
  ensemble. One Holm-Bonferroni family over the 3 datasets.
"""

import warnings

import dill
import numpy as np
import pandas as pd

import config
from filenames import FileNames
from pattern_utils import (JACCARD_SEED, SEED_INDEX, STANDARDIZED,
                           jaccard_chance, mean_pairwise_jaccard, pairwise,
                           pearson, rowcol_average)
from utils import N_FOLDS, corrected_ttest_summary, holm, outer_data_id

MODEL = 'm2_sym3d'
RUN = 0
# Source datasets (config.data_ids indices) and their labels
# (config.FC_LABELS). AEC + wPLI: AEC and wPLI as separate channels (64:
# AEC, then wPLI)
DATASETS = {0: 'wPLI', 1: 'AEC', 2: config.COMBINED_LABEL}
# The component whose selected frequencies are analysed (the col
# component's are the same)
FREQ_COMPONENT = f'{STANDARDIZED}_row'
ROI_LABEL = 'standardized row-col ROIs'
N_PERM = 10000
# n_test / n_train of an outer fold (48 / 528), also when folds are missing
TEST_TRAIN_RATIO = 1 / (N_FOLDS - 1)

fn = FileNames(config.analysis_root)


def freq_info(dataset, f):
    """(frequency in Hz, metric) of channel f of a dataset: for AEC + wPLI
    (the separate channels) the first 32 channels are AEC and the next 32
    wPLI."""
    n = len(config.freqs)
    if dataset == config.COMBINED_LABEL:
        return config.freqs[f % n], ('AEC' if f < n else 'wPLI')
    return config.freqs[f], dataset


def parcel_names(n_parcels):
    """Names of the parcels, in the order of the FC data (as
    viz_utils.numpy_to_stc), or None if the labels can't be read."""
    try:
        import mne
        labels = mne.read_labels_from_annot(
            'fsaverage', parc=config.source_parc,
            subjects_dir=config.subjects_dir, sort=False, verbose=False)
    except Exception as err:  # e.g. no access to subjects_dir
        warnings.warn(f"Parcel names not available: {err}")
        return None
    names = [label.name for label in labels
             if 'unknown' not in label.name
             and 'Background' not in label.name]
    if len(names) != n_parcels:
        warnings.warn(f"{len(names)} labels for {n_parcels} parcels; parcel "
                      "names left out")
        return None
    return names


def load_patterns(dataset_idx):
    """{outer fold: patterns dict} of one dataset; missing folds are left
    out with a warning."""
    out = {}
    for k in range(N_FOLDS):
        path = fn.dl_run_patterns(
            MODEL, outer_data_id(config.data_ids[dataset_idx], k), RUN)
        if path.exists():
            with open(path, 'rb') as f:
                out[k] = dill.load(f)
    missing = sorted(set(range(N_FOLDS)) - set(out))
    if missing:
        warnings.warn(f"{DATASETS[dataset_idx]}: no patterns for outer "
                      f"folds {missing}")
    return out


def averages(patterns, component):
    """Average activation pattern of one outer fold for a component."""
    if component == STANDARDIZED:
        return rowcol_average(patterns['average_pattern'])
    return patterns['average_pattern'][component]


def selected_freqs(patterns, component):
    """The selected frequency of each inner model of one outer fold, for a
    component."""
    key = component.removeprefix(f'{STANDARDIZED}_')
    return patterns['standardized_patterns']['freq_inds'][key]


#%% Stability, parcels and frequencies
stability, parcels, freqs = [], [], []
# The pairwise values behind the stability means (Fig. 6 boxes)
stability_pairs = []
for dataset_idx, dataset in DATASETS.items():
    fold_patterns = load_patterns(dataset_idx)
    if len(fold_patterns) < 2:
        print(f"{dataset}: fewer than 2 outer folds with patterns, skipped")
        continue
    n_parcels = len(next(iter(fold_patterns.values()))
                    ['average_pattern'][FREQ_COMPONENT])
    names = parcel_names(n_parcels)
    seed_index = SEED_INDEX[config.data_ids[dataset_idx]]
    # The ROIs (the union of the row and col ROIs)
    component = STANDARDIZED
    avg = np.stack([averages(p, component)
                    for p in fold_patterns.values()])
    masks = np.zeros((len(fold_patterns), n_parcels), bool)
    for row, p in enumerate(fold_patterns.values()):
        masks[row, p['roi_labels'][component]] = True
    sizes = masks.sum(1)
    r = pairwise(avg, pearson)
    jac = pairwise(list(masks), lambda a, b: mean_pairwise_jaccard(
        np.stack([a, b])))
    folds = list(fold_patterns)
    pair_folds = [(folds[a], folds[b]) for a in range(len(folds) - 1)
                  for b in range(a + 1, len(folds))]
    for (fold_a, fold_b), r_ab, jac_ab in zip(pair_folds, r, jac):
        stability_pairs.append({
            'dataset': dataset, 'component': component,
            'fold_a': fold_a, 'fold_b': fold_b, 'r': r_ab,
            'jaccard': jac_ab})
    null = jaccard_chance(n_parcels, sizes, N_PERM,
                          seed=(seed_index, JACCARD_SEED))
    stability.append({
        'dataset': dataset, 'component': component,
        'n_outer_folds': len(fold_patterns), 'n_pairs': len(r),
        'n_parcels': n_parcels, 'roi_size_mean': sizes.mean(),
        'roi_size_min': sizes.min(), 'roi_size_max': sizes.max(),
        'r_mean': r.mean(), 'r_sd': r.std(ddof=1), 'r_min': r.min(),
        'r_max': r.max(),
        'jaccard_mean': jac.mean(), 'jaccard_sd': jac.std(ddof=1),
        'jaccard_min': jac.min(), 'jaccard_max': jac.max(),
        'jaccard_chance_mean': null.mean(),
        'jaccard_chance_sd': null.std(ddof=1),
        # Permutation p of the mean Jaccard index (one-sided)
        'jaccard_p': (1 + np.sum(null >= jac.mean())) / (1 + len(null)),
    })
    for i in range(n_parcels):
        parcels.append({
            'dataset': dataset, 'component': component, 'parcel': i,
            'label': names[i] if names else None,
            'mean': avg[:, i].mean(), 'sd': avg[:, i].std(ddof=1),
            'selection_frequency': masks[:, i].mean(),
            'n_outer_folds': len(fold_patterns),
        })
    # The selected frequencies
    component = FREQ_COMPONENT
    inds = np.concatenate([selected_freqs(p, component)
                           for p in fold_patterns.values()])
    values, counts = np.unique(inds, return_counts=True)
    for v, c in zip(values, counts):
        freqs.append({'dataset': dataset, 'component': component,
                      'freq_index': int(v),
                      'freq_hz': freq_info(dataset, v)[0],
                      'metric': freq_info(dataset, v)[1],
                      'count': int(c),
                      'share': c / len(inds),
                      'n_inner_models': len(inds)})

stability = pd.DataFrame(stability)
if not stability.empty:
    # Jaccard permutation p-values, Holm-corrected across the datasets
    stability['jaccard_p_holm'] = holm(stability['jaccard_p'])
    stability.to_csv(fn.pattern_stats('stability'), index=False)
    pd.DataFrame(stability_pairs).to_csv(fn.pattern_stats('stability_pairs'),
                                         index=False)
    pd.DataFrame(parcels).to_csv(fn.pattern_stats('parcels'), index=False)
    pd.DataFrame(freqs).to_csv(fn.pattern_stats('freqs'), index=False)
    print("Stability across outer folds (mean ± SD over pairs of outer "
          "folds):")
    for _, s in stability.iterrows():
        print(f"  {s['dataset']:11s} {s['component']:18s} "
              f"r = {s['r_mean']:.2f} ± {s['r_sd']:.2f}, "
              f"Jaccard = {s['jaccard_mean']:.2f} ± {s['jaccard_sd']:.2f} "
              f"(chance {s['jaccard_chance_mean']:.2f}, "
              f"p = {s['jaccard_p']:.4f}, "
              f"Holm p = {s['jaccard_p_holm']:.4f}), "
              f"ROIs {s['roi_size_mean']:.1f}")
    freq_modes = (pd.DataFrame(freqs).sort_values('count')
                  .groupby(['dataset', 'component']).tail(1))
    print("Most often selected frequency:")
    for _, f in freq_modes.iterrows():
        print(f"  {f['dataset']:11s} {f['component']:18s} "
              f"{f['freq_hz']:.1f} Hz ({f['share']:.0%} of inner models)")
    print("Saved to", fn.pattern_stats('stability'), "and the parcels and "
          "freqs files")


#%% Occlusion
def print_tests(tests):
    print("\nOcclusion tests (diff = first - second, 95% CI; Holm-Bonferroni "
          "over the datasets):")
    for _, t in tests.iterrows():
        print(f"  {t['comparison']}: "
              f"diff={t['mean_diff']:+.3f} [{t['ci_low']:+.3f}, "
              f"{t['ci_high']:+.3f}], d={t['cohens_d']:+.2f}, "
              f"t({t['df']})={t['t']:.3f}, p={t['p']:.4g}, "
              f"p_holm={t['p_holm']:.4g} ({t['n_folds']} folds)")


occlusion = []
for dataset_idx, dataset in DATASETS.items():
    for k in range(N_FOLDS):
        path = fn.dl_occlusion_results(
            MODEL, outer_data_id(config.data_ids[dataset_idx], k), RUN)
        if path.exists():
            occlusion.append(pd.read_csv(path).assign(dataset=dataset,
                                                      fold=k))
if occlusion:
    occlusion = pd.concat(occlusion, ignore_index=True)
    # Change of the scores from the unoccluded ensemble of the same fold
    baseline = (occlusion[occlusion['kind'] == 'none']
                .set_index(['dataset', 'fold'])[['mae', 'r2']])
    occlusion = occlusion.join(baseline, on=['dataset', 'fold'],
                               rsuffix='_none')
    occlusion['d_mae'] = occlusion['mae'] - occlusion['mae_none']
    occlusion['d_r2'] = occlusion['r2'] - occlusion['r2_none']

    roi, random = STANDARDIZED, f'{STANDARDIZED}_random'
    occlusion_folds = []
    for (dataset, k), d in occlusion.groupby(['dataset', 'fold'],
                                             sort=False):
        if not (d['kind'] == roi).any():
            continue
        r = d[d['kind'] == roi].iloc[0]
        rnd = d[d['kind'] == random]
        common = {'dataset': dataset, 'fold': k, 'roi_method': roi,
                  'n_models': r['n_models'], 'n_parcels': r['n_parcels'],
                  'mae_none': r['mae_none'], 'r2_none': r['r2_none'],
                  'n_random_sets': len(rnd)}
        occlusion_folds.append({
            **common, 'model': roi, 'mae': r['mae'], 'r2': r['r2'],
            'd_mae': r['d_mae'], 'd_r2': r['d_r2'],
            # Random sets whose occlusion hurt less than the ROIs'
            'share_random_exceeded_mae': (rnd['d_mae'] < r['d_mae']).mean(),
            'share_random_exceeded_r2': (rnd['d_r2'] > r['d_r2']).mean()})
        occlusion_folds.append({
            **common, 'model': f'{random}_mean',
            'mae': rnd['mae'].mean(), 'r2': rnd['r2'].mean(),
            'd_mae': rnd['d_mae'].mean(), 'd_r2': rnd['d_r2'].mean()})
    occlusion_folds = pd.DataFrame(occlusion_folds)
    occlusion_folds.to_csv(fn.pattern_stats('occlusion_folds'), index=False)
    print("\nOcclusion, change of the scores (mean ± SD over outer folds):")
    print(occlusion_folds.groupby(['dataset', 'model'])[['d_mae', 'd_r2']]
          .agg(['mean', 'std', 'count']).round(3).to_string())

    # R^2 of the ensemble with the ROIs vs their random sets occluded, one
    # Holm-Bonferroni family over the datasets
    table = occlusion_folds.pivot(index=['dataset', 'fold'], columns='model',
                                  values='r2')
    tests = []
    for dataset in DATASETS.values():
        if dataset not in table.index.get_level_values('dataset'):
            continue
        pair = table.loc[dataset][[roi, f'{random}_mean']].dropna()
        if len(pair) < 2:
            continue
        res = corrected_ttest_summary(pair[roi], pair[f'{random}_mean'],
                                      TEST_TRAIN_RATIO)
        tests.append({
            'score': 'R^2', 'dataset': dataset,
            'comparison': f"{dataset}: {ROI_LABEL} occluded vs random "
                          "parcel sets occluded",
            'group_a': f"{dataset} {ROI_LABEL} occluded",
            'group_b': f"{dataset} random parcel sets occluded",
            'model_a': roi, 'model_b': f'{random}_mean',
            'test': 'Nadeau & Bengio corrected resampled t-test '
                    '(paired by outer fold, two-sided)',
            **res})
    for t, p_adj in zip(tests, holm([t['p'] for t in tests])):
        t.update(n_tests_in_family=len(tests), p_holm=p_adj,
                 significant=p_adj <= 0.05,
                 family=f"Occlusion (R^2), {ROI_LABEL}", roi_method=roi)
    if tests:
        tests = pd.DataFrame(tests)
        tests.to_csv(fn.pattern_stats('occlusion_tests'), index=False)
        print_tests(tests)

    print("Saved to", fn.pattern_stats('occlusion_folds'), "and the "
          "occlusion tests file")
else:
    print("\nNo occlusion results yet")
