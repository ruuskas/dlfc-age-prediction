"""Write the source data of Figs. 3-8 to one Excel file, a tab per figure.

Each tab holds the values that the figure plots (one row per outer fold,
fold pair or parcel) and, where the figure shows statistics, the tests
behind them, side by side, with a title above each table. Only the data
that the figures use: Fig. 8's ML models are the ones with all-frequency
features (as in the figure), Fig. 3's are those with PCA features only.

The inputs are the outputs of collect_results.py, dummy_model.py,
dl_04_pattern_analysis.py and plot_fig3_4_model_feature_comparisons.py
(stats_fig3_4_tests). Saves source_data.xlsx under analysis_root (or
--out).
"""

import argparse

import numpy as np
import pandas as pd

from config import COMBINED_LABEL, analysis_root, fbands
from filenames import FileNames

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', default=None,
                    help="Output file (default: analysis_root/source_data.xlsx)")
args = parser.parse_args()

fn = FileNames(analysis_root)
out = args.out or fn.analysis_root / 'source_data.xlsx'

ML_MODELS = {'Ridge': 'RR', 'SVR': 'SVR', 'RF': 'RF', 'GBR': 'GBR'}
DL_MODELS = {'Depthwise': 'FC-CNN Model 1 (depthwise)',
             'Symmetric': 'FC-CNN Model 2 (symmetric depthwise)',
             '3D Convolution': 'FC-CNN Model 3 (3D spatiospectral)'}
FEATURES = {'FC (all freqs)': 'PCA of rs-FC (all frequency bins)',
            'FC + Graph (all freqs)': 'PCA of rs-FC + graph features '
                                      '(all frequency bins)'}
DATASETS = ['wPLI', 'AEC', COMBINED_LABEL]
MAE = 'MAE (years)'

results = pd.read_csv(fn.results_folds)
tests = pd.read_csv(fn.stats_tests)


def model_name(row):
    if row['model'] == 'DL':
        return DL_MODELS[row['features']]
    return ML_MODELS[row['model']]


def fold_rows(df, features=False):
    """The per-fold MAE rows of df, with readable names."""
    out = pd.DataFrame({
        'Model': df.apply(model_name, axis=1),
        **({'Features': df['features'].map(
            lambda f: FEATURES.get(f, 'Learned (FC-CNN)'))} if features
           else {}),
        'Level': df['level'],
        'Input': df['fc'],
        'Outer fold': df['fold'].astype(int) + 1,
        MAE: df['mae_folds'],
    })
    return out.reset_index(drop=True)


def test_rows(t, comparison):
    """Corrected t-tests: the comparison, effect size and p-values."""
    return pd.DataFrame({
        'Comparison': comparison,
        'Mean difference': t['mean_diff'].to_numpy(),
        '95% CI lower': t['ci_low'].to_numpy(),
        '95% CI upper': t['ci_high'].to_numpy(),
        't (11 df)': t['t'].to_numpy(),
        "Cohen's d": t['cohens_d'].to_numpy(),
        'p': t['p'].to_numpy(),
        'p (Holm-corrected)': t['p_holm'].to_numpy(),
    })


tabs = {}

# --- Fig. 3: FC-CNN vs ML (source level, AEC and wPLI; ML on PCA features)
src = results[results['level'] == 'Source']
fig3 = pd.concat([
    src[(src['model'] == 'DL') & src['fc'].isin(['AEC', 'wPLI'])],
    src[src['model'].isin(ML_MODELS) & (src['features'] == 'FC (all freqs)')],
])
t3 = tests[tests['family'].str.startswith('Each DL model vs each ML model')]
t3 = t3[t3['comparison'].str.contains(r'\(FC \(all freqs\)\)', regex=True)]
names = {f'DL Model {k}': v.split(' (')[0] for k, v in
         zip([1, 2, 3], DL_MODELS.values())}
comparison = [f"{names[a.replace(' source', '')]} vs "
              f"{ML_MODELS[b.split(' ')[0]]}"
              for a, b in zip(t3['group_a'], t3['group_b'])]
tabs['Fig 3'] = [
    ('Fig. 3a: outer-fold MAE, source level (FC-CNN: AEC and wPLI inputs; '
     'ML: PCA features of AEC and wPLI)', fold_rows(fig3)),
    ('Fig. 3b: FC-CNN minus ML model, mean MAE difference (years), '
     'Nadeau-Bengio corrected t-test, Holm-corrected over the 12 tests',
     test_rows(t3, comparison)),
]

# --- Fig. 4: FC-CNN models by input and level
dl = results[results['model'] == 'DL']
t4 = tests[tests['family'] == 'DL: FC metrics and levels']
tabs['Fig 4'] = [
    ('Fig. 4: outer-fold MAE of the three FC-CNN models', fold_rows(dl)),
    ('Fig. 4: tests (first minus second, years), Nadeau-Bengio corrected '
     't-test, Holm-corrected over the six tests',
     test_rows(t4, t4['comparison'].to_list())),
]

# --- Fig. 5: selection frequency (a) and occlusion R^2 (b)
parcels = pd.read_csv(fn.pattern_stats('parcels'))
parcels = parcels[parcels['component'] == 'standardized']
fig5a = pd.DataFrame({
    'Input': parcels['dataset'], 'Parcel': parcels['parcel'] + 1,
    'Region': parcels['label'],
    'Selection frequency': parcels['selection_frequency']})
occ = pd.read_csv(fn.pattern_stats('occlusion_folds'))
occ = occ[occ['roi_method'] == 'standardized']
full = occ.drop_duplicates(['dataset', 'fold']).assign(
    model='none', r2=lambda d: d['r2_none'])
conditions = {'none': 'Full model',
              'standardized': 'Informative ROIs occluded',
              'standardized_random_mean': 'Random ROIs occluded '
                                          '(mean over 100 sets)'}
occ = pd.concat([full, occ[occ['model'].isin(conditions)]])
occ['order'] = occ['model'].map(list(conditions).index)
occ = occ.sort_values(['dataset', 'order', 'fold'], key=lambda c: (
    c.map(DATASETS.index) if c.name == 'dataset' else c))
fig5b = pd.DataFrame({'Input': occ['dataset'],
                      'Condition': occ['model'].map(conditions),
                      'Outer fold': occ['fold'].astype(int) + 1,
                      'R2': occ['r2']})
t5 = pd.read_csv(fn.pattern_stats('occlusion_tests'))
t5 = t5[t5['roi_method'] == 'standardized']
tabs['Fig 5'] = [
    ('Fig. 5a: selection frequency of each cortical region (share of the 12 '
     'outer folds), Model 2', fig5a),
    ('Fig. 5b: R2 of the predictions on each outer test fold', fig5b),
    ('Fig. 5b: informative ROIs occluded minus random ROIs occluded, '
     'Nadeau-Bengio corrected t-test, Holm-corrected over the three inputs',
     test_rows(t5, (t5['dataset'] + ': informative vs random ROIs '
                    'occluded').to_list())),
]

# --- Fig. 6: stability over the 66 pairs of outer folds
pairs = pd.read_csv(fn.pattern_stats('stability_pairs'))
pairs = pairs[pairs['component'] == 'standardized']
stab = pd.read_csv(fn.pattern_stats('stability'))
stab = stab[stab['component'] == 'standardized'].set_index('dataset') \
    .reindex(DATASETS).reset_index()
tabs['Fig 6'] = [
    ('Fig. 6: Pearson r between the averaged activation patterns and '
     'Jaccard index between the informative ROI sets of each pair of outer '
     'folds',
     pd.DataFrame({'Input': pairs['dataset'],
                   'Outer fold A': pairs['fold_a'] + 1,
                   'Outer fold B': pairs['fold_b'] + 1,
                   'Pearson r': pairs['r'],
                   'Jaccard index': pairs['jaccard']})),
    ('Fig. 6: chance level of the Jaccard index (10 000 random draws of ROI '
     'sets of the same sizes) and permutation test (one-sided, '
     'Holm-corrected over the three inputs)',
     pd.DataFrame({'Input': stab['dataset'],
                   'Chance level (mean)': stab['jaccard_chance_mean'],
                   'Chance level (SD)': stab['jaccard_chance_sd'],
                   'p': stab['jaccard_p'],
                   'p (Holm-corrected)': stab['jaccard_p_holm']})),
]

# --- Fig. 7: selected frequency bins (row component)
freqs = pd.read_csv(fn.pattern_stats('freqs'))
freqs = freqs[freqs['component'] == 'standardized_row']
top = max(u for _, u in fbands.values())


def band_of(hz):
    for name, (lower, upper) in fbands.items():
        if lower <= hz < upper or (upper == top and hz == upper):
            return name.capitalize()


grid = np.geomspace(1, 100, 32)
uniform = pd.Series([band_of(f) for f in grid]).value_counts(
    normalize=True).reindex([b.capitalize() for b in fbands])
tabs['Fig 7'] = [
    ('Fig. 7: share of the 132 inner-loop models (12 outer x 11 inner folds) '
     'whose selected frequency bin is this bin (bins never selected are not '
     'listed); the bars sum these over each band',
     pd.DataFrame({'Input': freqs['dataset'],
                   'Input channel': freqs['metric'],
                   'Frequency bin': freqs['freq_index'] + 1,
                   'Frequency (Hz)': freqs['freq_hz'],
                   'Band': freqs['freq_hz'].map(band_of),
                   'Share of inner-loop models': freqs['share']})),
    ('Fig. 7: expected share under uniformly random selection (share of the '
     '32 frequency bins in each band)',
     pd.DataFrame({'Band': uniform.index, 'Share': uniform.to_numpy()})),
]

# --- Fig. 8: every model and feature set, and the null model
ml_all = results[results['model'].isin(ML_MODELS)
                 & results['features'].isin(FEATURES)]
dummy = pd.read_csv(fn.dummy_model_results)
dummy = dummy[dummy['fold'].astype(str).str.fullmatch(r'\d+')]
fig8 = pd.concat([
    fold_rows(pd.concat([dl, ml_all]), features=True),
    pd.DataFrame({'Model': 'Null model (mean age of the training subjects)',
                  'Features': 'None', 'Level': 'None', 'Input': 'None',
                  'Outer fold': dummy['fold'].astype(int) + 1,
                  MAE: dummy['mae_folds']}),
], ignore_index=True)
tabs['Fig 8'] = [('Fig. 8: outer-fold MAE of every model and feature set',
                  fig8)]

with pd.ExcelWriter(out, engine='openpyxl') as writer:
    for sheet, tables in tabs.items():
        col = 0
        for title, table in tables:
            table.to_excel(writer, sheet_name=sheet, startrow=1,
                           startcol=col, index=False)
            ws = writer.sheets[sheet]
            ws.cell(row=1, column=col + 1, value=title)
            col += table.shape[1] + 1
print("Saved", out)
for sheet, tables in tabs.items():
    print(f"  {sheet}: " + ", ".join(f"{len(t)} rows" for _, t in tables))
