"""Plot the aggregated age prediction errors for the different model families and FC
datasets, from the nested cross-validation.

The scores are the outer-fold MAEs: for each of the 12 outer folds, the MAE of the
ensemble prediction (average of the 11 inner models) on the outer test subjects.

Figure 3 compares DL and ML on the same FC inputs (AEC and wPLI; the DL
AEC + wPLI input is left out, the ML models have none), with the ML models on
their PCA features of the FC only (no graph features).

Statistics: Nadeau & Bengio (2003) corrected resampled t-test
(utils.corrected_ttest) on the outer-fold scores. All models share the same outer
folds (utils.outer_split), so groups are compared fold by fold: each group is reduced
to its mean MAE per outer fold (averaged over the configurations in the group) and the
12 fold means are paired (n_test / n_train = 1/11). Holm-Bonferroni correction
(utils.holm), one family per group of tests:
- fig4: the six tests of figure 4 (FC metrics and levels, all DL models).
- fig3: each DL model vs each ML model (ML on all-frequency PCA features of
  the FC), the 12 tests of figure 3b.
- ml_freqs: each ML model's all-frequency vs frequency-band features, at
  both levels (no figure).
- ml_graph_configs: FC + Graph vs FC for each ML configuration (model,
  level, FC metric) with all-frequency features (no figure).
- dl_ml_matched: each FC-CNN model vs each ML model with matched inputs
  (same FC metric and level; no figure).

Effect sizes: the difference in mean MAE (years, with a 95% confidence interval
from the corrected standard error) and Cohen's d of the paired fold means
(utils.corrected_ttest_summary). The script writes all tests, with their
details, to fn.stats_tests, and the mean and SD of every compared group to
fn.stats_groups.
"""

import math

import numpy as np
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory

from config import analysis_root
from filenames import FileNames
from plot_utils import add_hatch, draw_bracket, p_to_stars
from utils import N_FOLDS, corrected_ttest_summary, holm

ML_MODELS = ['Ridge', 'SVR', 'RF', 'GBR']
# Figure 3 compares DL with the ML models on all-frequency features (the ML
# models did better with these than with frequency-band features, ml_freqs),
# PCA features of the FC only: the graph features improved only 6 of the 16
# configurations (ml_graph_configs), so leaving them out gives the stronger
# baseline. The DL models always use all frequencies.
FIG3_ML_FEATURES = 'FC (all freqs)'
# The score of the figures and tests, and its axis label
SCORE = 'mae_folds'
YLABEL = 'Mean Absolute Error (years)'

bold = font_manager.FontProperties(family='Arial', weight='bold')
sns.set_theme(
    style='white', context='paper',
    palette=sns.color_palette('tab10')
)
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

fn = FileNames(analysis_root)
results = pd.read_csv(fn.results_folds)

# Groups are compared fold by fold, so every configuration needs all outer
# folds; incomplete ones (e.g. array tasks that have not finished) are left out
config_cols = ['model', 'fc', 'features', 'level', 'run']
n_folds = results.groupby(config_cols, dropna=False)['fold'].transform('nunique')
incomplete = n_folds < N_FOLDS
print("Number of configurations with all folds:", (n_folds == N_FOLDS).sum())
print("Number of folds: ", N_FOLDS)
if incomplete.any():
    dropped = results[incomplete][config_cols].drop_duplicates()
    warnings.warn(f"Leaving out {len(dropped)} results without all {N_FOLDS} "
                  f"outer folds:\n{dropped.to_string(index=False)}")
    results = results[~incomplete]


# Rows of the summary files, filled in by the figure functions
test_records = []
group_records = []


def fold_means(df, score='mae_folds'):
    """Mean score per CV fold, averaged over all configurations in df."""
    return df.groupby('fold')[score].mean()


def extend_for_brackets(fig, ax, lo, hi, highest, ticks):
    """Make room for brackets above the axis: extend the y range from lo..hi
    to lo..highest, keeping the ticks and the axis line at lo..hi, and make
    the figure taller by the same proportion, so the data keep their size."""
    if highest <= hi:
        return
    ax.set_ylim(lo, highest)
    ax.set_yticks(ticks)
    ax.spines['left'].set_bounds(lo, hi)
    width, height = fig.get_size_inches()
    fig.set_size_inches(width, height * (highest - lo) / (hi - lo))


def center_ylabel(fig, ax, lo, hi):
    """Centre the y label on the drawn axis lo..hi instead of the whole y
    range (which extend_for_brackets may have extended), keeping its
    horizontal position. Call after tight_layout."""
    if ax.get_ylim() == (lo, hi):
        return
    fig.canvas.draw()
    label_x = ax.transAxes.inverted().transform(
        (ax.yaxis.label.get_window_extent().x1, 0))[0]
    ax.yaxis.set_label_coords(
        label_x, (lo + hi) / 2,
        transform=blended_transform_factory(ax.transAxes, ax.transData))


def compare(df_a, df_b, score):
    """Corrected t-test on the CV scores of two groups, paired by fold.

    Returns the dict of utils.corrected_ttest_summary (t, uncorrected p,
    degrees of freedom, mean difference a - b with its confidence interval,
    Cohen's d, ...), or None if a group has no results (e.g. array tasks
    that have not finished).
    """
    if df_a.empty or df_b.empty:
        return None
    a, b = fold_means(df_a, score), fold_means(df_b, score)
    if not a.index.equals(b.index):
        raise ValueError(f"Groups have different folds: {list(a.index)} vs "
                         f"{list(b.index)}")
    return corrected_ttest_summary(a, b)


def add_group(figure, group, df, score, **labels):
    """Add the descriptive statistics of a group to the groups summary.

    sd is over all values in the group (folds x configurations, as the
    figures show); sd_fold_means is over the 12 fold means that the tests
    compare. The mean is the same for both, as every configuration has all
    folds.
    """
    if df.empty:
        return
    group_records.append({
        'score': score, 'figure': figure, 'group': group, **labels,
        # Every configuration has all folds (figure 3 relabels the ML models
        # as 'ML', so they can't be told apart by their columns)
        'n_configurations': len(df) // df['fold'].nunique(),
        'n_values': len(df),
        'mean': df[score].mean(),
        'sd': df[score].std(),
        'sd_fold_means': fold_means(df, score).std(),
        'median': df[score].median(),
        'min': df[score].min(),
        'max': df[score].max(),
    })


def add_tests(figure, family, tests, p_holm, score):
    """Add tests ((comparison, group a, group b, summary dict) tuples) with
    their Holm-corrected p-values to the tests summary."""
    for (comparison, group_a, group_b, res), p_adj in zip(tests, p_holm):
        test_records.append({
            'score': score, 'figure': figure, 'family': family,
            'n_tests_in_family': len(tests), 'comparison': comparison,
            'group_a': group_a, 'group_b': group_b,
            'test': 'Nadeau & Bengio corrected resampled t-test (paired by '
                    'outer fold, two-sided)',
            **res, 'p_holm': p_adj, 'significant': p_adj <= 0.05,
        })


def format_test(res, p_adj):
    return (f"diff={res['mean_diff']:+.2f} y "
            f"[{res['ci_low']:+.2f}, {res['ci_high']:+.2f}], "
            f"d={res['cohens_d']:+.2f}, t({res['df']})={res['t']:.3f}, "
            f"p={res['p']:.4g}, p_holm={p_adj:.4g}")


#%% Figure 4: DL models by FC metric and level
def plot_fig4(score, ylabel):
    # Light enough for black value labels (contrast >= 4.5); source is also
    # hatched
    palette = {
        'Sensor': '#93A3B8',
        'Source': '#D4848C',
    }

    fcs = ["wPLI", "AEC", "AEC + wPLI"]
    levels = ["Sensor", "Source"]

    fig, ax = plt.subplots(ncols=1, figsize=(8 * cm, 6 * cm))
    # Boxes over the outer folds and DL models (the journal does not allow
    # bar plots): quartiles and median, whiskers to the most extreme values
    # within 1.5 IQR, white diamonds at the means
    subset = results[results['model'] == 'DL'].copy()
    width = 0.7
    sns.boxplot(
        data=subset,
        y=score,
        x='fc',
        order=fcs,
        palette=palette,
        hue='level',
        hue_order=levels,
        gap=0.1,
        width=width,
        whis=1.5,
        linewidth=1.1,
        linecolor='0.15',
        # Whisker caps a quarter of the box width
        capwidths=width / 2 * 0.9 / 4,
        fliersize=1.5,
        saturation=0.6,
        showmeans=True,
        meanprops=dict(marker='D', markerfacecolor='w',
                       markeredgecolor='0.15', markersize=3,
                       markeredgewidth=0.6),
        ax=ax,
    )

    ax.grid(axis='y', linestyle='-', alpha=0.5, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis='x', labelsize=8, pad=4)
    ax.set_xlabel('')
    # The y axis from below the lowest fold to above the highest one; the
    # mean of each box written below it
    y_lo = math.floor(subset[score].min()) - 1
    y_max = math.ceil(subset[score].max())
    ax.set_ylim(y_lo, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(1))

    # Box centres: seaborn dodges the hue levels by a quarter of the width
    def box_x(fc, level):
        return fcs.index(fc) + (levels.index(level) - 0.5) * width / 2

    # Source boxes hatched (by their colour: the boxes are PathPatches)
    from matplotlib.colors import to_rgb
    source_face = to_rgb(sns.desaturate(palette['Source'], 0.6))
    for patch in ax.patches:
        if np.allclose(to_rgb(patch.get_facecolor()), source_face, atol=0.01):
            add_hatch(patch)

    # The mean of each box, below it
    means = subset.groupby(['fc', 'level'])[score].mean()
    for fc in fcs:
        for level in levels:
            ax.text(box_x(fc, level), y_lo + 0.25, f"{means[(fc, level)]:.2f}",
                    ha='center', va='bottom', fontsize=8)

    sns.despine(ax=ax)

    # All six comparisons form one family for the Holm-Bonferroni
    # correction; the significant ones are drawn as brackets
    level_pairs = [((fc, "Source"), (fc, "Sensor")) for fc in fcs]
    # diff = first - second: a lower MAE of the first (the new input
    # vs its reference, source vs sensor) gives a negative t and d
    fc_pairs = [("AEC", "wPLI"), ("AEC + wPLI", "wPLI"),
                ("AEC + wPLI", "AEC")]

    def dl_group(fc, level=None):
        sel = subset['fc'] == fc
        if level is not None:
            sel &= subset['level'] == level
        return subset[sel]

    # (label, compared groups, summary dict)
    tests = []
    for pair in level_pairs:
        (fc, level_a), (_, level_b) = pair
        label = f"{fc}: {level_a} vs {level_b}"
        res = compare(dl_group(fc, level_a), dl_group(fc, level_b), score)
        if res is None:
            print(f"  {label}: no results, skipped")
            continue
        tests.append((label, pair, res))
    for fc_a, fc_b in fc_pairs:
        label = f"{fc_a} vs {fc_b} (both levels)"
        res = compare(dl_group(fc_a), dl_group(fc_b), score)
        if res is None:
            print(f"  {label}: no results, skipped")
            continue
        tests.append((label, (fc_a, fc_b), res))

    p_holm = holm([res['p'] for *_, res in tests])
    add_tests('fig4', 'DL: FC metrics and levels', [
        (label,
         *(f"DL {g[0]} {g[1]}" if isinstance(g, tuple) else f"DL {g}"
           for g in pair),
         res)
        for label, pair, res in tests], p_holm, score)
    print(f"Corrected resampled t-tests (Nadeau & Bengio 2003), "
          f"Holm-Bonferroni corrected for {len(tests)} tests "
          f"(diff = first - second, 95% CI):")
    level_brackets, fc_brackets = [], []
    for (label, pair, res), p_adj in zip(tests, p_holm):
        print(f"  {label}: {format_test(res, p_adj)}")
        if p_adj > 0.05:
            continue
        if isinstance(pair[0], tuple):
            level_brackets.append((pair, p_adj))
        else:
            fc_brackets.append((pair, p_adj))

    # The tops of the boxes' highest whiskers or outliers
    tops = subset.groupby(['fc', 'level'])[score].max()
    # Gap above the boxes, and between stacked brackets (data units,
    # years): a bracket and its stars take about 0.6 units
    pad, step = 0.15, 0.65

    # Source vs Sensor: one bracket over each FC metric's box pair, at
    # least axis_gap above the top of the axis (clear of its grid line)
    axis_gap = 0.3
    highest = tops.max()
    for ((fc, level_a), (_, level_b)), p in level_brackets:
        y = max(tops.loc[fc].max() + pad, y_max + axis_gap)
        draw_bracket(ax, box_x(fc, level_a), box_x(fc, level_b), y,
                     p_to_stars(p), tick=0.2)
        highest = max(highest, y + step)
    # FC metric comparisons (both levels): between the group centres,
    # stacked above everything else, shortest first; a bit more room
    # above the Source vs Sensor stars, which sit at the group centres
    # where these brackets end
    y = highest + (pad if level_brackets else 0)
    for (fc_a, fc_b), p in sorted(
            fc_brackets,
            key=lambda b: abs(fcs.index(b[0][0]) - fcs.index(b[0][1]))):
        draw_bracket(ax, fcs.index(fc_a), fcs.index(fc_b), y,
                     p_to_stars(p), tick=0.2)
        highest = y + step
        y += step

    # Make room for the brackets above the boxes
    extend_for_brackets(fig, ax, y_lo, y_max, highest,
                        range(y_lo, y_max + 1, 1))

    # Legend for the level inside the plotted range, top right (above the
    # AEC + wPLI boxes, below the brackets, which extend the axes upwards);
    # opaque, so the grid doesn't run through it
    legend = ax.legend(title=None, loc='upper right', ncol=2, fontsize=8,
                       bbox_to_anchor=(1, y_max),
                       bbox_transform=blended_transform_factory(
                           ax.transAxes, ax.transData),
                       frameon=True, framealpha=1, facecolor='white',
                       edgecolor='none', borderaxespad=0.2)
    # The Source entry hatched like its boxes
    for handle, text in zip(legend.legend_handles, legend.texts):
        if text.get_text() == 'Source':
            add_hatch(handle)
    plt.tight_layout()
    center_ylabel(fig, ax, y_lo, y_max)
    plt.savefig(fn.figure_dir / 'fig4_aec_wpli_level.png', dpi=600,
                bbox_inches='tight', pad_inches=0.03)
    plt.savefig(fn.figure_dir / 'fig4_aec_wpli_level.svg',
                transparent=True, bbox_inches='tight', pad_inches=0.03)
    plt.savefig(fn.figure_dir / 'fig4_aec_wpli_level.pdf',
                transparent=False, bbox_inches='tight', pad_inches=0.03)
    plt.show()

    # Means and SDs of all DL results, of each FC metric (both levels), of
    # each level (all FC metrics) and of each FC metric and level
    add_group('fig4', 'DL', subset, score, model='DL')
    for fc in fcs:
        add_group('fig4', f"DL {fc}", subset[subset['fc'] == fc], score,
                  model='DL', fc=fc)
    for level in levels:
        add_group('fig4', f"DL {level}", subset[subset['level'] == level],
                  score, model='DL', level=level)
    for fc in fcs:
        for level in levels:
            add_group('fig4', f"DL {fc} {level}",
                      subset[(subset['fc'] == fc)
                             & (subset['level'] == level)],
                      score, model='DL', fc=fc, level=level)

    # Print the relevant numbers
    print(f"\n[{score}] Mean and standard deviation of MAE for each FC:")
    print(subset.groupby("fc")[score].agg(["mean", "std", "count"])
          .reset_index().to_string(index=False))
    print(f"\n[{score}] Mean and standard deviation of MAE for each level:")
    print(subset.groupby(["level", "fc"])[score]
          .agg(["mean", "std", "count"]).reset_index().to_string(index=False))


#%% Figure 3: each DL model vs each ML model (source level)
# The DL models, in the order and with the names of the manuscript
# ('features' in the results: collect_results.DL_FEATURES)
DL_MODELS = {'Depthwise': 'Model 1', 'Symmetric': 'Model 2',
             '3D Convolution': 'Model 3'}
# The violins: each FC-CNN model and each ML model. All FC-CNN models
# together ('DL') are not drawn; their mean and SD are in stats_groups (the
# text reports them).
FIG3_ORDER = [f'DL {m}' for m in DL_MODELS.values()] + ML_MODELS
FIG3_PALETTE = {'DL': '#1E91D6',
                **{f'DL {m}': '#1E91D6' for m in DL_MODELS.values()},
                **{m: '#E18335' for m in ML_MODELS}}
FIG3_TICK_LABELS = {**{f'DL {m}': f'FC-CNN\n{m}' for m in DL_MODELS.values()},
                    'Ridge': 'RR'}


def fig3_subset():
    """Source-level DL results and the ML results with FIG3_ML_FEATURES, with a
    'group' column for the violins and tests: 'DL' (all DL models, for
    the group statistics), 'DL Model 1' etc. (one DL model; these rows are
    copies of the 'DL' rows)
    and the ML model names."""
    subset = results[results["level"] == "Source"]
    # DL only on the FC inputs the ML models have (AEC and wPLI): the ML
    # models have no AEC + wPLI input, so pooling it into DL would be unfair
    ml_fcs = subset.loc[subset['model'].isin(ML_MODELS), 'fc'].unique()
    dl = subset[(subset['model'] == 'DL') & subset['fc'].isin(ml_fcs)]
    ml = subset[subset['model'].isin(ML_MODELS)
                & (subset['features'] == FIG3_ML_FEATURES)]
    return pd.concat([
        dl.assign(group='DL'),
        dl.assign(group='DL ' + dl['features'].map(DL_MODELS)),
        ml.assign(group=ml['model']),
    ], ignore_index=True)


def fig3_tests(score):
    """Each DL model vs each ML model: {(dl group, ml_model): (summary dict,
    p_holm)}, see compare. The tests are one Holm-Bonferroni family (12
    tests: the 3 DL models x the 4 ML models). ML models without results are
    left out.
    """
    subset = fig3_subset()
    features = FIG3_ML_FEATURES
    tests = []  # (dl group, ml model, summary dict)
    for ml_model in ML_MODELS:
        ml = subset[subset['group'] == ml_model]
        if ml.empty:
            print(f"  Figure 3: no {ml_model} results, no DL vs {ml_model} "
                  "tests")
            continue
        for dl_group in [f'DL {m}' for m in DL_MODELS.values()]:
            res = compare(subset[subset['group'] == dl_group], ml, score)
            if res is not None:
                tests.append((dl_group, ml_model, res))
    p_holm = holm([res['p'] for *_, res in tests])
    add_tests('fig3', f'Each DL model vs each ML model (source level, '
                      f'ML features: {features})', [
        (f"{dl_group} vs {ml_model} ({features}), source level",
         f"{dl_group} source", f"{ml_model} source ({features})", res)
        for dl_group, ml_model, res in tests], p_holm, score)
    return {(dl_group, ml_model): (res, p_adj)
            for (dl_group, ml_model, res), p_adj in zip(tests, p_holm)}


def draw_fig3_violins(ax, subset, score):
    """The violins show the MAE across folds and configurations: for all
    DL, the DL models and FC datasets; for one DL model, its FC datasets;
    for each ML model, its FC datasets and feature sets."""
    sns.violinplot(
        data=subset[subset['group'].isin(FIG3_ORDER)],
        y=score,
        x='group',
        order=FIG3_ORDER,
        palette=FIG3_PALETTE,
        hue='group',
        legend=False,
        gap=0,
        inner='quart',
        width=0.7,
        linewidth=1,
        fill=True,
        saturation=0.6,
        ax=ax,
    )
    # ML violins hatched (the violin bodies are drawn in FIG3_ORDER)
    from matplotlib.collections import PolyCollection
    shown = [g for g in FIG3_ORDER if (subset['group'] == g).any()]
    bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
    for group, body in zip(shown, bodies):
        if group in ML_MODELS:
            add_hatch(body)


def draw_fig3_effects(ax, tests):
    """Panel b of figure 3: the difference in mean MAE (FC-CNN - ML model,
    years) of each FC-CNN model vs each ML model, with its 95% CI and the
    Holm-corrected significance (the family of 12 tests that the text
    reports). Grouped by ML model, in the order of the violins."""
    rows, labels, headings = [], [], []
    for ml_model in ML_MODELS:
        pairs = [(f'DL {m}', ml_model) for m in DL_MODELS.values()
                 if (f'DL {m}', ml_model) in tests]
        if not pairs:
            continue
        headings.append(len(labels))
        labels.append(f"vs {FIG3_TICK_LABELS.get(ml_model, ml_model)}")
        rows.append(None)
        for dl_group, _ in pairs:
            labels.append(dl_group[3:])
            rows.append(tests[(dl_group, ml_model)])
    y = -pd.Series(range(len(rows)), dtype=float)  # top to bottom
    for yi, row in zip(y, rows):
        if row is None:
            continue
        res, p = row
        significant = p <= 0.05
        ax.plot([res['ci_low'], res['ci_high']], [yi, yi], color='black',
                linewidth=1, solid_capstyle='butt')
        # Filled if significant, open if not
        ax.plot(res['mean_diff'], yi, 'o', markersize=3.5,
                markeredgewidth=0.8, markeredgecolor='black',
                markerfacecolor='black' if significant else 'white')
        ax.text(1.02, yi, p_to_stars(p), transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=8)
    ax.axvline(0, color='black', linestyle='--', linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis='y', length=0, labelsize=8)
    for i in headings:
        ax.get_yticklabels()[i].set_fontweight('bold')
    ax.set_ylim(y.min() - 0.7, 0.7)
    ax.set_xlabel('MAE difference (years)\nFC-CNN \u2212 ML model')
    ax.tick_params(axis='x', labelsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis='x', linestyle='-', alpha=0.5, linewidth=0.5)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)


def fig3_ylim(score, minimum=(5, 15)):
    """y range of figure 3: the minimum range, widened to whole years if a
    violin (with its density tails) reaches beyond it."""
    lo, hi = minimum
    fig, ax = plt.subplots()
    draw_fig3_violins(ax, fig3_subset(), score)
    ys = [vertices[:, 1] for collection in ax.collections
          for path in collection.get_paths()
          for vertices in [path.vertices] if len(vertices)]
    plt.close(fig)
    if ys:
        lo = min(lo, math.floor(min(y.min() for y in ys) - 0.1))
        hi = max(hi, math.ceil(max(y.max() for y in ys) + 0.1))
    return lo, hi


def plot_fig3(score, ylabel, tests, ylim=(5, 15)):
    """Figure 3: (a) the violins, (b) the tests, {(dl group, ml_model):
    (summary dict, p_holm)} (see fig3_tests)."""
    fig_name = 'fig3_ml_dl_all_freqs'
    # Full page width of the manuscript (180 mm): the violins (a) and the
    # effect sizes of the tests (b) side by side
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(18 * cm, 7 * cm),
                                   gridspec_kw=dict(width_ratios=[2.3, 1]))
    subset = fig3_subset()
    if not subset['model'].isin(ML_MODELS).any():
        warnings.warn(f"No ML results with features {FIG3_ML_FEATURES}; "
                      f"skipping {fig_name}")
        plt.close(fig)
        return

    print(f"\n{fig_name}: ML features {FIG3_ML_FEATURES}")
    print("Corrected resampled t-tests, source level, diff = FC-CNN - "
          f"ML model, 95% CI. Each FC-CNN model vs each ML model (ML "
          f"features: {FIG3_ML_FEATURES}), one Holm-Bonferroni family of "
          f"{len(tests)} tests:")
    for (dl_group, ml_model), (res, p) in tests.items():
        print(f"    FC-CNN {dl_group[3:]} vs "
              f"{FIG3_TICK_LABELS.get(ml_model, ml_model)}: "
              f"{format_test(res, p)}")

    order = FIG3_ORDER
    draw_fig3_violins(ax, subset, score)

    # Mean points
    means = subset.groupby("group")[score].mean().reindex(order)
    ax.scatter(
        range(len(means)),
        means,
        color='w',
        marker='d',
        s=10,
        zorder=5,
        label='Mean'
    )

    ax.grid(axis='y', linestyle='-', alpha=0.5, linewidth=0.5)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis='x', labelsize=8, pad=4)
    ax.set_xlabel('')
    lo, hi = ylim
    ax.set_ylim(lo, hi)
    # Minor ticks and lighter grid lines every year, between the major ones
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(axis='y', which='minor', linestyle='-', alpha=0.25, linewidth=0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([FIG3_TICK_LABELS.get(g, g) for g in order],
                       rotation=0, ha='center')

    sns.despine(ax=ax)
    draw_fig3_effects(ax_b, tests)

    plt.tight_layout()
    # Panel labels at the top left of each panel's content
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for label, axis in [('a', ax), ('b', ax_b)]:
        x = inv.transform(axis.get_tightbbox().corners())[:, 0].min()
        fig.text(x, 0.99, label, fontsize=10, fontweight='bold',
                 fontfamily='Arial', ha='left', va='top')
    plt.savefig(fn.figure_dir / f'{fig_name}.png', dpi=600, bbox_inches='tight', pad_inches=0.03)
    plt.savefig(fn.figure_dir / f'{fig_name}.svg', transparent=True,
                bbox_inches='tight', pad_inches=0.03)
    plt.savefig(fn.figure_dir / f'{fig_name}.pdf', transparent=False,
                bbox_inches='tight', pad_inches=0.03)
    plt.show()

    features = FIG3_ML_FEATURES
    for group in ['DL'] + order:
        df = subset[subset['group'] == group]
        if group.startswith('DL'):
            add_group('fig3', f"{group} source", df, score, model='DL',
                      level='Source')
        else:
            add_group('fig3', f"{group} source ({features})", df, score,
                      model=group, level='Source', features=features)
    print(f"[{score}] Mean and standard deviation of MAE for each group:")
    print(subset.groupby("group")[score].agg(["mean", "std", "count"])
          .reindex(['DL'] + order).dropna(how='all').reset_index()
          .to_string(index=False))


#%% ML models: all-frequency vs frequency-band features (no figure)
def ml_freq_tests(score):
    """For each ML model and level, all-frequency vs frequency-band
    features. Only configurations (FC metric, with/without graph features)
    with results for both feature versions are compared; each version is
    reduced to its mean MAE per outer fold over these configurations. All
    tests form one Holm-Bonferroni family. n_improved counts the matched
    configurations with a lower mean MAE with all frequencies."""
    ml = results[results['model'].isin(ML_MODELS)].copy()
    ml['all_freqs'] = ml['features'].str.endswith('(all freqs)')
    ml['base_features'] = ml['features'].str.replace(
        ' (all freqs)', '', regex=False)
    tests = []
    for level in ['Source', 'Sensor']:
        for ml_model in ML_MODELS:
            d = ml[(ml['model'] == ml_model) & (ml['level'] == level)]
            both = d.groupby(['fc', 'base_features'])['all_freqs'].transform(
                'nunique') == 2
            d = d[both]
            name = f"{ml_model} {level.lower()}"
            if d.empty:
                print(f"  {name}: no configurations with both feature "
                      f"versions, skipped")
                continue
            allf, bands = d[d['all_freqs']], d[~d['all_freqs']]
            res = compare(allf, bands, score)
            config_means = d.groupby(['fc', 'base_features', 'all_freqs'])[
                score].mean().unstack()
            res['n_configurations'] = len(config_means)
            res['n_improved'] = int((config_means[True]
                                     < config_means[False]).sum())
            configs = ', '.join(f"{fc} {feat}"
                                for fc, feat in config_means.index)
            tests.append((f"{name}: all freqs vs bands",
                          f"{name} all freqs ({configs})",
                          f"{name} bands ({configs})", res))
            for version, df in [('all freqs', allf), ('bands', bands)]:
                add_group('ml_freqs', f"{name} {version} ({configs})", df,
                          score, model=ml_model, level=level,
                          features=version)
    p_holm = holm([res['p'] for *_, res in tests])
    add_tests('ml_freqs', 'ML models: all freqs vs frequency bands',
              tests, p_holm, score)
    print("\nML models, all-frequency vs frequency-band features (diff = all "
          "freqs - bands, 95% CI; Holm-Bonferroni corrected for "
          f"{len(tests)} tests):")
    for (label, _, _, res), p_adj in zip(tests, p_holm):
        print(f"  {label}: {format_test(res, p_adj)}, improved in "
              f"{res['n_improved']}/{res['n_configurations']} configurations")


#%% ML models: with vs without graph features, all-frequency features
def ml_graph_config_tests(score):
    """FC + Graph vs FC for each individual ML configuration (model, level,
    FC metric) with all-frequency features: the corrected t-test on the 12
    paired outer folds of the two configurations. All tests form one
    Holm-Bonferroni family. The configurations' means and SDs are in
    results_summary.csv."""
    ml = results[results['model'].isin(ML_MODELS)]
    print("\nML models, FC + Graph vs FC per configuration (diff = FC + "
          "Graph - FC, 95% CI):")
    for version, base, graph in [
            ('all freqs', 'FC (all freqs)', 'FC + Graph (all freqs)')]:
        tests = []
        for level in ['Source', 'Sensor']:
            for ml_model in ML_MODELS:
                for fc in ['AEC', 'wPLI']:
                    d = ml[(ml['model'] == ml_model) & (ml['level'] == level)
                           & (ml['fc'] == fc)]
                    name = (f"{FIG3_TICK_LABELS.get(ml_model, ml_model)} "
                            f"{level.lower()} {fc} ({version})")
                    res = compare(d[d['features'] == graph],
                                  d[d['features'] == base], score)
                    if res is None:
                        print(f"  {name}: no results for both versions, "
                              "skipped")
                        continue
                    tests.append((f"{name}: FC + Graph vs FC",
                                  f"{name} FC + Graph", f"{name} FC", res))
        p_holm = holm([res['p'] for *_, res in tests])
        family = (f'ML models: FC + Graph vs FC per configuration '
                  f'({version})')
        add_tests('ml_graph_configs', family, tests, p_holm, score)
        print(f"  Family: {family}, {len(tests)} tests (Holm-Bonferroni "
              "over the family):")
        for (label, _, _, res), p_adj in zip(tests, p_holm):
            print(f"    {label}: {format_test(res, p_adj)}")
        print(f"    {sum(p <= 0.05 for p in p_holm)}/{len(tests)} "
              "significant after correction")


#%% FC-CNN vs ML models with matched inputs (no figure)
MATCHED_ML_FEATURES = 'FC (all freqs)'


def dl_ml_matched_tests(score):
    """Each FC-CNN model vs each ML model on the same input: the same FC
    metric (AEC or wPLI; the ML models have no AEC + wPLI) and level, the
    ML models with FC features from all frequencies (no graph features).
    Each test pairs the 12 outer folds of two single configurations. All
    tests form one Holm-Bonferroni family."""
    tests = []
    for level in ['Source', 'Sensor']:
        for fc in ['AEC', 'wPLI']:
            sel = (results['fc'] == fc) & (results['level'] == level)
            for features, name in DL_MODELS.items():
                dl = results[sel & (results['model'] == 'DL')
                             & (results['features'] == features)]
                for ml_model in ML_MODELS:
                    ml = results[sel & (results['model'] == ml_model)
                                 & (results['features']
                                    == MATCHED_ML_FEATURES)]
                    res = compare(dl, ml, score)
                    ml_name = FIG3_TICK_LABELS.get(ml_model, ml_model)
                    label = f"{level.lower()} {fc}"
                    if res is None:
                        print(f"  FC-CNN {name} vs {ml_name}, {label}: no "
                              "results for both, skipped")
                        continue
                    tests.append((
                        f"FC-CNN {name} ({features}) vs {ml_name}, {label}",
                        f"FC-CNN {name} {label}",
                        f"{ml_name} {label} ({MATCHED_ML_FEATURES})", res))
            add_group('dl_ml_matched', f"{level.lower()} {fc}: ML models "
                      f"({MATCHED_ML_FEATURES})",
                      results[sel & results['model'].isin(ML_MODELS)
                              & (results['features'] == MATCHED_ML_FEATURES)],
                      score, fc=fc, level=level,
                      features=MATCHED_ML_FEATURES)
    p_holm = holm([res['p'] for *_, res in tests])
    family = ('FC-CNN models vs ML models with matched inputs (same FC '
              f'metric and level; ML features {MATCHED_ML_FEATURES})')
    add_tests('dl_ml_matched', family, tests, p_holm, score)
    print(f"\nFamily: {family}, {len(tests)} tests (diff = FC-CNN - ML "
          "model, 95% CI; Holm-Bonferroni over the family):")
    for (label, _, _, res), p_adj in zip(tests, p_holm):
        print(f"  {label}: {format_test(res, p_adj)}")
    n_sig = sum(p <= 0.05 for p in p_holm)
    print(f"  {n_sig}/{len(tests)} significant after correction")


plot_fig4(SCORE, YLABEL)
ylim = fig3_ylim(SCORE)
print(f"Figure 3 y range: {ylim}")
plot_fig3(SCORE, YLABEL, fig3_tests(SCORE), ylim)
ml_freq_tests(SCORE)
ml_graph_config_tests(SCORE)
dl_ml_matched_tests(SCORE)

# Summary files
groups = pd.DataFrame(group_records)
groups.to_csv(fn.stats_groups, index=False)
print(f"\nGroup means and SDs saved to {fn.stats_groups}")
if test_records:
    pd.DataFrame(test_records).to_csv(fn.stats_tests, index=False)
    print(f"Statistical tests saved to {fn.stats_tests}")
