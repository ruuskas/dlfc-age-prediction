"""Plot the stability of the ROI patterns across the outer folds (Model 2,
standardized row-col ROIs).

One column, from stats_pattern_stability and stats_pattern_stability_pairs
(dl_04_pattern_analysis), two groups of boxes, one box per FC dataset over
the 66 pairs of outer folds (the journal does not allow bar plots):
- Pattern similarity (left axis): the Pearson r between the outer folds'
  averaged activation patterns.
- ROI overlap (right axis): the Jaccard index of the outer folds' ROI sets,
  with its chance level (black mark: the mean Jaccard index of random parcel
  sets of the same sizes, with its SD) and the Holm-corrected permutation
  p-value as stars.
Boxes: quartiles and median; whiskers: the most extreme pairs within 1.5
IQR; white diamonds: means.
See docs/pattern_methods.tex.

Run dl_04_pattern_analysis.py first.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from config import COMBINED_LABEL, analysis_root
from filenames import FileNames
from plot_utils import BOX_STYLE, FC_STYLES, add_hatch, p_to_stars

sns.set_theme(style='white', context='paper')
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

fn = FileNames(analysis_root)
stability = pd.read_csv(fn.pattern_stats('stability'))
pairs = pd.read_csv(fn.pattern_stats('stability_pairs'))

# AEC + wPLI: the separate channels
DATASETS = [d for d in ['wPLI', 'AEC', COMBINED_LABEL]
            if (stability['dataset'] == d).any()]

# One column, two groups on a broken x axis: pattern similarity (Pearson r,
# left axis) and ROI overlap (Jaccard index, right axis, with its chance
# level), one box per dataset (colour shade and pattern, in the legend)
s = (stability[stability['component'] == 'standardized']
     .set_index('dataset').reindex(DATASETS))
fig, (ax_r, ax_j) = plt.subplots(1, 2, figsize=(8.5 * cm, 6 * cm),
                                 gridspec_kw={'wspace': 0.12})
width = 0.8 / len(DATASETS)
p = pairs[pairs['component'] == 'standardized']
handles = []
for i, dataset in enumerate(DATASETS):
    color, hatch = FC_STYLES[dataset]
    offset = (i - (len(DATASETS) - 1) / 2) * width
    row = s.loc[dataset]
    d = p[p['dataset'] == dataset]
    tops = {}
    for ax, col in [(ax_r, 'r'), (ax_j, 'jaccard')]:
        bp = ax.boxplot(d[col], positions=[offset], widths=width * 0.7,
                        capwidths=width * 0.7 / 4, **BOX_STYLE)
        for box in bp['boxes']:
            box.set_facecolor(color)
            if hatch:
                add_hatch(box, hatch)
        tops[col] = max(line.get_ydata().max() for line in bp['caps'])
        if len(bp['fliers'][0].get_ydata()):
            tops[col] = max(tops[col], bp['fliers'][0].get_ydata().max())
    ax_j.errorbar(offset, row['jaccard_chance_mean'],
                  yerr=row['jaccard_chance_sd'], fmt='_', color='k',
                  ms=8, mew=1.5, lw=0.8, capsize=0, zorder=5)
    # The permutation p, Holm-corrected across the datasets (dl_04)
    if np.isfinite(row['jaccard_p_holm']):
        ax_j.text(offset, tops['jaccard'] + 0.02,
                  p_to_stars(row['jaccard_p_holm']),
                  ha='center', va='bottom', fontsize=8)
    handle = Patch(facecolor=color, edgecolor='0.15', linewidth=1.1,
                   label=dataset)
    if hatch:
        add_hatch(handle, hatch)
    handles.append(handle)
for ax, label, ylabel in [(ax_r, 'Pattern similarity', 'Pearson $r$'),
                          (ax_j, 'ROI overlap', 'Jaccard index')]:
    # Pearson r of a pair can be below 0; the legend goes above the axes
    ax.set_ylim(-0.2, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([0])
    ax.set_xticklabels([label])
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', linestyle='-', alpha=0.5, linewidth=0.5)
    ax.set_axisbelow(True)
# Pearson r on the left axis, the Jaccard index on the right one
sns.despine(ax=ax_r)
sns.despine(ax=ax_j, left=True, right=False)
ax_j.yaxis.tick_right()
ax_j.yaxis.set_label_position('right')
# Break marks on the x axis between the groups
d = 0.03  # in axes widths and heights
mark = dict(color='k', lw=0.8, clip_on=False)
for ax, x in [(ax_r, 1), (ax_j, 0)]:
    ax.plot([x - d, x + d], [-1.5 * d, 1.5 * d], transform=ax.transAxes,
            **mark)
# The chance level's entry: its mark only (not the SD line)
handles.append(plt.Line2D([], [], color='k', marker='_', linestyle='none',
                          markersize=10, markeredgewidth=1.5, label='Chance'))
plt.tight_layout()
# The legend on one row above the axes, centred over both groups
left, right = ax_r.get_position().x0, ax_j.get_position().x1
fig.legend(handles=handles, frameon=False, fontsize=8, ncol=4,
           loc='lower center', handlelength=1.3, columnspacing=0.7,
           handletextpad=0.4,
           bbox_to_anchor=((left + right) / 2, ax_r.get_position().y1),
           borderaxespad=0.2)
for ext in ['png', 'svg', 'pdf']:
    plt.savefig(fn.figure_dir / f"fig6.{ext}", dpi=600,
                transparent=ext == 'svg', bbox_inches='tight',
                pad_inches=0.03)
plt.show()
