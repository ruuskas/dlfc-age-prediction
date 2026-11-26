"""Plot the frequencies selected by the standardized row-col method.

One panel per FC dataset: for each canonical band, the share of the inner
models (12 outer folds x 11) whose selected frequency (the largest
standardized pointwise weight) lies in the band, and as a reference the
share of the frequency bins in the band (a uniformly random selection).
For AEC + wPLI (the separate channels, 64), each bar is split into its AEC
and wPLI channels. See docs/pattern_methods.tex.

Run dl_04_pattern_analysis.py first (stats_pattern_freqs).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from config import COMBINED_LABEL, analysis_root, fbands, freqs
from filenames import FileNames
from plot_utils import FC_STYLES, add_hatch

sns.set_theme(style='white', context='paper')
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

fn = FileNames(analysis_root)
selected = pd.read_csv(fn.pattern_stats('freqs'))

# The row component (col has the same frequency)
COMPONENT = 'standardized_row'
# AEC + wPLI: the separate channels
DATASETS = [d for d in ['wPLI', 'AEC', COMBINED_LABEL]
            if (selected['dataset'] == d).any()]
BANDS = list(fbands)
# The highest band includes its upper edge (as fc_03)
TOP_EDGE = max(upper for _, upper in fbands.values())


def band_of(hz):
    for name, (lower, upper) in fbands.items():
        if lower <= hz < upper or (upper == TOP_EDGE and hz == upper):
            return name
    return None


selected['band'] = selected['freq_hz'].map(band_of)
# A uniformly random selection: the share of the frequency bins per band
uniform = pd.Series([band_of(f) for f in freqs]).value_counts(
    normalize=True).reindex(BANDS)

fig, axes = plt.subplots(1, len(DATASETS),
                         # Full page width (18 cm)
                         figsize=(18 * cm, 5.5 * cm),
                         sharey=True, squeeze=False)
x = np.arange(len(BANDS))
width = 0.76
for ax, dataset in zip(axes[0], DATASETS):
    c = selected[(selected['dataset'] == dataset)
                 & (selected['component'] == COMPONENT)]
    # Each metric in its colour and hatch (plot_utils.FC_STYLES, as in the
    # stability figure); AEC + wPLI stacked: its AEC and wPLI channels
    metrics = ['AEC', 'wPLI'] if dataset == COMBINED_LABEL else [dataset]
    bottom = np.zeros(len(BANDS))
    for metric in metrics:
        color, hatch = FC_STYLES[metric]
        share = (c[c['metric'] == metric].groupby('band')['share']
                 .sum().reindex(BANDS, fill_value=0).to_numpy())
        # A thin white line between the stacked parts only (elsewhere the
        # edge in the bar's colour: without an edge, no hatch is drawn)
        stacked = len(metrics) > 1
        for bar in ax.bar(x, share, width, bottom=bottom, color=color,
                          edgecolor='white' if stacked else color,
                          linewidth=0.3):
            if hatch:
                add_hatch(bar, hatch)
        bottom += share
    ax.scatter(x, uniform, marker='_', s=120, color='k', zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([b.capitalize() for b in BANDS], rotation=45,
                       ha='right')
    ax.set_title(dataset, fontsize=9)
    ax.grid(axis='y', linestyle='-', alpha=0.5, linewidth=0.5)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)
axes[0, 0].set_ylabel('Share of inner models')
# Headroom above the bars for the channel legend (the panels share y)
ymax = max(ax.get_ylim()[1] for ax in axes[0])
axes[0, 0].set_ylim(0, ymax * 1.4)
# Ticks (and grid lines) every 0.1
axes[0, 0].yaxis.set_major_locator(plt.MultipleLocator(0.1))
# Legends inside the panels: the uniform selection in the wPLI panel, the
# AEC and wPLI channels in the AEC + wPLI panel (the bars need no entry)
# Opaque white legends, so the grid doesn't run through them
LEGEND = dict(fontsize=8, frameon=True, facecolor='white', edgecolor='none',
              framealpha=1)
# A line as long as the patches (the legend's handle length)
handles = [plt.Line2D([], [], color='k', linewidth=1.5,
                      label='Uniform selection')]
for ax, dataset in zip(axes[0], DATASETS):
    if dataset == 'wPLI':
        ax.legend(handles=handles, loc='upper left', **LEGEND)
    if dataset == COMBINED_LABEL:
        channels = []
        for metric in ['AEC', 'wPLI']:
            color, hatch = FC_STYLES[metric]
            handle = Patch(facecolor=color, edgecolor='white',
                           linewidth=0.3, label=f'{metric} channels')
            if hatch:
                add_hatch(handle, hatch)
            channels.append(handle)
        ax.legend(handles=channels, loc='upper left', **LEGEND)
plt.tight_layout()
# Panel labels a-c at the left edge of each panel (the first: of its y
# label), level with the titles
fig.canvas.draw()
inv = fig.transFigure.inverted()
for label, ax in zip('abc', axes[0]):
    x = inv.transform(ax.get_tightbbox().corners())[:, 0].min()
    y = inv.transform(ax.title.get_window_extent().corners())[:, 1].min()
    fig.text(x, y, label, fontsize=10, fontweight='bold', fontfamily='Arial',
             ha='left', va='bottom')
for ext in ['png', 'svg', 'pdf']:
    plt.savefig(fn.figure_dir / f"fig7.{ext}", dpi=600,
                transparent=ext == 'svg', bbox_inches='tight',
                pad_inches=0.03)
plt.show()
