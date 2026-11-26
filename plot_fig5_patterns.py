"""Brain plots of the selection frequency of the m2_sym3d ROIs (source level).

One full-width figure (18 cm), with the FC datasets side by side (wPLI,
AEC, AEC + wPLI as separate channels; lateral and medial views of both
hemispheres) and a joint colorbar: the selection frequency of each parcel,
the share of outer folds whose ROIs (standardized row-col, pattern_utils)
include it, i.e. where the overlap measured by the Jaccard index
(stats_pattern_stability.csv) comes from.

Saved as fig5_selection_frequency (.png, .svg, .pdf) at 600 dpi, and its
rendered views (fig5_selection_frequency_views.pkl) for
plot_fig5_combined.py (Fig. 5a), which needs no display; the brains are
embedded images in the SVG and PDF.

Run dl_04_pattern_analysis.py first. Needs pyvista (pyvistaqt backend).
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import COMBINED_LABEL, analysis_root, source_parc, subjects_dir
from filenames import FileNames
from viz_utils import draw_brain_colorbar, numpy_to_stc, render_brain_views, \
    set_colormap_alpha, show_brain_views

sns.set_theme(
    style='white', context='paper',
    palette=sns.color_palette('tab10')
)
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

# The FC inputs (AEC + wPLI: the separate channels)
DATASETS = ["wPLI", "AEC", COMBINED_LABEL]
# The ROIs' component in stats_pattern_parcels.csv
COMPONENT = 'standardized'
# The map: (column, file name part, colorbar label, clim, transparent
# overlay: the parcels never selected are left transparent)
MAP = ('selection_frequency', 'selection_frequency', 'Selection frequency',
       dict(kind='value', lims=[0, 0.5, 1]), True)

fn = FileNames(analysis_root)
parcels = pd.read_csv(fn.pattern_stats('parcels'))


# The colormap (name, alpha), also for plot_fig5_combined.py
CMAP = ("YlOrRd", 0.8)
COLORMAP = set_colormap_alpha(*CMAP)


def brain_figure(maps, fname, label, clim, transparent):
    """maps: {dataset: parcel values}; the datasets side by side, with one
    colorbar."""
    fig = plt.figure(figsize=(18 * cm, 5 * cm))
    # Room on the left for the vertical colorbar
    outer = fig.add_gridspec(1, len(maps), left=0.11, right=0.995, top=0.88,
                             bottom=0.02, wspace=0.08)
    views = {}
    for i, (dataset, values) in enumerate(maps.items()):
        stc = numpy_to_stc(values, parc=source_parc,
                           subjects_dir=subjects_dir)
        images = render_brain_views(stc, clim, subjects_dir, COLORMAP,
                                    transparent_overlay=transparent)
        views[dataset] = [np.asarray(img, np.uint8) for img in images]
        inner = outer[i].subgridspec(2, 2, wspace=0.05, hspace=0.05)
        axs = np.array([[fig.add_subplot(inner[r, c], frame_on=False)
                         for c in range(2)] for r in range(2)])
        show_brain_views(axs, images)
        axs[0, 0].set_title(dataset, fontsize=10, x=1.025, ha='center')
    # The colorbar on the left, as tall as the brains (imshow keeps the
    # images' aspect, so the brains may not fill their axes), with its ticks
    # and label on the left
    fig.canvas.draw()
    bottom = min(ax.get_position().y0 for ax in fig.axes)
    top = max(ax.get_position().y1 for ax in fig.axes)
    height = 0.85 * (top - bottom)
    cax = fig.add_axes([0.085, bottom + (top - bottom - height) / 2, 0.012,
                        height])
    draw_brain_colorbar(cax, clim, COLORMAP, label, fontsize=8,
                        transparent=transparent, tick_format='{:g}',
                        orientation='vertical', side='left')
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(fname.with_suffix(f'.{ext}'), dpi=600,
                    bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    # The rendered views, for combining with other panels without a display
    with open(fname.with_name(f"{fname.stem}_views.pkl"), 'wb') as f:
        pickle.dump({'views': views, 'clim': clim, 'label': label,
                     'transparent': transparent, 'cmap': CMAP}, f)
    print("Saved", fname.with_suffix('.{png,svg,pdf}'), "and the views")


d = parcels[parcels['component'] == COMPONENT]
datasets = [ds for ds in DATASETS if (d['dataset'] == ds).any()]
column, name, label, clim, transparent = MAP
maps = {ds: d[d['dataset'] == ds].sort_values('parcel')[column].to_numpy()
        for ds in datasets}
brain_figure(maps, fn.figure_dir / f"fig5_{name}.png", label, clim,
             transparent)
