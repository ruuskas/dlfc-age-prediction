"""Figure 5 (top and middle): the brain maps over the occlusion R^2 panels.

Panel a (top): the selection frequency of the ROIs on the brain, one group
of four views per FC dataset (lateral and medial, both hemispheres), each
group centred over its occlusion panel, with the dataset's name above it
and a joint vertical colorbar on the left. Panel b (bottom): the R^2 of the
ensemble on the outer test folds without occlusion and with the ROIs or
random parcel sets of the same size occluded (box plots over the outer
folds, plot_utils.roi_box_panels), with the Holm-corrected tests of
dl_04_pattern_analysis.

Needs no display: the brains are the views that plot_fig5_patterns.py
rendered and saved (fig5_selection_frequency_views.pkl). Run
dl_04_pattern_analysis.py and plot_fig5_patterns.py first. Saves
fig5.{png,svg,pdf}.
"""

import pickle

import matplotlib.pyplot as plt
import seaborn as sns

from config import analysis_root
from filenames import FileNames
from plot_utils import occlusion_boxes, roi_box_panels
from viz_utils import draw_brain_colorbar, set_colormap_alpha

sns.set_theme(
    style='white', context='paper',
    palette=sns.color_palette('tab10')
)
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

fn = FileNames(analysis_root)
views_file = fn.figure_dir / "fig5_selection_frequency_views.pkl"
if not views_file.exists():
    raise SystemExit(f"No {views_file}: run plot_fig5_patterns.py first")
with open(views_file, 'rb') as f:
    brains = pickle.load(f)
folds, tests, boxes, datasets = occlusion_boxes(fn)

# Layout (figure fractions): the box panels at the bottom, the brains above
# them, both 18 cm wide; the figure is cropped to its content when saved
WIDTH, HEIGHT = 18 * cm, 10 * cm
# The box panels 2.1 cm tall for three rows of boxes; the boxes 0.5 of a
# row of a 2.6 cm tall panel thick, with less space between the rows
BOXES_BOTTOM = 0.1
BOXES_HEIGHT = 2.1
BOXES_TOP = BOXES_BOTTOM + BOXES_HEIGHT * cm / HEIGHT
# Space between the box panels and the brains, and between the views
BRAINS_GAP, VIEW_GAP = 0.05, 0.005
fig = plt.figure(figsize=(WIDTH, HEIGHT))
gs = fig.add_gridspec(1, len(datasets), left=0.2, right=0.98,
                      bottom=BOXES_BOTTOM, top=BOXES_TOP, wspace=0.12)
box_axes = [fig.add_subplot(gs[0, i]) for i in range(len(datasets))]
# The x axes end at 1 (the brackets fit left of it)
roi_box_panels(box_axes, folds, tests, boxes, datasets, 'r2', '$R^2$',
               xmax=1.0, box_width=0.5 * 2.6 / BOXES_HEIGHT)

# Each group of four brains centred over its box panel, as wide as the
# panel. The height of each row of views follows the images' aspect (the
# tallest view of the row), the lateral row above the medial one
box = box_axes[0].get_position()
w = (box.width - VIEW_GAP) / 2
row_h = [max(w * WIDTH / HEIGHT * img.shape[0] / img.shape[1]
             for views in brains['views'].values()
             for img in views[2 * r:2 * r + 2])
         for r in range(2)]
row_y = [BOXES_TOP + BRAINS_GAP + row_h[1] + VIEW_GAP,
         BOXES_TOP + BRAINS_GAP]
groups = []
for ax, dataset in zip(box_axes, datasets):
    box = ax.get_position()
    axs = []
    for k, img in enumerate(brains['views'][dataset]):
        row, col = divmod(k, 2)
        view_ax = fig.add_axes([box.x0 + col * (w + VIEW_GAP), row_y[row],
                                w, row_h[row]], frame_on=False)
        view_ax.imshow(img)
        view_ax.set_xticks([])
        view_ax.set_yticks([])
        axs.append(view_ax)
    groups.append(axs)

# The dataset names above the brains, and the colorbar left of them, as
# tall as the brains (after drawing: imshow shrinks the axes to the images)
fig.canvas.draw()
for ax, axs, dataset in zip(box_axes, groups, datasets):
    box = ax.get_position()
    top = max(a.get_position().y1 for a in axs)
    fig.text((box.x0 + box.x1) / 2, top + 0.015, dataset, ha='center',
             va='bottom', fontsize=10)
brain_axes = [a for axs in groups for a in axs]
bottom = min(a.get_position().y0 for a in brain_axes)
top = max(a.get_position().y1 for a in brain_axes)
left = min(a.get_position().x0 for a in brain_axes)
height = 0.85 * (top - bottom)
cax = fig.add_axes([left - 0.035, bottom + (top - bottom - height) / 2,
                    0.01, height])
draw_brain_colorbar(cax, brains['clim'], set_colormap_alpha(*brains['cmap']),
                    brains['label'], fontsize=8,
                    transparent=brains['transparent'], tick_format='{:g}',
                    orientation='vertical', side='left')

# Panel labels, at the left edge of the figure content: a. at the top of
# the brains (above the dataset names), b. at the top of the box panels
fig.canvas.draw()
inv = fig.transFigure.inverted()
x = min(inv.transform(a.get_tightbbox().corners())[:, 0].min()
        for a in box_axes + [cax])
label = dict(fontsize=10, fontweight='bold', fontfamily='Arial',
             ha='left', va='top')
# a.: its bottom a little above that of the dataset names
names_bottom = min(txt.get_position()[1] for txt in fig.texts)
fig.text(x, names_bottom + 0.012, 'a', **{**label, 'va': 'bottom'})
fig.text(x, max(a.get_position().y1 for a in box_axes) + 0.03, 'b',
         **label)

for ext in ['png', 'svg', 'pdf']:
    fig.savefig(fn.figure_dir / f"fig5.{ext}", dpi=600,
                bbox_inches='tight', pad_inches=0.03)
print("Saved", fn.figure_dir / "fig5.{png,svg,pdf}")
plt.show()
