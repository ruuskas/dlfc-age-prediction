"""Plot the age prediction errors for the different models: the outer-fold
MAEs of the nested cross-validation (ensemble of the 11 inner models per outer
fold).

The ML models are shown with their all-frequency features only (the
frequency-band features are left out to keep the figure compact).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib import font_manager

from config import analysis_root
from filenames import FileNames
from plot_utils import add_hatch

bold = font_manager.FontProperties(family='Arial', weight='bold')

sns.set_theme(
    style='white', context='paper',
    palette=sns.color_palette('tab10')
)
plt.style.use('./style.mplstyle')
cm = 1 / 2.54

ML_MODELS = ['Ridge', 'SVR', 'RF', 'GBR']
# Model names shown in the figure where they differ from the results
MODEL_LABELS = {'Ridge': 'RR',
                'Depthwise': 'Depthwise (Model 1)',
                'Symmetric': 'Symmetric (Model 2)',
                '3D Convolution': '3D Convolution (Model 3)'}

fn = FileNames(analysis_root)
results = pd.read_csv(fn.results_folds)
# ML models: all-frequency features only
is_band_ml = (results['model'].isin(ML_MODELS)
              & ~results['features'].str.endswith('(all freqs)'))
results = results[~is_band_ml]

dummy_results = pd.read_csv(fn.dummy_model_results)
# Only the per-fold rows (the file ends with "mean" and "std" rows)
dummy_results = dummy_results[
    dummy_results['fold'].astype(str).str.fullmatch(r'\d+')].copy()
dummy_results['fold'] = dummy_results['fold'].astype(int)
dummy_results['model'] = 'Null model'
dummy_results['features'] = 'Mean Age'
dummy_results['level'] = ''
dummy_results['fc'] = ''
results = pd.concat([results, dummy_results], ignore_index=True)

results['label'] = (
    results['model'] + ' – '
    + results['features'] + ' – '
    + results['level'] + ' '
    + results['fc']
)

# Colour by model type (the hue of the boxes is the model column)
palette = {
    **{m: '#E18335' for m in ML_MODELS},
    'DL': '#1E91D6',
    'Null model': '#A0A0A0',
    "FC-CNN": '#1E91D6',
    "ML models": '#E18335',
}


# Box plot of the outer-fold MAEs of every model, sorted by mean
score = 'mae_folds'
data = results

# Sort labels by mean MAE for ordering
label_order = (
    data.groupby('label')[score]
    .mean()
    .sort_values()
    .index
    .tolist()
)

# The Model and Features label of each row
row_labels = []
for label in label_order:
    row = data[data['label'] == label].iloc[0]
    features = f"{row['level']} {row['fc']}"
    if (model := row['model']) == "DL":
        model = row['features']
    elif "Graph" in row["features"]:
        features = f"{features} + Graph"
    row_labels.append((MODEL_LABELS.get(model, model), features))

# The figure grows with the number of rows (0.3 cm per row, plus the
# header and the x axis); dense enough to fit a page with its caption
height = 0.3 * len(label_order) + 2
width = 15 * cm  # inches
fig, ax = plt.subplots(figsize=(width, height * cm))

# Left margin from the widest Model and Features labels (inches), so the
# two columns sit next to each other and close to the axis
def text_width(text, **kwargs):
    t = fig.text(0, 0, text, **kwargs)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w
model_w = max([text_width(m, fontsize=8) for m, _ in row_labels]
              + [text_width("Model", fontproperties=bold, fontsize=9)])
features_w = max([text_width(f, fontsize=8) for _, f in row_labels]
                 + [text_width("Features", fontproperties=bold,
                               fontsize=9)])
# Edge of the figure, gap between the columns, space before the axis
edge, gap, pad = 0.15, 0.3, 0.12  # inches
left = (edge + model_w + gap + features_w + pad) / width
right = 0.91
fig.subplots_adjust(left=left, right=right, bottom=1.0 / height,
                    top=1 - 0.8 / height)
axes_w = (right - left) * width
FEATURES_X = -(pad + features_w) / axes_w  # in axes widths
MODEL_X = FEATURES_X - (gap + model_w) / axes_w

meanprops = dict(
    marker='D',
    markerfacecolor='w',
    markeredgecolor='#333333',
    markersize=2.5,
    markeredgewidth=0.6,
)

sns.boxplot(
    data=data,
    y='label',
    x=score,
    order=label_order,
    palette=palette,
    hue="model",
    linewidth=1,
    saturation=0.6,
    width=0.6,
    fliersize=1,
    whis=1.5,  # 1.5 times the IQR
    ax=ax,
    showmeans=True,
    meanline=False,
    meanprops=meanprops,
)

ax.legend([], [], frameon=False)
# ML boxes hatched (by their colour: the boxes are PathPatches)
from matplotlib.colors import to_rgb
ml_face = to_rgb(sns.desaturate(palette['ML models'], 0.6))
for patch in ax.patches:
    if np.allclose(to_rgb(patch.get_facecolor()), ml_face, atol=0.01):
        add_hatch(patch)
# Vertical grid at the x ticks, behind the boxes
ax.grid(axis='x', linestyle='-', alpha=0.5, linewidth=0.5)
ax.set_axisbelow(True)
ax.set_ylabel('')
ax.set_xlabel('Mean Absolute Error (years)')
ax.set_yticklabels([])
for i in range(len(label_order)):
    row = data[data['label'] == label_order[i]]
    mean = row[score].mean()
    ax.text(1.05, i, f"{mean:.2f}",
            transform=ax.get_yaxis_transform(),
            horizontalalignment='left', verticalalignment='center',
            fontsize=8, fontproperties=bold)
    kwargs = dict(
        transform=ax.get_yaxis_transform(),
        fontsize=8,
        horizontalalignment='left',
        verticalalignment='center',
    )
    model, features = row_labels[i]
    ax.text(MODEL_X, i, model, **kwargs)
    ax.text(FEATURES_X, i, features, **kwargs)
ax.text(1.05, -1, "Mean", horizontalalignment='left',
        fontsize=9, transform=ax.get_yaxis_transform(), fontproperties=bold)
ax.text(MODEL_X, -1, "Model", horizontalalignment='left',
        fontsize=9, transform=ax.get_yaxis_transform(), fontproperties=bold)
ax.text(FEATURES_X, -1, "Features", horizontalalignment='left',
        fontsize=9, transform=ax.get_yaxis_transform(), fontproperties=bold)
sns.despine(ax=ax)
handles = [Patch(facecolor=sns.desaturate(palette[m], 0.6), label=m)
           for m in ["FC-CNN", "ML models"]]
add_hatch(handles[1])
fig.legend(
    handles=handles,
    loc='upper right', bbox_to_anchor=(0.9, 1 - 0.64 / height), fontsize=8,
    # White background, so the grid doesn't show through
    frameon=True, framealpha=1, facecolor='white', edgecolor='none')

plt.savefig(
    fn.figure_dir / 'fig8.png', dpi=600, bbox_inches='tight', pad_inches=0.03)
plt.savefig(fn.figure_dir / 'fig8.svg',
            transparent=True, bbox_inches='tight', pad_inches=0.03)
plt.savefig(fn.figure_dir / 'fig8.pdf', bbox_inches='tight', pad_inches=0.03)
plt.show()
