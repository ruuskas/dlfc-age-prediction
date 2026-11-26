"""Shared helpers for the figure scripts."""


# Colours of the ROIs (standardized row-col, docs/pattern_methods.tex) in
# the pattern figures, and of their random parcel sets: pastel lavender
ROI_COLOR = '#A99BD4'
RANDOM_COLOR = '#DDD6EF'
# Colour (lavender shades) and hatch of each FC input in the pattern
# figures (stability, frequency selection), the same in both
FC_STYLES = {'wPLI': ('#D4CCEB', ''), 'AEC': ('#A99BD4', '////'),
             'AEC + wPLI': ('#7E6BB8', '....')}
# Pattern for the second group of a figure (ML models, source level), so
# that the groups differ by more than colour.
HATCH = '////'


def add_hatch(artist, hatch=HATCH, shade=0.7):
    """Hatch a bar, box or violin in a darker shade of its own colour."""
    from matplotlib.colors import to_rgba
    face = artist.get_facecolor()
    face = face[0] if getattr(face, 'ndim', 1) == 2 else face
    r, g, b, _ = to_rgba(face)
    artist.set_hatch(hatch)
    artist.set_hatchcolor((r * shade, g * shade, b * shade))
    artist.set_hatch_linewidth(0.6)


def text_color(color):
    """White on dark colours, dark grey on light (pastel) ones."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return 'white' if 0.299 * r + 0.587 * g + 0.114 * b < 0.6 else '0.2'


def p_to_stars(p):
    """Significance stars: * <= .05, ** <= .01, *** <= .001, **** <= 1e-4."""
    for threshold, stars in [(1e-4, '****'), (1e-3, '***'), (1e-2, '**'),
                             (0.05, '*')]:
        if p <= threshold:
            return stars
    return 'ns'


def draw_bracket(ax, x1, x2, y, text, tick=0.3):
    """Draw a significance bracket from x1 to x2 starting at height y (data
    coordinates), with text above it. Drawn outside the axes if needed."""
    ax.plot([x1, x1, x2, x2], [y, y + tick, y + tick, y],
            color=(0.2, 0.2, 0.2), linewidth=1.5, clip_on=False,
            solid_capstyle='round', solid_joinstyle='round')
    ax.text((x1 + x2) / 2, y + tick, text, ha='center', va='bottom',
            fontsize=8, clip_on=False)


def draw_bracket_h(ax, y1, y2, x, text, tick=0.02):
    """Horizontal version of draw_bracket: a bracket from y1 to y2 at
    x (data coordinates), opening to the left, with text to its right."""
    ax.plot([x, x + tick, x + tick, x], [y1, y1, y2, y2],
            color=(0.2, 0.2, 0.2), linewidth=1.5, clip_on=False,
            solid_capstyle='round', solid_joinstyle='round')
    # Asterisks sit high in a line of text: shift star labels down so that
    # they are centred on the bracket
    import matplotlib.transforms as mtransforms
    offset = -2.5 if '*' in text else 0
    trans = mtransforms.offset_copy(ax.transData, fig=ax.figure, y=offset,
                                    units='points')
    ax.text(x + 2.5 * tick, (y1 + y2) / 2, text, ha='left', va='center',
            fontsize=8, clip_on=False, transform=trans)


# Box plot style of the pattern figures: quartiles and median, whiskers to
# the most extreme values within 1.5 IQR, white diamonds at the means
BOX_STYLE = dict(patch_artist=True, showmeans=True, whis=1.5,
                 medianprops=dict(color='0.15', lw=1.1),
                 whiskerprops=dict(color='0.15', lw=1.1),
                 capprops=dict(color='0.15', lw=1.1),
                 boxprops=dict(edgecolor='0.15', lw=1.1),
                 meanprops=dict(marker='D', markerfacecolor='w',
                                markeredgecolor='0.15', markersize=3,
                                markeredgewidth=0.6),
                 flierprops=dict(marker='o', markersize=2,
                                 markerfacecolor='0.15',
                                 markeredgecolor='none'))


def roi_box_panels(axes, folds, tests, boxes, datasets, value, xlabel,
                   xmax=1.3, xticks=(0, 0.2, 0.4, 0.6, 0.8, 1),
                   box_width=0.5):
    """On each of axes (one per dataset), horizontal boxes of `value` over
    the outer folds per model (BOX_STYLE), with the tests' brackets.

    folds: rows with 'dataset', 'model' and `value`, one per outer fold.
    tests: rows with 'dataset', 'model_a', 'model_b' and 'p_holm'; a test
    is drawn if both models have a box, the shortest brackets first.
    boxes: (model, label, color) from top to bottom.
    The x axis runs from 0 (or below, if a fold's value is negative) to
    xmax, past the last tick to leave room for the brackets. box_width: the
    height of each box, in rows (1: the distance between rows).
    """
    import seaborn as sns

    shown = folds[folds['model'].isin([model for model, _, _ in boxes])]
    xmin = min(0., shown[value].min() - 0.05)
    if xmin < -0.5:
        # Far below 0: ticks from matplotlib, up to the last given tick
        from matplotlib.ticker import MaxNLocator
        xticks = [x for x in MaxNLocator(6).tick_values(xmin, max(xticks))
                  if xmin <= x <= max(xticks)]
    else:
        xticks = sorted({round(-0.2 * i, 1) for i in range(1, 4)
                         if -0.2 * i >= xmin} | set(xticks))
    # Bracket spacing and size, scaled with the axis
    width = xmax - xmin
    for ax, dataset in zip(axes, datasets):
        ys, tops = {}, [0.]
        for y, (model, _, color) in enumerate(boxes):
            v = shown.loc[(shown['dataset'] == dataset)
                          & (shown['model'] == model), value].dropna()
            if v.empty:
                continue
            ys[model] = -y
            bp = ax.boxplot(v, positions=[-y], widths=box_width,
                            capwidths=box_width / 4,
                            orientation='horizontal', **BOX_STYLE)
            for box in bp['boxes']:
                box.set_facecolor(color)
            tops.append(max([line.get_xdata().max() for line in bp['caps']]
                            + [f.get_xdata().max() for f in bp['fliers']
                               if len(f.get_xdata())]))
        # Every box's label, also on panels without some of the boxes (the
        # labels are shown on the first panel only)
        ax.set_yticks([-y for y in range(len(boxes))])
        ax.set_yticklabels([label for _, label, _ in boxes])
        ax.set_ylim(-len(boxes) + 0.4, 0.6)
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x:g}" for x in xticks])
        ax.set_xlabel(xlabel)
        sns.despine(ax=ax)

        # Brackets right of the boxes (beyond the whiskers)
        t = tests[(tests['dataset'] == dataset)
                  & tests['model_a'].isin(list(ys))
                  & tests['model_b'].isin(list(ys))]
        if len(t):
            span = (t['model_a'].map(ys) - t['model_b'].map(ys)).abs()
            x = max(tops) + 0.025 * width
            for _, row in t.loc[span.sort_values().index].iterrows():
                draw_bracket_h(ax, ys[row['model_a']], ys[row['model_b']], x,
                               p_to_stars(row['p_holm']),
                               tick=0.015 * width)
                x += 0.08 * width
    for ax in axes[1:]:
        ax.tick_params(axis='y', labelleft=False)


def occlusion_boxes(fn):
    """The occlusion R^2 panels' data (dl_04): (folds, tests, boxes,
    datasets) for roi_box_panels. Boxes from top to bottom: the unoccluded
    ensemble ('none', one R^2 per outer fold), the ROIs occluded, and their
    random parcel sets occluded (mean over the sets per outer fold)."""
    import pandas as pd
    from config import COMBINED_LABEL
    folds = pd.read_csv(fn.pattern_stats('occlusion_folds'))
    tests = pd.read_csv(fn.pattern_stats('occlusion_tests'))
    none = (folds.drop_duplicates(['dataset', 'fold'])
            .assign(model='none', r2=lambda d: d['r2_none']))
    folds = pd.concat([folds, none], ignore_index=True)
    # AEC + wPLI: the separate channels
    datasets = [d for d in ['wPLI', 'AEC', COMBINED_LABEL]
                if (folds['dataset'] == d).any()]
    boxes = [('none', 'Full model', '#2A9D8F'),
            ('standardized', 'Informative ROIs occluded', ROI_COLOR),
            ('standardized_random_mean', 'Random ROIs occluded',
             RANDOM_COLOR)]
    return folds, tests, boxes, datasets
