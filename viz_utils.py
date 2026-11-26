"""Brain and connectivity plots of Figs. 1 and 5."""

import colorsys

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import mne
import numpy as np


def desaturate(color, factor=0.5):
    """The colour with its saturation multiplied by factor (HLS)."""
    h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(color))
    return colorsys.hls_to_rgb(h, l, s * factor)


def visualize_connectivity_circular(
        con, fig_fname, subjects_dir, fig, vmin, vmax, colormap='Blues',
        n_lines=None, padding=12, fontsize_names=6, node_width=3,
        node_linewidth=0.2, linewidth=0.5, desaturate_factor=None, dpi=600):
    """Circular graph of a 90 x 90 connectivity matrix (aparc_nimeg parcels,
    in the order of the FC matrices) on fig, saved to fig_fname.

    The nodes are grouped by lobe, left hemisphere on the left, and labelled
    by lobe; their colours are those of the parcellation, desaturated by
    desaturate_factor.
    """
    # Imported here: only this plot needs mne_connectivity
    from mne_connectivity.viz import plot_connectivity_circle

    labels = mne.read_labels_from_annot('fsaverage', parc='aparc_nimeg',
                                        subjects_dir=subjects_dir, sort=False)
    labels = [label for label in labels if 'unknown' not in label.name]
    label_colors = [label.color for label in labels]
    if desaturate_factor is not None:
        label_colors = [desaturate(color, desaturate_factor)
                        for color in label_colors]
    label_names = [label.name for label in labels]
    lh_labels = [name for name in label_names if name.endswith('lh')]
    rh_labels = [name for name in label_names if name.endswith('rh')]
    node_angles = mne.viz.circular_layout(
        label_names, lh_labels + rh_labels[::-1], start_pos=90,
        group_boundaries=(0, 11, 12, 19, 23, 32, 40, 45, 50, 58, 67, 71, 78,
                          79),
        group_sep=5)
    # The lobe names at the middle of each lobe, in both hemispheres
    names = [''] * len(label_names)
    for idx, lobe in zip([5, 11, 15, 21, 27, 35, 42],
                         ['Frontal', 'Insula', 'Central', 'Cingulate',
                          'Temporal', 'Parietal', 'Occipital']):
        names[idx] = names[idx + 45] = lobe

    ax = fig.add_axes((0, 0, 1, 1), projection='polar')
    plot_connectivity_circle(
        con, names, n_lines=n_lines, vmin=vmin, vmax=vmax,
        node_angles=node_angles, node_colors=label_colors, title='',
        fontsize_title=7, fontsize_names=fontsize_names, textcolor='black',
        facecolor='white', node_width=node_width,
        node_linewidth=node_linewidth, linewidth=linewidth,
        node_edgecolor='black', colormap=colormap, colorbar=False,
        padding=padding, ax=ax)
    fig.savefig(fig_fname, facecolor='white', transparent=True, dpi=dpi)
    return fig


def numpy_to_stc(data, parc, subjects_dir):
    """A SourceEstimate of one value per parcel of parc (fsaverage), in the
    order of its labels without 'unknown' and 'Background'."""
    labels = mne.read_labels_from_annot('fsaverage', parc=parc,
                                        subjects_dir=subjects_dir, sort=False)
    labels = [label for label in labels if 'unknown' not in label.name
              and 'Background' not in label.name]
    return mne.labels_to_stc(labels, data)


def set_colormap_alpha(cmap, alpha):
    """The colormap (or its name) as a ListedColormap with opacity alpha."""
    if isinstance(cmap, str):
        cmap = plt.colormaps[cmap]
    if not isinstance(cmap, mcolors.ListedColormap):
        cmap_colors = cmap(np.linspace(0, 1, 256))
        cmap = mcolors.ListedColormap(cmap_colors, name=cmap.name + '_alpha')
    else:
        cmap_colors = np.zeros((cmap.N, 4))
        cmap_colors[:, :3] = cmap.colors
    cmap_colors[:, 3] = alpha
    cmap.colors = cmap_colors
    return cmap


def render_brain_views(stc, clim, subjects_dir, colormap,
                       transparent_overlay=True, transparent_background=False,
                       alpha=1.0):
    """Render the lateral and medial views of both hemispheres (fsaverage,
    inflated, pyvistaqt; without a display, set QT_QPA_PLATFORM=offscreen).

    Returns the four images (RGBA, cropped to the brain) in the order
    lateral left, lateral right, medial left, medial right. clim: MNE's
    clim dict with values (kind='value').
    """
    images = []
    for view in ['lat', 'med']:
        for hemi in ['lh', 'rh']:
            brain = stc.plot(
                subject='fsaverage', colormap=colormap,
                subjects_dir=subjects_dir, views=view,
                cortex=[(0.9, 0.9, 0.9), (0.8, 0.8, 0.8)], hemi=hemi,
                smoothing_steps=0, backend='pyvistaqt', clim=clim,
                time_label=None,
                background='k' if transparent_background else 'w',
                colorbar=False, transparent=transparent_overlay, alpha=alpha,
                surface='inflated')
            brain.toggle_interface(False)
            img = brain.screenshot()
            brain.close()
            images.append(crop_brain_image(img, transparent_background))
    return images


def crop_brain_image(img, transparent_background=False):
    """Crop a brain screenshot to the brain and convert it to RGBA; with
    transparent_background (a black background), the background becomes
    transparent."""
    if transparent_background:
        nonwhite_pix = (img != 0).any(-1)
    else:
        nonwhite_pix = (img != 255).any(-1)
    img = img[nonwhite_pix.any(1)][:, nonwhite_pix.any(0)]
    rgba = 255 * np.ones((img.shape[0], img.shape[1], 4), dtype=int)
    rgba[..., :3] = img
    black_mask = np.all(img == 0, axis=-1)
    rgba[black_mask, 3] = 0 if transparent_background else 1
    return rgba


def show_brain_views(axs, images):
    """Show the four views (render_brain_views) on a 2 x 2 grid of axes."""
    for ax, img in zip(np.ravel(axs), images):
        ax.tick_params(bottom=False, left=False, labelbottom=False,
                       labelleft=False)
        ax.imshow(img)


def draw_brain_colorbar(cax, clim, colormap, label, fontsize=8,
                        transparent=True, tick_format='{:.2g}',
                        orientation='horizontal', side=None):
    """Colorbar of a brain plot on cax, with the clim values as ticks.
    Vertical: the ticks and label on side ('left' or 'right', default
    right)."""
    cbar = mne.viz.plot_brain_colorbar(cax, clim=clim, colormap=colormap,
                                       orientation=orientation,
                                       bgcolor='white',
                                       transparent=transparent)
    vertical = orientation == 'vertical'
    if vertical and side is not None:
        cbar.ax.yaxis.set_ticks_position(side)
        cbar.ax.yaxis.set_label_position(side)
    cbar.set_label(label, fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize, direction='out', length=2.5,
                        width=0.5)
    cbar.outline.set_edgecolor('black')
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_visible(True)
    axis = cbar.ax.yaxis if vertical else cbar.ax.xaxis
    axis.set_ticklabels([tick_format.format(tick)
                         for tick in axis.get_ticklocs()])
    return cbar


def visualize_source_estimate(stc, fig_fname, subjects_dir, colormap, clim,
                              figsize, transparent_overlay=True,
                              transparent_background=True, alpha=1.0,
                              dpi=600):
    """The four views of a SourceEstimate (render_brain_views) on a 2 x 2
    grid, saved to fig_fname."""
    fig, axs = plt.subplots(2, 2, gridspec_kw={'wspace': 0.1, 'hspace': 0.1},
                            figsize=figsize,
                            subplot_kw={'frame_on': False, 'fc': 'white'})
    show_brain_views(axs, render_brain_views(
        stc, clim, subjects_dir, colormap,
        transparent_overlay=transparent_overlay,
        transparent_background=transparent_background, alpha=alpha))
    fig.savefig(fig_fname, dpi=dpi, transparent=transparent_background)
    return fig
