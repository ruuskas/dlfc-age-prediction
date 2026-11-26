"""Plot the graphical elements of Fig. 1 (assembled by hand).

The 3D parts (MEG helmet, parcellation, brain maps) render with pyvistaqt;
without a display, run with QT_QPA_PLATFORM=offscreen.
"""


import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import colors as mcolors

from config import (analysis_root, bids_dir, freqs, source_data_dir,
                    subjects_dir)
from filenames import FileNames, SubFileNames
from utils import min_max_scale
from viz_utils import (crop_brain_image, desaturate, numpy_to_stc,
                       visualize_connectivity_circular,
                       visualize_source_estimate)

fn = FileNames(analysis_root)
# Example ROIs for the occlusion and pattern illustrations: the AEC
# standardized row-col ROIs selected in at least half of the outer folds
# (dl_04_pattern_analysis), in the parcel order of the FC matrices
_parcels = pd.read_csv(fn.pattern_stats('parcels'))
ROI_PARCELS = np.sort(_parcels[(_parcels['dataset'] == 'AEC')
                               & (_parcels['component'] == 'standardized')
                               & (_parcels['selection_frequency'] >= 0.5)]
                      ['parcel'].to_numpy())

sns.set_theme(
    style='white', context='paper',
    palette=sns.color_palette('tab10')
)
plt.style.use('./style.mplstyle')
cm = 1 / 2.54
DPI = 1200
subject = 'sub-CC120208'
sub_fn = SubFileNames(source_data_dir, analysis_root, subject)


def connectivity(method):
    """The example subject's min-max scaled FC (lower triangle, all
    frequencies)."""
    return min_max_scale(np.load(getattr(sub_fn, f'source_{method}')))


def full_matrix(method, freq_idx):
    """The full (symmetric) matrix at one frequency, as in fc_02."""
    con = connectivity(method)[..., freq_idx]
    return con + con.T


def framed_matrix(image, overlay=None):
    """A 2.3 cm matrix image (Blues, 0-0.8) with a frame and no ticks."""
    fig, ax = plt.subplots(figsize=(2.3*cm, 2.3*cm))
    ax.imshow(image, cmap='Blues', vmin=0, vmax=0.8, interpolation='nearest')
    if overlay is not None:
        ax.imshow(overlay, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
    return fig


def colorbar(fname, label, vmin, vmax):
    """A stand-alone vertical colorbar (Blues) with three ticks."""
    fig = plt.figure(figsize=(1.3*cm, 2*cm))
    cax = fig.add_axes([0.3, 0.05, 0.15, 0.9])
    sm = plt.cm.ScalarMappable(cmap=plt.cm.Blues,
                               norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation='vertical')
    cbar.set_label(label, fontsize=7, labelpad=3)
    cbar.set_ticks([vmin, (vmin + vmax) / 2, vmax])
    cbar.ax.tick_params(labelsize=6, length=2, width=0.5, direction='out')
    cbar.outline.set_linewidth(0.5)
    fig.savefig(fn.figure_dir / fname, transparent=True, dpi=DPI)


def brain_map(values, fname):
    """The four views of one value per parcel (Blues, 0.2-0.4)."""
    visualize_source_estimate(
        numpy_to_stc(values, 'aparc_nimeg', subjects_dir),
        fn.figure_dir / fname, subjects_dir, colormap='Blues',
        clim=dict(kind='value', lims=[0.2, 0.3, 0.4]),
        figsize=(4*cm, 4*cm), dpi=DPI)


#%% Plot age histogram
included_subjects = pd.read_csv(fn.included_subjects, index_col=0)
participants = pd.read_csv(bids_dir / "rawdata/participants.tsv", sep='\t')
participants.rename(columns={'participant_id': 'subject'}, inplace=True)
participants = participants.merge(included_subjects, on='subject', how='inner',
                                  suffixes=(None, "_included"))
bins = np.arange(18, 98, 10)
males = participants[participants['sex'] == 'MALE']['age']
females = participants[participants['sex'] == 'FEMALE']['age']
print(f"Number of males: {len(males)}")
print(f"Number of subjects: {len(participants)}")

fig, ax = plt.subplots(figsize=(4.5*cm, 4*cm))
red = desaturate('tab:red', factor=0.5)
blue = desaturate('tab:blue', factor=0.5)
ax.hist([males, females],
        label=['Men', 'Women'],
        stacked=True,
        bins=bins,
        color=[blue, red])
ax.set_xticks(bins)
ax.set_xlabel('Age (y.)', fontsize=7)
ax.set_ylabel('Number of participants', fontsize=7)
ax.set_title(f'Participants (n = {len(participants)})', fontsize=8, pad=6)
ax.set_ylim(0, 128)
ax.set_xlim(17, 89)
lines, labels = ax.get_legend_handles_labels()
lgd = fig.legend(lines, labels, bbox_to_anchor=(0.585, 0.88), loc='upper left', alignment='left',
                 framealpha=0, fontsize=7)
fig.tight_layout()
fig.savefig(f'{fn.figure_dir}/fig1_camcan_participants.svg', bbox_extra_artists=(lgd,),
            bbox_inches='tight', transparent=True)
fig.savefig(f"{fn.figure_dir}/fig1_camcan_participants.png", bbox_extra_artists=(lgd,),
            bbox_inches='tight', dpi=DPI)

#%% The example subject's MEG data
raw = mne.io.read_raw_fif(bids_dir / f"derivatives/maxfilter/{subject}/meg/{subject}_task-rest_proc-tsss_meg.fif")

#%% Plot MEG signal traces
# Five planar gradiometers, 5 s of the resting-state recording, 1-40 Hz,
# as vector graphics (no resolution limit); each trace scaled by its own
# robust SD
TRACE_CHANNELS = ['MEG0642', 'MEG0643', 'MEG0713', 'MEG0712', 'MEG0723']
TRACE_START, TRACE_LENGTH = 60., 5.
segment = (raw.copy().pick(TRACE_CHANNELS)
           .crop(TRACE_START, TRACE_START + TRACE_LENGTH).load_data()
           .filter(1., 40., verbose=False))
data, times = segment.get_data(return_times=True)
times = times - times[0]
fig, ax = plt.subplots(figsize=(5.2*cm, 2.4*cm))
for k, (name, trace) in enumerate(zip(TRACE_CHANNELS, data)):
    scale = 1.4826 * np.median(np.abs(trace - np.median(trace)))
    ax.plot(times, (trace - np.median(trace)) / scale / 6 - k, color='k',
            linewidth=0.4)
    ax.text(-0.02, -k, name, transform=ax.get_yaxis_transform(),
            ha='right', va='center', fontsize=7)
ax.set_xlim(0, TRACE_LENGTH)
ax.set_ylim(-len(TRACE_CHANNELS) + 0.4, 0.6)
ax.axis('off')
fig.savefig(fn.figure_dir / f'fig1_{subject}_meg_traces.svg',
            bbox_inches='tight', transparent=True)
fig.savefig(fn.figure_dir / f'fig1_{subject}_meg_traces.pdf',
            bbox_inches='tight', transparent=True)

#%% Plot MEG helmet
trans_fname = source_data_dir / f"{subject}/trans/{subject}-trans.fif"
bem = mne.read_bem_surfaces(subjects_dir / f"{subject}/bem/{subject}-head.fif")

fig = mne.viz.plot_alignment(info=raw.info, trans=trans_fname, subject=subject, subjects_dir=subjects_dir,
                             surfaces=dict(head=0.5, pial=0.8), meg=dict(helmet=0.1, sensors=0.4), dig=False,
                             bem=bem, sensor_colors=desaturate('tab:gray', 0.5),
                             coord_frame='head')
fig.plotter.set_background('white')
# The camera set directly (not by azimuth/elevation/roll, whose conventions
# depend on the MNE version): in head coordinates (x towards the right ear,
# y towards the nose, z up, in m), 0.6 m from the head centre, looking from
# the front right (45 degrees between front and right), 20 degrees above
# the horizontal plane, with the head upright
distance, azimuth, elevation = 0.6, np.radians(45), np.radians(20)
camera = distance * np.array([np.cos(elevation) * np.sin(azimuth),
                              np.cos(elevation) * np.cos(azimuth),
                              np.sin(elevation)])
fig.plotter.camera_position = [tuple(camera), (0, 0, 0), (0, 0, 1)]
fig.plotter.render()
fig.plotter.screenshot(fn.figure_dir / 'fig1_sensor_alignment.png', transparent_background=True)
fig.plotter.close()

#%% Plot parcellation
fig, axs = plt.subplots(2, 2, gridspec_kw={'wspace': 0, 'hspace': 0.15},
                        figsize=(5.5*cm, 4*cm),
                        subplot_kw={'frame_on': False, 'fc': 'white'})
images = []
for view in ['lat', 'med']:
    for hemi in ['lh', 'rh']:
        brain = mne.viz.Brain('fsaverage',
                              subjects_dir=subjects_dir,
                              cortex=[(0.98, 0.98, 0.98), (0.85, 0.85, 0.85)],
                              surf='inflated',
                              background='black',
                              views=view, hemi=hemi)
        n_vert = brain.geo[hemi].nn.shape[0]
        verts = np.full(n_vert, -1)
        labels = mne.read_labels_from_annot('fsaverage',
                                            'aparc_nimeg',
                                            subjects_dir=subjects_dir,
                                            sort=False)
        labels = [label for label in labels if label.hemi == hemi]
        ctab = np.zeros((len(labels), 5))
        for i, label in enumerate(labels):
            verts[label.vertices] = i + 1
            ctab[i, :3] = np.round(
                np.array(desaturate(label.color[:3], 0.3)) * 255,
                0).astype(int)
            if np.all(ctab[i, :3] == 255):
                ctab[i, :3] = 250
            ctab[i, 3] = 150
            ctab[i, 4] = i + 1
        unknown_idx = [i for i, label in enumerate(labels) if 'unknown' in label.name][0]
        verts[verts == -1] = unknown_idx + 1
        brain.add_annotation((verts, ctab), borders=False)
        brain.add_annotation("aparc_sub_nimeg", borders=True, color='k',
                             alpha=0.2)
        images.append(brain.screenshot())
        brain.close()
for ax, img in zip(axs.flat, images):
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    # Cropped, with the black background transparent
    ax.imshow(crop_brain_image(img, transparent_background=True))
fig.savefig(fn.figure_dir / 'fig1_parcellation.svg', dpi=DPI, transparent=True)
fig.savefig(fn.figure_dir / 'fig1_parcellation.png', dpi=DPI)

#%% Plot some connectivity matrices
for freq_idx in [8, 10, 13, 16]:
    for method in ['wpli', 'aec']:
        framed_matrix(full_matrix(method, freq_idx)).savefig(
            fn.figure_dir / f'fig1_{subject}_{freqs[freq_idx]:.2f}Hz_{method}_matrix.svg',
            dpi=DPI, transparent=True)

#%% Plot an example of occluded connectivity
# Occlusion (dl_03 --occlusion): all connections of the ROI parcels are
# replaced by their mean over the subjects (here: all subjects, as an
# illustration; the analysis uses the outer training set), so they no
# longer differ between subjects. The occluded rows and columns are shaded
# grey.
freq_idx = 16
occluded = ROI_PARCELS
example_con_sub = full_matrix('aec', freq_idx)
group_mean = np.load(fn.fc_data('aec', 'aec'), mmap_mode='r')[
    ..., freq_idx].mean(0)
example_con_sub[occluded, :] = group_mean[occluded, :]
example_con_sub[:, occluded] = group_mean[:, occluded]
n_parcels = len(example_con_sub)
mask = np.zeros((n_parcels, n_parcels), bool)
mask[occluded, :] = True
mask[:, occluded] = True
shade = np.zeros((n_parcels, n_parcels, 4))
shade[mask] = (0.35, 0.35, 0.35, 0.55)
framed_matrix(example_con_sub, overlay=shade).savefig(
    fn.figure_dir / f'fig1_{subject}_{freqs[freq_idx]:.2f}Hz_occluded_con_matrix.svg',
    dpi=DPI, transparent=True)

#%% Plot connectivity circle
# wPLI at 10.8 Hz (lower triangle)
example_con_sub = connectivity('wpli')[..., 16]
fig = visualize_connectivity_circular(
    example_con_sub, fn.figure_dir / f'fig1_{subject}_11Hz_con.svg',
    subjects_dir, plt.figure(figsize=(6*cm, 5*cm)), vmin=0., vmax=0.8,
    desaturate_factor=0.3, dpi=DPI)
fig.savefig(fn.figure_dir / f'fig1_{subject}_11Hz_con.png', dpi=DPI, transparent=True)
colorbar('fig1_con_matrix_colorbar.svg', 'wPLI (scaled)', 0, 0.8)

#%% Plot node strength
ns = np.mean(example_con_sub + example_con_sub.T, axis=0)
brain_map(ns, f'fig1_{subject}_11Hz_node_strength.svg')
colorbar('fig1_node_strength_colorbar.svg', 'Node strength', 0.2, 0.4)

#%% Placeholder informative patterns: the example ROIs (the occluded
# parcels of the occlusion example), coloured by node strength
ns[np.setdiff1d(np.arange(len(ns)), ROI_PARCELS)] = 0
brain_map(ns, f'fig1_{subject}_11Hz_patterns.svg')
