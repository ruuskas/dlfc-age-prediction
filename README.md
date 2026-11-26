# Age prediction from functional connectivity using deep learning

This repository contains the code for the paper "Interpretable decoding of frequency resolved
functional connectivity" (Ruuskanen, Saarro, Caivano, Parkkonen, Zubarev, in revision).
Preprint available at https://doi.org/10.64898/2026.08.20.745932.

## Prerequisites
Install the required Python packages, either with conda or with uv:
- ```conda env create -f env/dlfc_env.yml``` (environment `agepred`; installs
  the `mneflow` fork below)
- ```uv sync```, then install the `mneflow` fork into `.venv`

The deep learning models (`mneflow.fc_models`) are in the `dev` branch of the
`mneflow` fork at https://github.com/ruuskas/mneflow. Clone it and install it
from that branch, e.g. ```pip install --no-deps -e <path to clone>```
(`--no-deps` keeps the environment's TensorFlow). The SLURM scripts can also
use a clone that is not installed: submit them with
```MNEFLOW_PATH=<path to clone> sbatch ...```.

Build the TFRecords and train the models with the same Python version:
`mneflow` pickles its metadata files.

## Dataset
This study uses the Cam-CAN dataset (Taylor et al., NeuroImage 2017), which is
publicly available upon request from the Cambridge Centre for Ageing and
Neuroscience (Cam-CAN) website: https://camcan-archive.mrc-cbu.cam.ac.uk/dataaccess/.

The source-space functional connectivity estimation and preprocessing pipeline
is implemented separately (Ruuskanen et al., Human Brain Mapping 2026). Its code
is available at https://github.com/ruuskas/rs-fc-pipeline-ruuskanenHBM2026.

## Configuration
Before running any of the code, specify the dataset path in `config.py`. You likely need to modify
the paths in `filenames.py` as well.

For the SLURM scripts in `sh/`, also set:
- `PIPELINE_PATH`: the checkout of this repository on the cluster (the scripts
  `cd` there), and `SUBJECTS_FILE` in `sh/compute_sensor_space_fc.sh`
- the `--output` and `--error` log paths in the `#SBATCH` lines
- the environment setup (`ml mamba`, `source activate ...`): the scripts use
  the conda environment `agepred`, and `connectivity-pipeline` for the
  sensor-level FC (`fc_01`)

## Reproducing the paper's analysis with SLURM

Run the steps in order. Each step reads the outputs of the previous ones, so
wait until all the jobs of a step have finished. The steps without `sbatch`
are single Python runs: run them on a compute node (e.g. in an interactive
`srun` session) or locally.

1. **Sensor-level FC**, one task per subject (576):
   ```
   sbatch sh/compute_sensor_space_fc.sh
   ```
   The source-level FC comes from the separate pipeline (see Dataset).
2. **Aggregate the FC** of all subjects (min-max scaled, both levels):
   ```
   python fc_02_aggregate_connectivity_data.py
   ```
3. **ML features** (frequency-band averages and graph features):
   ```
   sbatch sh/make_ml_features.sh
   ```
4. **DL inputs**: the hyperparameters and the TFRecords of every dataset and
   outer fold:
   ```
   python dl_01_create_hyperparameter_json.py
   python dl_02_create_tfrecord_file.py
   ```
5. **Train the models.** These can run at the same time:
   ```
   sbatch sh/train_dl_models_source.sh   # 3 DL models x 3 source inputs x 12 outer folds
   sbatch sh/train_dl_models_sensor.sh   # the same for the sensor inputs
   sh/submit_ml_models.sh                # 64 ML models and feature sets, 4 jobs
   python dummy_model.py                 # mean-age baseline
   ```
   Rerun failed or timed-out tasks with `sbatch --array=<tasks> <script>`;
   `collect_results.py` (step 9) lists missing outer folds.
6. **Activation patterns and ROIs** of Model 2 (`m2_sym3d`), source level,
   after its source-level training (step 5) has finished:
   ```
   sbatch sh/extract_patterns.sh
   ```
7. **Occlusion** of the ROIs and of random parcel sets, after step 6:
   ```
   sbatch sh/occlusion.sh
   ```
8. **Pattern statistics** (stability, selection frequencies, selected
   frequencies, occlusion tests):
   ```
   python dl_04_pattern_analysis.py
   ```
9. **Results, figures and statistics** (figures are saved to
   `<analysis_root>/figures`):
   ```
   python collect_results.py
   python plot_fig1_parts.py
   python plot_fig3_4_model_feature_comparisons.py
   python plot_fig5_patterns.py  # needs a display
   python plot_fig5_combined.py
   python plot_fig6_stability.py
   python plot_fig7_freq_selection.py
   python plot_fig8_age_prediction_errors.py
   python make_source_data.py
   ```

## The scripts

The numbered prefixes give the order of the stages. The relevant file paths
are defined in `filenames.py`. Use `--help` for the options of each script.

### Functional connectivity
- `fc_01_compute_sensor_space_connectivity.py <subject_id>`: wPLI and AEC of
  one subject on the gradiometers, from preprocessed data in the expected
  format and location (SLURM: `sh/compute_sensor_space_fc.sh`, one task per
  subject).
- `fc_02_aggregate_connectivity_data.py`: min-max scales each subject's AEC
  and wPLI and stacks all subjects, per level.
- `fc_03_average_connectivity_fbands.py`: the ML input, the FC per frequency
  and averaged in the canonical frequency bands (SLURM:
  `sh/make_ml_features.sh`, with `ml_01`).

### Deep learning
- `dl_01_create_hyperparameter_json.py`: the hyperparameters of each model.
- `dl_02_create_tfrecord_file.py`: one set of TFRecords per dataset and outer
  fold (`--data-ids` and `--outer-folds` limit what it builds).
- `dl_03_train_dl_models.py <model_name> <dataset_idx> <outer_fold> <run_idx>`:
  trains one outer fold. Model performance is estimated with nested
  cross-validation over 12 folds: each call trains 11 inner models and
  averages their predictions on the outer fold. `model_name` is one of
  `config.models`, `dataset_idx` indexes `config.data_ids`, and `run_idx`
  indexes the hyperparameter list written by `dl_01`. SLURM:
  `sh/train_dl_models_source.sh` and `sh/train_dl_models_sensor.sh` (all
  models, datasets and outer folds of one level).
  - `--no-train`: extracts the activation patterns and the informative ROIs
    of the trained model (`m2_sym3d`, run 0; SLURM: `sh/extract_patterns.sh`)
  - `--occlusion`: predicts the outer fold with the ROIs or random parcel sets
    of the same size occluded (SLURM: `sh/occlusion.sh`)
- `dl_04_pattern_analysis.py`: the stability of the patterns, the selection
  frequencies, the selected frequencies and the occlusion tests.

To check the pipeline, generate data in which every entry encodes the
subject's age. A working pipeline predicts it almost perfectly:
- ```python make_dummy_data.py```
- ```python dl_02_create_tfrecord_file.py --data-ids dummy_12folds```
- ```python dl_03_train_dl_models.py m2_sym3d 6 0 0```

### Machine learning
- `ml_01_make_features.py`: the FC and graph-theoretical features.
- `ml_02_train_models.py <model_name> <metric>`: `model_name` is one of
  `ridge`, `svr`, `rf`, `gbr`, and `metric` is `wpli` or `aec`. The models are
  evaluated on the same 12 outer folds as the deep learning models. Optional
  flags: graph features, sensor level, all frequency bins instead of
  frequency bands. SLURM: `sh/train_ml_models.sh` (one task per model and
  feature set, 64 in all); `sh/submit_ml_models.sh` submits all 64 in four
  groups with their own resources.
- `dummy_model.py`: the dummy model, which predicts the mean age of the
  participants in each fold.

### Results and figures
- `collect_results.py`: the outer-fold scores of all models.
- `plot_fig1_parts.py`: the parts of Fig. 1.
- `plot_fig3_4_model_feature_comparisons.py`: Figs. 3 and 4, and the model
  comparison tests.
- `plot_fig5_patterns.py` (the brains; without a display, run it with
  `QT_QPA_PLATFORM=offscreen`), then `plot_fig5_combined.py`: Fig. 5.
- `plot_fig6_stability.py`, `plot_fig7_freq_selection.py`,
  `plot_fig8_age_prediction_errors.py`: Figs. 6-8.
- `make_source_data.py`: the source data of Figs. 3-8 (one Excel tab per
  figure).
