#!/bin/bash
#SBATCH --job-name=dlfc_age
#SBATCH --output=/scratch/nbe/restmeg/dlfc_age/slurm_logs/age_prediction-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/dlfc_age/error_logs/errors_%A_%a.err
#SBATCH --time=5:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-107
# Source-space datasets only: 3 models x 3 source datasets (indices 0-2) x 12
# outer folds. task = (model_idx * 3 + dataset_idx) * 12 + outer_fold.
# Source runs take 1-2 h (wPLI, AEC) and up to 3.3 h (AEC + wPLI, 64 channels),
# up to 6 GB. The sensor datasets: sh/train_dl_models_sensor.sh.
# To rerun single tasks (e.g. ones that failed or timed out), pass their
# indices: sbatch --array=5,40 sh/train_dl_models_source.sh

PIPELINE_PATH=/scratch/nbe/restmeg/dlfc_age/dlfc_age_pipeline

ml purge
ml mamba

source activate agepred

cd "$PIPELINE_PATH" || exit 1

# mneflow: by default the one installed in the environment. To use another
# copy (e.g. a clone of github.com/ruuskas/mneflow, branch dev), submit with
#   MNEFLOW_PATH=/path/to/mneflow sbatch ...
if [[ -n "$MNEFLOW_PATH" ]]; then
    export PYTHONPATH="$MNEFLOW_PATH${PYTHONPATH:+:$PYTHONPATH}"
fi
python -c "import mneflow; print('Using mneflow from', mneflow.__file__)" || exit 1
echo "Starting analysis"

models=("m1_depthwise" "m2_sym3d" "m3_conv3d")

job_id="$SLURM_ARRAY_TASK_ID"
outer_fold=$((job_id % 12))
dataset_idx=$(((job_id / 12) % 3))
model_idx=$((job_id / 36))
run_idx=0
model_name=${models[model_idx]}

echo "Running model $model_name on dataset index $dataset_idx, outer fold $outer_fold, run index $run_idx"
srun python dl_03_train_dl_models.py "$model_name" "$dataset_idx" "$outer_fold" "$run_idx" || exit 1
echo "Completed analysis"
