#!/bin/bash
#SBATCH --job-name=dlfc_occlusion
#SBATCH --output=/scratch/nbe/restmeg/dlfc_age/slurm_logs/occlusion-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/dlfc_age/error_logs/occlusion_%A_%a.err
#SBATCH --time=1:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-35
# Occlusion analysis of the trained source-level m2_sym3d runs
# (dl_03 --occlusion, no training): the outer test fold is predicted by the
# inner models with the row-col ROIs or 100 random parcel sets of the same
# size occluded. Needs the patterns (sh/extract_patterns.sh).
# One task per (source dataset, outer fold),
# task = dataset_idx * 12 + outer_fold. Writes
# dl_models/predictions/occlusion/m2_sym3d_<data_id>_outer<kk>_run0.csv.

PIPELINE_PATH=/scratch/nbe/restmeg/dlfc_age/dlfc_age_pipeline

ml purge
ml mamba

source activate agepred

cd "$PIPELINE_PATH" || exit 1

# mneflow: as in sh/train_dl_models_source.sh (MNEFLOW_PATH=/path/to/mneflow sbatch ...)
if [[ -n "$MNEFLOW_PATH" ]]; then
    export PYTHONPATH="$MNEFLOW_PATH${PYTHONPATH:+:$PYTHONPATH}"
fi
python -c "import mneflow; print('Using mneflow from', mneflow.__file__)" || exit 1

job_id="$SLURM_ARRAY_TASK_ID"
outer_fold=$((job_id % 12))
# The source datasets 0-2 (wPLI, AEC, AEC + wPLI) by default; e.g. only
# AEC + wPLI: PATTERN_DATASETS=2 sbatch --array=0-11 <this script>
datasets=(${PATTERN_DATASETS:-0 1 2})
dataset_idx=${datasets[$((job_id / 12))]}

echo "Occlusion of m2_sym3d, dataset index $dataset_idx, outer fold $outer_fold"
srun python dl_03_train_dl_models.py m2_sym3d "$dataset_idx" "$outer_fold" 0 --occlusion || exit 1
echo "Completed"
