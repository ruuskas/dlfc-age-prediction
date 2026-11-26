#!/bin/bash
#SBATCH --job-name=dlfc_patterns
#SBATCH --output=/scratch/nbe/restmeg/dlfc_age/slurm_logs/patterns-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/dlfc_age/error_logs/patterns_%A_%a.err
#SBATCH --time=0:30:00
#SBATCH --mem=6G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-35
# Spatial patterns and ROIs of the trained source-level m2_sym3d runs
# (dl_03 --no-train): one task per (source dataset, outer fold),
# task = dataset_idx * 12 + outer_fold. Writes patterns.pkl to each run's
# folder dl_models/runs/m2_sym3d_<data_id>_outer<kk>_run0/.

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

echo "Extracting patterns of m2_sym3d, dataset index $dataset_idx, outer fold $outer_fold"
srun python dl_03_train_dl_models.py m2_sym3d "$dataset_idx" "$outer_fold" 0 --no-train || exit 1
echo "Completed"
