#!/bin/bash
#SBATCH --job-name=mlfc_age
#SBATCH --output=/scratch/nbe/restmeg/dlfc_age/slurm_logs/age_pred_ml-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/dlfc_age/error_logs/errors_%A_%a.err
#SBATCH --time=36:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --array=0-63
# One task per ML model and feature set (ml_02 runs its 12 outer folds, each
# with a grid search over 11 inner folds plus 11 ensemble fits):
#   task = (version*2 + level)*16 + metric*8 + graph*4 + model
# version 0 frequency bands, 1 all frequencies; level 0 source, 1 sensor;
# metric 0 wpli, 1 aec; graph 0/1; model 0 ridge, 1 svr, 2 rf, 3 gbr.
# So the feature sets are blocks of 16 tasks:
#   0-15 source bands, 16-31 sensor bands, 32-47 source all frequencies,
#   48-63 sensor all frequencies
# and e.g. --array=3-63:4 runs only GBR.
#
# Resources differ a lot between models and blocks: sh/submit_ml_models.sh
# submits four groups with their resources.

set -e

PIPELINE_PATH=/scratch/nbe/restmeg/dlfc_age/dlfc_age_pipeline

ml purge
ml mamba

source activate agepred

cd "$PIPELINE_PATH" || exit 1
echo "Starting analysis"

metrics=("wpli" "aec")
models=("ridge" "svr" "rf" "gbr")

job_id="$SLURM_ARRAY_TASK_ID"
model_idx=$((job_id % 4))
use_graph_features=$(((job_id / 4) % 2))
metric_idx=$(((job_id / 8) % 2))
sensor_space=$(((job_id / 16) % 2))
all_freqs=$((job_id / 32))

metric=${metrics[metric_idx]}
model=${models[model_idx]}

args=()
if [[ "$use_graph_features" -eq 1 ]]; then
    args+=(--use-graph-features)
fi
if [[ "$sensor_space" -eq 1 ]]; then
    args+=(--sensor-space)
fi
if [[ "$all_freqs" -eq 1 ]]; then
    args+=(--use-all-freqs)
fi

echo "Running model $model with metric $metric, graph_features=$use_graph_features, sensor_space=$sensor_space, all_freqs=$all_freqs"
srun python ml_02_train_models.py "$model" "$metric" "${args[@]}"
echo "Completed analysis"
