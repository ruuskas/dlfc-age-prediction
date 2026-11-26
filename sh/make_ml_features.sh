#!/bin/bash
#SBATCH --job-name=ml_features
#SBATCH --output=/scratch/nbe/restmeg/dlfc_age/slurm_logs/make_ml_features-%A_%a.out
#SBATCH --error=/scratch/nbe/restmeg/dlfc_age/error_logs/errors_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16

PIPELINE_PATH=/scratch/nbe/restmeg/dlfc_age/dlfc_age_pipeline

ml purge
ml mamba
source activate agepred

cd "$PIPELINE_PATH" || exit 1

srun python fc_03_average_connectivity_fbands.py
srun python ml_01_make_features.py
