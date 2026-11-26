#!/bin/bash
# Submit all ML tasks of sh/train_ml_models.sh in four groups, each with its
# own resources (task = (version*2 + level)*16 + metric*8 + graph*4 + model;
# tasks 0-47: bands and source all frequencies, 48-63: sensor all
# frequencies; model 0 ridge, 1 svr, 2 rf, 3 gbr).
# Estimated run times per task:
#   RR, SVR: < 1 h, sensor all frequencies 4-9 h (dominated by the PCA)
#   RF, GBR (16 cores): 2-9 h, sensor all frequencies 8-12 h
# Run from the pipeline folder: bash sh/submit_ml_models.sh

set -e
cd "$(dirname "$0")/.."

# RR and SVR: bands (source, sensor) and source all frequencies
sbatch --cpus-per-task=4 --mem=16G --time=4:00:00 \
    --array=0-47:4,1-47:4 "$@" sh/train_ml_models.sh
# RR and SVR: sensor all frequencies (large PCA)
sbatch --cpus-per-task=4 --mem=64G --time=16:00:00 \
    --array=48-63:4,49-63:4 "$@" sh/train_ml_models.sh
# RF and GBR: bands (source, sensor) and source all frequencies
sbatch --cpus-per-task=16 --mem=32G --time=24:00:00 \
    --array=2-47:4,3-47:4 "$@" sh/train_ml_models.sh
# RF and GBR: sensor all frequencies
sbatch --cpus-per-task=16 --mem=80G --time=36:00:00 \
    --array=50-63:4,51-63:4 "$@" sh/train_ml_models.sh
