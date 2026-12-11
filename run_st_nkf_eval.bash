#!/usr/bin/env bash
# Score saved finite-history checkpoints without training.
# Edit jobs below, then run: bash run_st_nkf_eval.bash
# Select a checkpoint source below. All scores go to ST-NKF/outputs/evaluation/.

set -eo pipefail

# Each entry is model|history_length|catalog|seed, matching the training job.
jobs=(
    "empirical|1000|SaltonSea|42"
    # "neural|1000|SaltonSea|42"
    # "neural|1000|SCEDC|42"
)

BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
MODULE_DIR="$BASE_DIR/ST-NKF"
LOCAL_CHECKPOINT_DIR="$MODULE_DIR/outputs/checkpoints"
REPRODUCTION_CHECKPOINT_DIR="$MODULE_DIR/results_for_reproduction/checkpoints"

# Use checkpoints from your own training runs, or switch to the paper archive.
# CHECKPOINT_DIR="$LOCAL_CHECKPOINT_DIR"
CHECKPOINT_DIR="$REPRODUCTION_CHECKPOINT_DIR"
CHECKPOINT_DIR=${ST_NKF_CHECKPOINT_DIR:-"$CHECKPOINT_DIR"}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ST_NKF_CONDA_ENV:-NKF_ETAS}"

for job in "${jobs[@]}"; do
    IFS='|' read -r model history catalog seed <<< "$job"
    case "$model" in
        empirical) model_name=ETAS-Truncated ;;
        neural) model_name=ST-NKF ;;
        *) echo "Unknown model: $model (expected empirical or neural)" >&2; exit 2 ;;
    esac
    stem="${catalog}_${model_name}_L${history}_seed${seed}"
    checkpoint="$CHECKPOINT_DIR/$stem"
    if [[ ! -f "$checkpoint/metadata.json" || ! -f "$checkpoint/weights.h5" ]]; then
        echo "Checkpoint not found or incomplete: $checkpoint" >&2
        exit 1
    fi

    log_dir="$MODULE_DIR/outputs/evaluation/$model_name/logs"
    mkdir -p -- "$log_dir"
    log_file="$log_dir/$stem.out"
    echo ">>> Evaluating $stem from $checkpoint" | tee "$log_file"
    python -u "$MODULE_DIR/model/nkf_and_etas-seed.py" "$model" "$history" "$catalog" "$seed" \
        --eval-only --checkpoint "$checkpoint" 2>&1 | tee -a "$log_file"
done
