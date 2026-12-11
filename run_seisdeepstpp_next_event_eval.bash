#!/usr/bin/env bash

### Reproduce the paper's next-event forecast scores using trained checkpoints, without retraining. 
# The checkpoints are in
# "SeisDeepSTPP_next_event/results_for_reproduction/checkpoints/".
# In jobs below, enable the matching config and checkpoint for each run.
# From the repository root, run: bash run_seisdeepstpp_next_event_eval.bash
### Scores and logs are saved under SeisDeepSTPP_next_event/outputs/evaluation/.

set -e

BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
EVENT_DIR="$BASE_DIR/SeisDeepSTPP_next_event"
REPRODUCTION_DIR="$EVENT_DIR/results_for_reproduction"
CHECKPOINT_DIR="$REPRODUCTION_DIR/checkpoints"
OUTDIR="$EVENT_DIR/outputs/evaluation"

# Each entry pairs a config (relative to configs/, without .yaml)
# with a checkpoint (relative to CHECKPOINT_DIR, including .pt).
# for example: "config_path|checkpoint_path"
jobs=(
    # "ghost_use/SCEDC_M25_1000_1554_power_power_kdedeep_mag2|ghost_trigger_t_m_s_new_reproduce/SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_latest_best.pt"
    "ghost_use/ComCat_M25_1000_1554_power_power_kdedeep_mag2|ghost_trigger_t_m_s_new_reproduce/ComCat_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_latest_best.pt"
    # "no_ghost/SCEDC_M25_1000_1554_power_power_kdedeep_mag2|no_ghost_reproduce/SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_latest_best.pt"
)

if (( $# != 0 )); then
    echo "Usage: bash ${0##*/} (edit the jobs array to select checkpoints)" >&2
    exit 2
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepstpp_etas

cd -- "$EVENT_DIR"
mkdir -p -- "$OUTDIR"

echo "Working directory: $(pwd)"
echo "Checkpoint directory: $CHECKPOINT_DIR"
echo "Start time: $(date)"
echo "----------------------------------"

for job in "${jobs[@]}"; do
    IFS='|' read -r cfg checkpoint_rel <<< "$job" #split the job string into config and checkpoint
    CONFIG="configs/$cfg"
    CHECKPOINT="$CHECKPOINT_DIR/$checkpoint_rel"  #construct the full path to the checkpoint
    for file in "$CONFIG.yaml" "$CHECKPOINT"; do
        if [[ ! -f $file ]]; then
            echo "File not found: $file" >&2
            exit 1
        fi
    done

    GROUP=${cfg%%/*}
    OUTPUT_DIR="$OUTDIR/$GROUP"
    LOG_DIR="$OUTPUT_DIR/logs"
    mkdir -p -- "$LOG_DIR"
    LOG_FILE="$LOG_DIR/${cfg##*/}.out"
    echo ">>> Evaluating $cfg at $(date)"
    echo "    Checkpoint: $CHECKPOINT"
    echo "    Evaluation output: $OUTPUT_DIR"
    echo "    Log: $LOG_FILE"

    setsid /usr/bin/time -v python -u train.py --config "$CONFIG" --eval_only \
        --ckpt_path "$CHECKPOINT" --eval_output_dir "$OUTPUT_DIR" > "$LOG_FILE" 2>&1 &
    LEADER_PID=$!
    STATUS=0
    wait "$LEADER_PID" || STATUS=$?
    kill -- "-$LEADER_PID" 2>/dev/null || true

    if (( STATUS != 0 )); then
        echo ">>> Failed $cfg (exit $STATUS). See $LOG_FILE" >&2
        exit "$STATUS"
    fi

    echo ">>> Done $cfg at $(date)"
done

echo "All SeisDeepSTPP evaluations finished at $(date)"
