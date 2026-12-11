#!/usr/bin/env bash
# Train next-event forecasting models from scratch, then evaluate the best
# checkpoint selected on the validation set.
# Choose configs in the array below. Test.yaml is a one-epoch smoke test.
# From the repository root, run: bash run_seisdeepstpp_next_event.bash
# Under SeisDeepSTPP_next_event/outputs/, logs are in logs/, summary scores in
# loglikelihood_mean/, event-wise scores in loglikelihood/, parameters in
# params/, and the best checkpoints in checkpoints/.

set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepstpp_etas

# set the base directory
BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
EVENT_DIR="$BASE_DIR/SeisDeepSTPP_next_event"
OUTDIR="$EVENT_DIR/outputs/logs"

# Paths relative to configs/, without the .yaml extension.
configs=(
    # "ghost_use/SaltonSea_M10_20_1554_power_power_kdedeep_mag2"
    # "ghost_use/ComCat_M25_1000_1554_power_power_kdedeep_mag2"
    # "ghost_use/SCEDC_M25_1000_1554_power_power_kdedeep_mag2"
    # "ghost_use/Sanjac_M10_1000_1554_power_power_kdedeep_mag2"
    "Test"
)

cd -- "$EVENT_DIR"
mkdir -p -- "$OUTDIR"

echo "Working directory: $(pwd)"
echo "Start time: $(date)"
echo "----------------------------------"

for cfg in "${configs[@]}"; do
    LOG_FILE="$OUTDIR/${cfg##*/}.out"
    echo ">>> Running $cfg at $(date)"
    echo "    Log: $LOG_FILE"

    setsid /usr/bin/time -v python -u train.py --config "configs/$cfg" > "$LOG_FILE" 2>&1 &
    LEADER_PID=$!
    STATUS=0
    wait "$LEADER_PID" || STATUS=$?
    kill -- "-$LEADER_PID" 2>/dev/null || true

    if (( STATUS != 0 )); then
        echo ">>> Failed $cfg (exit $STATUS). See $LOG_FILE" >&2
        exit "$STATUS"
    fi

    echo ">>> Done $cfg at $(date)"
    sleep 3
done

echo "All SeisDeepSTPP jobs finished at $(date)"
