#!/usr/bin/env bash
# Fit full-history ETAS and score the test set for each selected catalog.
# From the repository root, run: bash run_etas.bash
# Enable entries in configs below. Requires Conda and an environment with etas.
# Set ETAS_CONDA_ENV or ETAS_THREADS to override the defaults below.
# Results are written to ETAS/outputs/<catalog>/<setting>/ and replace files
# from earlier runs there. Fit and evaluation logs are in ETAS/outputs/logs/.

set -eo pipefail

BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
ETAS_DIR="$BASE_DIR/ETAS"
LOG_DIR="$ETAS_DIR/outputs/logs"
ETAS_CONDA_ENV=${ETAS_CONDA_ENV:-deepstpp_etas}
ETAS_THREADS=${ETAS_THREADS:-4}

# Paths relative to ETAS/configs/, without the .json extension.
# For the complete synthetic catalog, use predict_etas.py with
# Synthetic/ETAS_Simulated_20 from ETAS/ to score the known generating parameters.
configs=(
    "QTM/Sanjac10"
    # "QTM/SaltonSea10"
    # "WHITE/WHITE06"
    # "SCEDC/SCEDC25"
    # "ComCat/ComCat25_1980"
    # "Synthetic/ETAS_Simulated_incompleted_20"
)

if [[ ! $ETAS_THREADS =~ ^[1-9][0-9]*$ ]]; then
    echo "ETAS_THREADS must be a positive integer." >&2
    exit 2
fi

cd -- "$ETAS_DIR"
for cfg in "${configs[@]}"; do
    if [[ ! -f "configs/$cfg.json" ]]; then
        echo "ETAS configuration not found: $ETAS_DIR/configs/$cfg.json" >&2
        exit 1
    fi
done

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda not found. Initialize Conda or add it to PATH, then retry." >&2
    exit 1
fi
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ETAS_CONDA_ENV"
set -u

export OMP_NUM_THREADS="$ETAS_THREADS"
export MKL_NUM_THREADS="$ETAS_THREADS"
export OPENBLAS_NUM_THREADS="$ETAS_THREADS"

mkdir -p -- "$LOG_DIR"

run_stage() {
    local stage=$1 config=$2 log_file status
    log_file="$LOG_DIR/${config##*/}_${stage}.out"

    echo ">>> ${stage}_etas.py $config started at $(date)" | tee -a "$log_file"
    if /usr/bin/time -v python -u "${stage}_etas.py" "$config" >> "$log_file" 2>&1; then
        echo ">>> ${stage}_etas.py $config finished at $(date)" | tee -a "$log_file"
    else
        status=$?
        echo ">>> ${stage}_etas.py $config failed (exit $status). See $log_file" | tee -a "$log_file" >&2
        return "$status"
    fi
}

echo "Conda environment: $ETAS_CONDA_ENV"
echo "Python: $(command -v python) ($(python -V 2>&1))"
echo "Working directory: $ETAS_DIR"
echo "Threads: $ETAS_THREADS"
echo "Logs: $LOG_DIR"

for cfg in "${configs[@]}"; do
    run_stage invert "$cfg"
    run_stage predict "$cfg"
done

echo "All ETAS jobs finished at $(date)"
