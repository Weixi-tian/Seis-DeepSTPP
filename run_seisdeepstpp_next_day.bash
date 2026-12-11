#!/usr/bin/env bash
# Forecast using the paper's trained next-day checkpoint (no training).
# Edit jobs below, then run: bash run_seisdeepstpp_next_day.bash

set -eo pipefail

# Each entry is config|period|smooth (true or false), run in order.
jobs=(
    "configs/TEST.yaml|test|false"
    # "configs/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971.yaml|benchmark|true"
)
n_jobs=4

BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$BASE_DIR/SeisDeepSTPP_next_day"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepstpp_etas

# One numerical thread per day-level worker.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

log_dir=outputs/logs
mkdir -p -- "$log_dir"

for job in "${jobs[@]}"; do
    IFS='|' read -r config period smooth <<< "$job"
    name=${config##*/}
    log_file="$log_dir/${name%.yaml}_${period}.out"
    echo "Running $config ($period)" | tee "$log_file"
    python -u run_forecast.py forecast --config "$config" --period "$period" \
        --n-jobs "$n_jobs" --npz-only 2>&1 | tee -a "$log_file"

    if [[ $smooth == true ]]; then
        raw_npz=$(python - "$config" "$period" <<'PY'
from pathlib import Path
import sys
from run_forecast import load_config

config_path, period = sys.argv[1:]
cfg = load_config(config_path)
output = Path(cfg["paths"].get("output_dir", "outputs/forecast"))
model = cfg["model"]
sims = model.get("n_simulations", 1000)
steps = model.get("n_steps", 200)
print(output / f"{Path(config_path).stem}_{period}_simu{sims}_step{steps}.npz")
PY
        )
        python -u utils/smooth_seis_forecast.py --in-npz "$raw_npz" \
            --kernel powerlaw --bandwidth-km 2.75 2>&1 | tee -a "$log_file"
    fi
done
