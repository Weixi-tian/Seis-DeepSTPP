#!/usr/bin/env bash
# Train and score the finite-history baselines on the shared earthquake catalogs.
# Edit jobs below, then run: bash run_st_nkf.bash
# Requires NKF_ETAS (see ST-NKF/environment/environment.st_nkf.yml).
# ST_NKF_CONDA_ENV overrides the environment name.
# Outputs: ST-NKF/outputs/{checkpoints,logs,loglikelihood,loglikelihood_mean,kernel_diagnostics}/.

set -eo pipefail

# Each entry is model|history_length|catalog|seed, run in order.
# empirical = ETAS-Truncated; neural = ST-NKF.
# Catalogs: ComCat, SCEDC, SanJac, SaltonSea, WHITE.
jobs=(
    # Paper test results: L=1000. 
    "empirical|1000|ComCat|42"
    "neural|1000|ComCat|42"
    "empirical|1000|SCEDC|42"
    "neural|1000|SCEDC|42"
    "empirical|1000|SanJac|42"
    "neural|1000|SanJac|42"
    "empirical|1000|SaltonSea|42"
    "neural|1000|SaltonSea|42"
    "empirical|1000|WHITE|42"
    "neural|1000|WHITE|42"

    # Supplementary Figure S1: L=20
    "empirical|20|ComCat|42"
    "neural|20|ComCat|42"
    "empirical|20|SCEDC|42"
    "neural|20|SCEDC|42"
    "empirical|20|SanJac|42"
    "neural|20|SanJac|42"
    "empirical|20|SaltonSea|42"
    "neural|20|SaltonSea|42"
    "empirical|20|WHITE|42"
    "neural|20|WHITE|42"

    # Supplementary Figure S1: L=50
    "empirical|50|ComCat|42"
    "neural|50|ComCat|42"
    "empirical|50|SCEDC|42"
    "neural|50|SCEDC|42"
    "empirical|50|SanJac|42"
    "neural|50|SanJac|42"
    "empirical|50|SaltonSea|42"
    "neural|50|SaltonSea|42"
    "empirical|50|WHITE|42"
    "neural|50|WHITE|42"

    # Supplementary Figure S1: L=100
    "empirical|100|ComCat|42"
    "neural|100|ComCat|42"
    "empirical|100|SCEDC|42"
    "neural|100|SCEDC|42"
    "empirical|100|SanJac|42"
    "neural|100|SanJac|42"
    "empirical|100|SaltonSea|42"
    "neural|100|SaltonSea|42"
    "empirical|100|WHITE|42"
    "neural|100|WHITE|42"

    # Supplementary Figure S1: L=200
    "empirical|200|ComCat|42"
    "neural|200|ComCat|42"
    "empirical|200|SCEDC|42"
    "neural|200|SCEDC|42"
    "empirical|200|SanJac|42"
    "neural|200|SanJac|42"
    "empirical|200|SaltonSea|42"
    "neural|200|SaltonSea|42"
    "empirical|200|WHITE|42"
    "neural|200|WHITE|42"

    # Supplementary Figure S1: L=300
    "empirical|300|ComCat|42"
    "neural|300|ComCat|42"
    "empirical|300|SCEDC|42"
    "neural|300|SCEDC|42"
    "empirical|300|SanJac|42"
    "neural|300|SanJac|42"
    "empirical|300|SaltonSea|42"
    "neural|300|SaltonSea|42"
    "empirical|300|WHITE|42"
    "neural|300|WHITE|42"

    # Supplementary Figure S1: L=500
    "empirical|500|ComCat|42"
    "neural|500|ComCat|42"
    "empirical|500|SCEDC|42"
    "neural|500|SCEDC|42"
    "empirical|500|SanJac|42"
    "neural|500|SanJac|42"
    "empirical|500|SaltonSea|42"
    "neural|500|SaltonSea|42"
    "empirical|500|WHITE|42"
    "neural|500|WHITE|42"
)

# Locate the module relative to this launcher and activate its environment.
BASE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$BASE_DIR/ST-NKF"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ST_NKF_CONDA_ENV:-NKF_ETAS}"

log_dir=outputs/logs
mkdir -p -- "$log_dir"

# Run each experiment in order and stream its output to a separate log.
for job in "${jobs[@]}"; do
    IFS='|' read -r model history catalog seed <<< "$job"
    case "$model" in
        empirical) model_name=ETAS-Truncated ;;
        neural) model_name=ST-NKF ;;
        *) echo "Unknown model: $model (expected empirical or neural)" >&2; exit 2 ;;
    esac
    log_file="$log_dir/${catalog}_${model_name}_L${history}_seed${seed}.out"
    echo ">>> Running $model ($catalog, L=$history, seed=$seed) at $(date)" | tee "$log_file"
    python -u model/nkf_and_etas-seed.py "$model" "$history" "$catalog" "$seed" \
        2>&1 | tee -a "$log_file"
    echo ">>> Done $model ($catalog, L=$history, seed=$seed) at $(date)" | tee -a "$log_file"
done
