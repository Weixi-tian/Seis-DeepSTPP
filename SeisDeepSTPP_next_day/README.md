# Next-day forecasting with Seis-DeepSTPP

This module uses a trained Seis-DeepSTPP model to generate daily gridded
earthquake forecasts for California. It uses the bundled ComCat catalog
(`ComCat_catalog-1971.csv`) and compares forecasts with the California
CSEP experiment [1, 2]. Run this module in the `deepstpp_etas` Conda environment
([installation instructions](../README.md#installation)).

## Model training and checkpoint

Train Seis-DeepSTPP in the [next-event module](../SeisDeepSTPP_next_event/README.md).
This module only generates forecasts. A trained ComCat checkpoint is already
provided in `results_for_reproduction/checkpoints/`, and both forecast configs
use it by default. No retraining is needed. To use your own trained ComCat
model, set `paths.checkpoints` in the forecast config to its `.pt` file.

## Forecast configurations

| Run | Config | Period | Smoothing |
| --- | --- | --- | --- |
| Quick test (default) | `configs/TEST.yaml` | `test` | No |
| Paper benchmark | `configs/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971.yaml` | `benchmark` | 2.75 km power-law |

The benchmark covers August 2007 through June 2018.

## Generate forecasts

The `jobs` array in
[`run_seisdeepstpp_next_day.bash`](../run_seisdeepstpp_next_day.bash)
uses `config|period|smooth` entries. By default,
`configs/TEST.yaml|test|false` is enabled, so the first run generates test
forecasts from the bundled checkpoint without smoothing. From the repository
root, run:

```bash
bash run_seisdeepstpp_next_day.bash
```

The launcher generates forecasts for the entire selected period in one run,
using `n_jobs` workers to process forecast days in parallel. It does not split
the period into year chunks or train the model. Forecast NPZ files go to
`outputs/forecast/`; logs go to `outputs/logs/`.

## Reproduce the paper results

To regenerate the paper's forecasts, disable the test job and enable the
`benchmark` entry with `smooth=true` in
[`run_seisdeepstpp_next_day.bash`](../run_seisdeepstpp_next_day.bash).
Run the launcher from the repository root. The benchmark config loads the
trained model directly from `results_for_reproduction/checkpoints/` and
writes the raw and smoothed forecasts to `outputs/forecast/`.

To use the original forecasts without running new simulations, see
[`results_for_reproduction/`](results_for_reproduction/):

| Directory | Contents |
| --- | --- |
| `checkpoints/` | Trained model used to generate the next-day forecasts. |
| `forecast/` | Annual forecast chunks, the merged raw forecast, and the 2.75 km smoothed forecast used in the paper. |
| `CSEP_California_Experiments/` | California benchmark inputs for reproducing the paper figures. |
| `Poisson_scores/` | Baseline Poisson scores for reproducing the paper figures. |

## References

1. Bayona, J. A., Serafini, F., Silva, F., et al. (2026). [Select earthquake forecasting models demonstrate consistency with prospective decadal observations in California](https://doi.org/10.1038/s41467-026-76243-7). *Nature Communications*, 17, 9444.
2. Serafini, F., Bayona, J. A., Silva, F., et al. (2025). [A benchmark database of ten years of prospective next-day earthquake forecasts in California from the Collaboratory for the Study of Earthquake Predictability](https://doi.org/10.1038/s41597-025-05766-3). *Scientific Data*, 12, 1501.

## Appendix: Run the benchmark in parallel on a cluster

As an alternative to the Bash launcher, submit one job per calendar-year
chunk. On a Slurm cluster, run the following from `SeisDeepSTPP_next_day/`.
The array submits chunks 0 through 11, with up to four chunks running at
once. Adjust the resource requests to match your cluster.

```bash
export FORECAST_CONFIG=configs/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971.yaml
sbatch --array=0-11%4 --cpus-per-task=4 \
  --wrap='export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  conda run --no-capture-output -n deepstpp_etas python -u run_forecast.py forecast \
    --config "$FORECAST_CONFIG" --period benchmark \
    --chunk-index "$SLURM_ARRAY_TASK_ID" --n-jobs "$SLURM_CPUS_PER_TASK" --npz-only'
```

When all 12 jobs have finished, merge the chunks in `outputs/forecast/` and
apply the paper's 2.75 km power-law smoothing to the merged forecast. Run
these commands from `SeisDeepSTPP_next_day/`:

```bash
conda activate deepstpp_etas
cfg=configs/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971.yaml
python utils/merge_forecast_chunks.py --config "$cfg" --period benchmark
stem=ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_benchmark_simu10000_step10000
python utils/smooth_seis_forecast.py \
  --in-npz "outputs/forecast/${stem}.npz" \
  --kernel powerlaw --bandwidth-km 2.75
```

Both the merged and smoothed forecasts are saved in `outputs/forecast/`.
Existing files with the same names are replaced.
