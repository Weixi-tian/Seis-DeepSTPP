# Next-event forecasting with ST-NKF and ETAS-Truncated

This module trains and evaluates the finite-history baselines **ST-NKF** and
**ETAS-Truncated** using the implementation of Zhan et al. [1]. Both models
use the five observed earthquake catalogs in [Datasets](../Datasets/README.md).
Run this module in the `NKF_ETAS` Conda environment
([installation instructions](../README.md#installation)).

## Catalogs and settings

| Catalog | Magnitude cutoff |
| --- | ---: |
| ComCat | 2.5 |
| SCEDC | 2.5 |
| SanJac | 1.0 |
| SaltonSea | 1.0 |
| WHITE | 0.6 |

Jobs use the format `model|history_length|catalog|seed`, with `neural` for
ST-NKF and `empirical` for ETAS-Truncated. The validation sweep uses seed
42 and histories of 20, 50, 100, 200, 300, 500, and 1,000 events. For
both models, the paper uses 1,000 events for test-set evaluation in all five
catalogs.

## Train from scratch

Select entries in the `jobs` array of [`run_st_nkf.bash`](../run_st_nkf.bash).
For example, `neural|1000|SCEDC|42` trains ST-NKF on SCEDC. From the
repository root, run:

```bash
bash run_st_nkf.bash
```

The script writes checkpoints to `outputs/checkpoints/`, mean log-likelihood
JSON files to `outputs/loglikelihood_mean/`, event-wise CSV files to
`outputs/loglikelihood/`, and logs to `outputs/logs/`.

## Reproduce the paper results

[`results_for_reproduction/checkpoints/`](results_for_reproduction/checkpoints/)
contains 70 trained checkpoints: two models, five catalogs, and seven history
lengths. Each checkpoint includes `weights.h5` and `metadata.json`. Archived
mean and event-wise scores are also available under
`results_for_reproduction/loglikelihood_mean/` and
`results_for_reproduction/loglikelihood/`.

Select matching jobs in [`run_st_nkf_eval.bash`](../run_st_nkf_eval.bash). The
script uses the bundled checkpoints by default. Choose `L=1000` for the
paper's test-set comparison or the other lengths to recompute the validation
sweep. From the repository root, run:

```bash
bash run_st_nkf_eval.bash
```

The script evaluates without retraining and writes the mean scores,
event-wise scores, and logs to `outputs/evaluation/<model>/`, leaving the
archive unchanged. To evaluate your own trained checkpoints instead, select
`outputs/checkpoints/` as the checkpoint source in the same launcher.

## References

1. Zhan, C., Wu, S., Zhuang, J., & Gao, S. (2026). [A Spatio-Temporal Neural Kernel Function Model for Earthquake Clustering: Bridging ETAS and Neural Point Processes](https://doi.org/10.1029/2025JH001110). *Journal of Geophysical Research: Machine Learning and Computation*, 3, e2025JH001110.
