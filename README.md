# Flexible Seismology-Informed Neural Point Processes Improve Earthquake Forecasting

This repository accompanies the paper by Weixi Tian et al. (2026). The GitHub
repository provides the implementation of **Seis-DeepSTPP** for next-event and
next-day earthquake forecasting, along with model configurations and scripts
for training, evaluation, and plotting. The next-event baselines include
full-history ETAS [1], ETAS-Truncated and ST-NKF [2], and DeepSTPP. The next-day
evaluation uses the California forecasting experiment of Bayona et al. [3]
from the Collaboratory for the Study of Earthquake Predictability (CSEP) [4].

**To reproduce the paper's results, figures, and tables, download the complete
[reproduction package on Zenodo](https://doi.org/10.5281/zenodo.25077525) [5].**
The GitHub checkout alone is not sufficient for full reproduction.

## Repository guide

| Module | Contents |
| --- | --- |
| [Datasets](Datasets/README.md) | Preprocessing notebooks and documentation for the real and synthetic earthquake catalogs. |
| [SeisDeepSTPP_next_event](SeisDeepSTPP_next_event/README.md) | Train and evaluate Seis-DeepSTPP and DeepSTPP for next-event forecasting. |
| [SeisDeepSTPP_next_day](SeisDeepSTPP_next_day/README.md) | Generate, smooth, and evaluate daily forecasts for California. |
| [ETAS](ETAS/README.md) | Fit and evaluate the full-history ETAS baseline. |
| [ST-NKF](ST-NKF/README.md) | Train and evaluate the finite-history ST-NKF and ETAS-Truncated baselines. |
| [Figures](Figures/README.md) | Reproduce the paper's computational figures and supplementary tables using the Zenodo archive. |

## Installation

Two Conda environments are provided. From the project root, create the
environment for the models you plan to run:

```bash
# Seis-DeepSTPP (next-event and next-day) and full-history ETAS
conda env create -f environment.deepstpp_etas.yml

# ST-NKF and ETAS-Truncated
conda env create -n NKF_ETAS -f environment.st_nkf.yml
```

## Run the experiments

From the project root, edit the `configs` or `jobs` array near the top of
the relevant script, then run the command you need. The commands below
require the corresponding catalogs or saved inputs from the Zenodo package
in the expected directories.

| Task | Command |
| --- | --- |
| Train and evaluate Seis-DeepSTPP or DeepSTPP for next-event forecasting | `bash run_seisdeepstpp_next_event.bash` |
| Recompute next-event scores from saved Seis-DeepSTPP or DeepSTPP checkpoints, without retraining | `bash run_seisdeepstpp_next_event_eval.bash` |
| Generate Seis-DeepSTPP next-day forecasts for California | `bash run_seisdeepstpp_next_day.bash` |
| Fit and score full-history ETAS | `bash run_etas.bash` |
| Train and score ST-NKF or ETAS-Truncated | `bash run_st_nkf.bash` |
| Recompute scores from saved ST-NKF or ETAS-Truncated checkpoints, without retraining | `bash run_st_nkf_eval.bash` |

New runs write to each module's `outputs/` directory. See the module READMEs
for experiment settings and instructions for using the archived inputs.

## Reproduce the paper

Download the complete Zenodo package [5] and extract it with its directory
structure intact. Run the reproduction commands from the extracted project
root. The archive includes the earthquake catalogs, trained checkpoints,
scores, learned parameters, and forecasts used in the paper. The saved model
inputs and results are stored in each module's `results_for_reproduction/`
directory.

To regenerate the paper's computational figures and supplementary tables,
open [Figures/plot.ipynb](Figures/plot.ipynb) in the extracted package and select
the `deepstpp_etas` kernel. The notebook reads the archived results directly;
no retraining or forecast regeneration is needed. Figure 1 was drawn manually.

## References

1. Mizrahi, L., Nandan, S., & Wiemer, S. (2021). [Embracing Data Incompleteness for Better Earthquake Forecasting](https://doi.org/10.1029/2021JB022379). *Journal of Geophysical Research: Solid Earth*, 126, e2021JB022379.
2. Zhan, C., Wu, S., Zhuang, J., & Gao, S. (2026). [A Spatio-Temporal Neural Kernel Function Model for Earthquake Clustering: Bridging ETAS and Neural Point Processes](https://doi.org/10.1029/2025JH001110). *Journal of Geophysical Research: Machine Learning and Computation*, 3, e2025JH001110.
3. Bayona, J. A., Serafini, F., Silva, F., et al. (2026). [Select earthquake forecasting models demonstrate consistency with prospective decadal observations in California](https://doi.org/10.1038/s41467-026-76243-7). *Nature Communications*, 17, 9444.
4. [Collaboratory for the Study of Earthquake Predictability (CSEP)](https://cseptesting.org/). Official project website.
5. Tian, W., Stockman, S., Chengxiang, Z., Werner, M., & Zhang, Y. (2026). [Flexible Seismology-Informed Neural Point Processes Improve Earthquake Forecasting](https://doi.org/10.5281/zenodo.25077525) [Computer software]. Zenodo.
