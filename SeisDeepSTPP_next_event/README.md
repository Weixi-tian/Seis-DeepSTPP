# Next-event forecasting with Seis-DeepSTPP and DeepSTPP

This module trains and evaluates **Seis-DeepSTPP** and **DeepSTPP** [1]. The
DeepSTPP baseline uses the earthquake forecasting implementation of Tian et al.
[2]. The experiments use five observed California catalogs and two synthetic
catalog variants from [Datasets](../Datasets/README.md). Run this module in the
`deepstpp_etas` Conda environment
([installation instructions](../README.md#installation)).

## Catalogs and configurations

| Catalog | Config prefix | Magnitude cutoff |
| --- | --- | ---: |
| ComCat | `ComCat_M25` | 2.5 |
| SCEDC | `SCEDC_M25` | 2.5 |
| SanJac | `Sanjac_M10` | 1.0 |
| SaltonSea | `SaltonSea_M10` | 1.0 |
| WHITE | `White_M06` | 0.6 |
| Synthetic (complete) | `Simulated_M20` | 2.0 |
| Synthetic (incomplete) | `Simulated_incomplete_M20` | 2.0 |

Configs are provided for histories of 20, 50, 100, 200, 300, 500, and 1,000
events. Filenames end in `_power_power_kdedeep_mag2.yaml` for Seis-DeepSTPP
or `_exp_gaussian.yaml` for DeepSTPP. The `ghost_use/` and `no_ghost/`
subdirectories indicate whether representative points are enabled.

## Train from scratch

Select entries in the `configs` array in
[`run_seisdeepstpp_next_event.bash`](../run_seisdeepstpp_next_event.bash).
Use paths relative to `configs/` and omit `.yaml`. For example,
`ghost_use/ComCat_M25_1000_1554_power_power_kdedeep_mag2` selects
Seis-DeepSTPP on ComCat with a history of 1,000 events. Choose `Test` for a
one-epoch smoke test.

From the repository root, run:

```bash
bash run_seisdeepstpp_next_event.bash
```

The script trains the model and evaluates the checkpoint selected on the
validation set. Logs, checkpoints, mean and event-wise log-likelihoods, and
event-level parameters are written under `outputs/`.

**Keep a copy of the first run before switching between `ghost_use` and
`no_ghost`.** Both groups write to the same output directory, and matching
configs can overwrite each other's results and best checkpoint.

## Reproduce the paper results

`results_for_reproduction/` contains trained `.pt` checkpoints, mean and
event-wise log-likelihoods, and event-level parameters. Use the archived scores
for the original numerical values reported in the paper.

To recompute the scores without retraining, select a matching config and
checkpoint in the `jobs` array of
[`run_seisdeepstpp_next_event_eval.bash`](../run_seisdeepstpp_next_event_eval.bash).
Entries use `config_path|checkpoint_path`: the config is relative to
`configs/` without `.yaml`, and the checkpoint is relative to
`results_for_reproduction/checkpoints/` with `.pt`. From the repository root:

```bash
bash run_seisdeepstpp_next_event_eval.bash
```

Evaluation writes logs, scores, and parameters to
`outputs/evaluation/<group>/` (`ghost_use` or `no_ghost`) without modifying
the archive. 

## References

1. Zhou, Z., Yang, X., Rossi, R., Zhao, H., & Yu, R. (2022). [Neural Point Process for Learning Spatiotemporal Event Dynamics](https://proceedings.mlr.press/v168/zhou22a.html). *Proceedings of Machine Learning Research*, 168, 777-789.
2. Tian, W., Stockman, S., Zhang, Y., & Werner, M. J. (2026). [Can Domain-Informed Design Improve Neural Spatio-Temporal Point Processes for Earthquake Forecasting?](https://doi.org/10.1029/2025EF007318). *Earth's Future*, 14, e2025EF007318.
