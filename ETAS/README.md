# Full-history ETAS

Our full-history ETAS baseline uses the implementation of Mizrahi et al. [1].
Run it in the `deepstpp_etas` Conda environment
([installation instructions](../README.md#installation)).

## Fit and score

Select the catalogs to run in the `configs` array in
[`run_etas.bash`](../run_etas.bash):

| Catalog | Config entry |
| --- | --- |
| ComCat | `ComCat/ComCat25_1980` |
| SCEDC | `SCEDC/SCEDC25` |
| SanJac | `QTM/Sanjac10` |
| SaltonSea | `QTM/SaltonSea10` |
| WHITE | `WHITE/WHITE06` |
| Synthetic (incomplete) | `Synthetic/ETAS_Simulated_incompleted_20` |

From the repository root, run:

```bash
bash run_etas.bash
```

The launcher fits with `invert_etas.py` and scores with `predict_etas.py`.
Results go to `outputs/<catalog>/<setting>/`; logs go to `outputs/logs/`.

## Reproduce the paper results

The paper's parameters and scores are in
`results_for_reproduction/<outputs>/<catalog>/<setting>/`. To score without refitting, copy the archived `parameters_0.json` to the config's output directory
(`data_path`). For example, to reproduce SanJac, run from `ETAS/`:

```bash
conda activate deepstpp_etas
python predict_etas.py QTM/Sanjac10
```

For the complete synthetic catalog, score `Synthetic/ETAS_Simulated_20` with
the saved generating parameters. To match the archived event set, filter the
input to `M >= 2.0` before magnitude binning.

## References

1. Mizrahi, L., Nandan, S., & Wiemer, S. (2021). [Embracing Data Incompleteness for Better Earthquake Forecasting](https://doi.org/10.1029/2021JB022379). *Journal of Geophysical Research: Solid Earth*, 126, e2021JB022379.
