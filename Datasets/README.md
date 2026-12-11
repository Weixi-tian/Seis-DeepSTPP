# Catalog data and reproduction

The five observed catalogs follow the data sources and catalog preparation
of the EarthquakeNPP benchmark [1]. Following Zhan et al. [2], the supplied
catalogs use small random perturbations (jitter) to separate events with
identical locations. Tied timestamps are also jittered where needed. This
step separates coincident events without deleting them.

The synthetic catalogs were generated separately using the ETAS simulator
of Mizrahi et al. [3]. The incomplete version was derived from the same
simulation by applying a time-dependent magnitude threshold after large
events [4].

## Catalog files

The last column lists the **catalog files used for next-event training and
evaluation in the paper**. Use these bundled files to reproduce the study;
the middle column lists the inputs to the preprocessing notebooks. All paths
are relative to `Datasets/`.

| Catalog (source) | Main preprocessing input | Catalog used in the paper |
| --- | --- | --- |
| ComCat [5] | `Comcat/data/raw/1940_2023.csv` | `Comcat/data/Preprocessed_catalog/ComCat_catalog.csv` |
| SCEDC [6] | `SCEDC/data/raw/SCEDC_catalog_sam.csv` | `SCEDC/data/processed_catalog/SCEDC_catalog.csv` |
| SanJac (QTM) [7] | `QTM/SanJac_catalog_zhan.csv` | `QTM/SanJac_catalog.csv` |
| SaltonSea (QTM) [7] | `QTM/SaltonSea_catalog_zhan.csv` | `QTM/SaltonSea_catalog.csv` |
| WHITE [8] | `WHITE/WHITE_catalog_zhan.csv` | `WHITE/WHITE_catalog.csv` |
| Synthetic (complete) [3] | `ETAS_simulated/data/raw/simulated_catalog.csv` | `ETAS_simulated/data/preprocessed_catalog/ETAS_simulated.csv` |
| Synthetic (incomplete) [3, 4] | `ETAS_simulated/data/raw/simulated_catalog.csv` | `ETAS_simulated/data/preprocessed_catalog/ETAS_simulated_incompleted.csv` |

The full-history ETAS configuration for SCEDC reads the magnitude-filtered
`SCEDC/data/processed_catalog/SCEDC_catalog_M25.csv`. The California next-day
forecast workflow uses a separate ComCat file,
`Comcat/data/Preprocessed_catalog/ComCat_catalog-1971.csv`.

## Reproduce the catalogs

Run all cells in the corresponding notebook with its own folder as the working
directory. The regenerated catalogs are written to that folder's `reproduced/`
subdirectory without replacing the supplied training files.

| Catalogs | Notebook | Output directory |
| --- | --- | --- |
| ComCat | [ComCat.ipynb](Comcat/ComCat.ipynb) | `Comcat/reproduced/` |
| SCEDC | [SCEDC_catalog.ipynb](SCEDC/SCEDC_catalog.ipynb) | `SCEDC/reproduced/` |
| SanJac and SaltonSea | [QTM_catalog.ipynb](QTM/QTM_catalog.ipynb) | `QTM/reproduced/` |
| WHITE | [WHITE_catalog.ipynb](WHITE/WHITE_catalog.ipynb) | `WHITE/reproduced/` |
| Both synthetic catalogs | [ETAS_Simulated_catalog.ipynb](ETAS_simulated/ETAS_Simulated_catalog.ipynb) | `ETAS_simulated/reproduced/` |

## References

1. Stockman, S., Lawson, D. J., & Werner, M. J. (2026). [EarthquakeNPP: A Benchmark for Earthquake Forecasting with Neural Point Processes](https://openreview.net/forum?id=dIcNAg6ZuZ). *Transactions on Machine Learning Research*.
2. Zhan, C., Wu, S., Zhuang, J., & Gao, S. (2026). [A Spatio-Temporal Neural Kernel Function Model for Earthquake Clustering: Bridging ETAS and Neural Point Processes](https://doi.org/10.1029/2025JH001110). *Journal of Geophysical Research: Machine Learning and Computation*, 3, e2025JH001110.
3. Mizrahi, L., Nandan, S., & Wiemer, S. (2021). [Embracing Data Incompleteness for Better Earthquake Forecasting](https://doi.org/10.1029/2021JB022379). *Journal of Geophysical Research: Solid Earth*, 126, e2021JB022379.
4. Helmstetter, A., Kagan, Y. Y., & Jackson, D. D. (2006). [Comparison of Short-Term and Time-Independent Earthquake Forecast Models for Southern California](https://doi.org/10.1785/0120050067). *Bulletin of the Seismological Society of America*, 96, 90-106.
5. U.S. Geological Survey. [ANSS Comprehensive Earthquake Catalog (ComCat)](https://earthquake.usgs.gov/data/comcat/).
6. SCEDC (2013). [Southern California Earthquake Center](https://doi.org/10.7909/C3WD3xH1). Caltech. Dataset. [SCSN earthquake catalog downloads](https://scedc.caltech.edu/data/downloads.html).
7. Ross, Z. E., Trugman, D. T., Hauksson, E., & Shearer, P. M. (2019). [Searching for hidden earthquakes in Southern California](https://doi.org/10.1126/science.aaw6888). *Science*, 364, 767-771. [QTM catalog download](https://scedc.caltech.edu/eq-catalogs/qtm.html).
8. White, M. C. A., Ben-Zion, Y., & Vernon, F. L. (2021). [Detailed earthquake catalog for the San Jacinto Fault Zone in southern California (2008-2020)](https://data.mendeley.com/datasets/7ywkdx7c62/1). Mendeley Data, Version 1.
