"""Estimate magnitude completeness for the bundled SCEDC catalog.

This example uses the processed catalog before the M >= 2.5 benchmark cut.
The input starts at M = 2.0. This script does not change the paper's
magnitude threshold.

Method: Mizrahi et al. (2021), doi:10.1785/0220200231.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from etas.mc_b_est import estimate_mc, round_half_up

if __name__ == '__main__':
    catalog = (
        Path(__file__).resolve().parents[1]
        / "Datasets/SCEDC/data/processed_catalog/SCEDC_catalog.csv"
    )
    magnitude_sample = pd.read_csv(catalog, usecols=["magnitude"])["magnitude"].to_numpy()
    # The estimator assumes observed magnitudes have already been binned.
    magnitude_sample = round_half_up(magnitude_sample[np.isfinite(magnitude_sample)], 1)

    np.random.seed(1554)
    mcs = round_half_up(np.arange(2.0, 5.5, 0.1), 1)
    estimate_mc(
        magnitude_sample,
        mcs,
        delta_m=0.1,
        p_pass=0.05,
        stop_when_passed=True,
        verbose=True,
        n_samples=1000
    )

