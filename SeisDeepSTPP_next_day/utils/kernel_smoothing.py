"""
Self-contained spatial smoothing for gridded daily forecast rates (NumPy only).

Adaptation notes for SeisDeepSTPP
---------------------------------
This file intentionally keeps Sam's smoothing mathematics unchanged:

* ``pairwise_sq_dist`` computes squared distances between grid-cell centres.
* ``build_smoother`` builds the same mass-conserving Gaussian or power-law
  smoothing matrix.
* ``cv_score`` keeps the same leave-one-seed-replicate-out criterion for later
  bandwidth tuning.

Only the repository plumbing is different. Grid construction and NPZ loading
live in ``smooth_seis_forecast.py`` and use this project's ``model.grid`` and
``model.catalog`` modules. No training code or model kernel is used here.

The two functions below are verbatim copies of the ones our production scripts
use (`smooth_rates.py` in this folder); `cv_score` is the verbatim bandwidth
selector from `tune_bandwidth.py`. This module exists so you can smooth your
own forecasts without any of our repo plumbing.

What you need
-------------
- `rates`: (n_days, n_cells) array of per-day expected counts per cell
  (per magnitude bin or summed over magnitude — smoothing is spatial only, so
  if your forecast is (n_days, n_cells, n_mag) apply the same S to each
  magnitude slice, e.g. `smoothed = np.einsum('dcm,ct->dtm', rates, S)`).
- `x_km, y_km`: (n_cells,) planar coordinates of the cell CENTRES in km
  (any equal-area-ish local projection; we use a transverse-Mercator-style
  projection about the catalog centroid, but for 0.1-degree cells any sane
  km projection gives the same answer to well within the bandwidth).

Basic use
---------
    d2 = pairwise_sq_dist(x_km, y_km)
    S  = build_smoother(d2, kernel="powerlaw", bandwidth_km=5.0)
    smoothed = rates @ S          # per-day total rate conserved exactly

Both kernels are normalised PER SOURCE CELL over in-region targets
(column-stochastic), so smoothing redistributes rate; it never adds or
removes any. The power-law kernel w(r) = (r^2 + d^2)^(-3/2) is the
Helmstetter–Werner smoothed-seismicity form; its fat tails keep every cell
strictly positive, which is the point (Gaussian underflows to exact 0 in the
far field, so some zeros survive).

Bandwidth
---------
We chose the bandwidth by leave-one-replicate-out cross-validation on
independent Monte-Carlo seed replicates of the forecast — NO observed
earthquakes are used, so the tuning cannot leak the evaluation data. See
`tune_bandwidth.py`'s docstring for the full argument. Fitted values on the
California RELM grid (0.1-degree cells), 10 replicates x 1000 sims each:

    DeepSTPP      powerlaw  d = 5 km
    SeisDeepSTPP  powerlaw  d = 3 km

If you don't have seed replicates, borrowing a bandwidth of this order is a
reasonable default for a 0.1-degree grid, but note it is a per-model quantity:
it corrects the Monte-Carlo sampling noise of a specific estimator at a
specific simulation count, so if you can produce >=3 independent replicates
of your forecast, `cv_score` below reproduces our selection exactly.
"""
import numpy as np


__all__ = ["pairwise_sq_dist", "build_smoother", "cv_score"]


def pairwise_sq_dist(x_km: np.ndarray, y_km: np.ndarray, block: int = 1024) -> np.ndarray:
    """(n, n) float32 squared distances between cell centres, built in row blocks."""
    n  = len(x_km)
    d2 = np.empty((n, n), dtype=np.float32)
    x  = x_km.astype(np.float64)
    y  = y_km.astype(np.float64)
    for i in range(0, n, block):
        j = min(i + block, n)
        dx = x[i:j, None] - x[None, :]
        dy = y[i:j, None] - y[None, :]
        d2[i:j] = (dx * dx + dy * dy).astype(np.float32)
    return d2


def build_smoother(d2: np.ndarray, kernel: str, bandwidth_km: float) -> np.ndarray:
    """Column-stochastic smoothing matrix S with smoothed = rates @ S.

    The kernel K is symmetric, so normalising its columns to sum to 1 and
    transposing is the same as dividing row i by column-sum i.  Applying it as
    `rates @ S` therefore conserves each day's total rate exactly.
    """
    if kernel == "gaussian":
        K = np.exp(-0.5 * d2 / np.float32(bandwidth_km ** 2))
    elif kernel == "powerlaw":
        K = (d2 + np.float32(bandwidth_km ** 2)) ** np.float32(-1.5)
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    colsum = K.sum(axis=0, dtype=np.float64)          # mass leaving each source cell
    if not np.all(colsum > 0):
        raise RuntimeError("kernel underflowed to all-zero for some source cell — bandwidth too small")
    return (K / colsum[:, None].astype(np.float32))   # == (K / colsum).T for symmetric K


def cv_score(reps: np.ndarray, S: np.ndarray | None) -> float:
    """Leave-one-replicate-out held-out Poisson score, up to a constant factor.

    reps : (R, D, C) per-replicate rate arrays
    S    : (C, C) smoothing matrix, applied as `rates @ S`; None = no smoothing

    Returns sum over folds/days/cells of  rate_heldout * log(smoothed mean of the
    other R-1 replicates).  -inf if any held-out cell with positive rate maps onto
    a zero in the training estimate.

    The Poisson normalising term -sum(mu_hat) is identical for every bandwidth
    because the smoother conserves total rate exactly, so it drops out and only
    this sum ranks the candidates. Pick the bandwidth maximising this over a
    grid (e.g. 1, 1.5, 2, 3, 4, 5, 7, 10 km); the optimum is interior — the
    score is -inf as d -> 0 and falls toward the uniform field as d -> inf.
    """
    R = len(reps)
    # smooth(sum) == sum(smooth), so one matmul covers the pooled term.
    total_sm = reps.sum(axis=0) if S is None else reps.sum(axis=0) @ S
    score = 0.0
    for r in range(R):
        sm_r  = reps[r] if S is None else reps[r] @ S
        train = (total_sm - sm_r) / (R - 1)  # held-out-excluded mean, smoothed
        w     = reps[r]
        m     = w > 0
        if not np.all(train[m] > 0):
            return -np.inf
        score += float(np.sum(w[m].astype(np.float64) * np.log(train[m].astype(np.float64))))
    return score
