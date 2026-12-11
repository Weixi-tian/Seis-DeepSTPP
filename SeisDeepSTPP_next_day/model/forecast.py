"""
Build daily CSEP-style forecasts from a trained SeisDeepSTPP model using
time-discretised Monte Carlo simulation.

For each one-day forecast window [t, t + 1):
  1. Select observed catalog events strictly before t, then encode the latest
     seq_len events to obtain triggering parameters, representative-point
     source attributes, and the integrated background rate mu_area.
  2. Divide the day into n_steps intervals and evaluate the temporal intensity
     at each midpoint. Convert the interval duration to model time using
     dt_norm = (1 / n_steps) / loader.scale[-1], then sample the event count
     from Poisson(lambda_t * dt_norm).
  3. Compute lambda_t = mu_area + sum_i[k_i * exp(alpha_i * m_i) * kernel_t_i].
     Supported temporal kernels are:
       exp:       b_i * exp(-b_i * age_i)
       power_law: omega_i * c_i**omega_i / (age_i + c_i)**(1 + omega_i)
     Historical earthquakes and learned representative points both contribute
     as triggering sources; parameters and ages use the model's training scale.
  4. For each event, choose background versus triggered seismicity with
     background probability mu_area / lambda_t. Background locations are
     uniform on the normalized coordinate rectangle for mu_constant, or drawn
     from the learned Gaussian KDE mixture for mu_kde_deep. For triggered
     events, choose a source in proportion to its temporal contribution, then
     sample from its Gaussian or power-law spatial kernel. The power-law case
     uses radial inverse-CDF sampling with a uniform azimuth.
  5. Transform sampled locations back to kilometers. Assign each event to its
     nearest grid-cell center and count it only when the distance is at most
     cell_half_diag. This is an approximate grid-assignment rule.
  6. Sample a physical magnitude from a truncated Gutenberg-Richter law with
     b = 1, M_min = 2.5, and M_max = 8.5. Append the event at the interval
     midpoint and re-encode the latest seq_len events, allowing simulated
     events to influence subsequent seismicity. Events outside the counting
     region also remain in this simulated history. Within an interval, the
     sampled event count and background probability stay fixed; triggering
     weights are refreshed after each event.
  7. Repeat from the same observed history for n_simulations realizations and
     average grid-cell counts. Convert expected M >= 2.5 counts to M >= 3.95
     using the untruncated GR factor 10**(-b * (3.95 - 2.5)). Sampled magnitudes
     affect history updates, but the output threshold uses this analytic factor
     rather than selecting simulated events by magnitude.
  8. Return daily spatial expected-count arrays, or distribute them over
     magnitude bins using GR fractions to construct pyCSEP GriddedForecasts.

Each new forecast day starts from the observed catalog, not the previous day's
simulations. Date-based random seeds make daily draws reproducible when the
forecast period is split into chunks. Model weights stay fixed throughout.
The output retains Monte Carlo mean rates, not per-realization count
distributions. Spatial smoothing and evaluation-time rate floors are applied
separately; neither is added here. Simulation currently requires magnitudes.
"""


import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed, parallel_config

import csep
from csep.core.forecasts import GriddedForecast

from model.model_loader import SeisDeepSTPPLoader
from model.catalog import history_window

logger = logging.getLogger(__name__)

def _worker_init():
    """Reset CPU affinity so loky workers can use any core."""
    import os
    try:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
    except (AttributeError, OSError):
        pass


_GR_B = 1.0
_MC_TRAIN = 2.5
_MC_CSEP       = 3.95
# Fraction of M≥2.5 events that are M≥3.95 under GR(b=1)
_GR_CORRECTION = 10.0 ** (-_GR_B * (_MC_CSEP - _MC_TRAIN))   # ≈ 0.0355


# ---------------------------------------------------------------------------
# GR helpers
# ---------------------------------------------------------------------------
def _gr_bin_fractions(magnitudes: np.ndarray) -> np.ndarray:  
    """
    Fraction of M≥Mc_csep events falling in each magnitude bin.
    """
    beta = _GR_B * np.log(10)
    p_lower = np.exp(-beta * (magnitudes - _MC_CSEP))
    p_upper = np.concatenate([np.exp(-beta * (magnitudes[1:] - _MC_CSEP)), [0.0]])
    fracs = np.clip(p_lower - p_upper, 0.0, None)
    total = fracs.sum()
    return fracs / total if total > 0 else np.ones(len(magnitudes)) / len(magnitudes)


def _build_gridded_forecast(
        spatial_rates: np.ndarray, #shape (n_cells,)
        region,
        magnitudes: np.ndarray,
        start_time: datetime, 
        name: str,
) -> GriddedForecast:

     fracs = _gr_bin_fractions(magnitudes) #shape (n_magnitude_bins,)
     data = np.maximum(spatial_rates[:, None] * fracs[None, :], 0.0) #shape (n_cells, n_magnitude_bins)
     return GriddedForecast(data = data, region = region, magnitudes = magnitudes, name = name, start_time = start_time, end_time=start_time + timedelta(days=1))

# ---------------------------------------------------------------------------
# Intensity helpers — numpy reimplementation of the model's intensity fns
# ---------------------------------------------------------------------------


def _production(
    k_i: np.ndarray,
    alpha_i: np.ndarray,
    m_i: np.ndarray,
) -> np.ndarray:
    """Production function: k_i * exp(alpha_i * m_i)."""
    return k_i * np.exp(np.clip(alpha_i * m_i, -500.0, 500.0))


def _temporal_kernel(
    b_i: np.ndarray,
    c_i: np.ndarray,
    omega_i: np.ndarray,
    t_ti: np.ndarray,
    temporal_kernel_type: str = "power_law",
) -> np.ndarray:
    """Temporal triggering kernel"""
    t_ti = np.maximum(t_ti, 0.0)
    if temporal_kernel_type == "exp":
        return b_i * np.exp(np.clip(-b_i * t_ti, -500.0, 500.0))
    if temporal_kernel_type == "power_law":
        c_i = np.maximum(c_i, 1e-12)
        return omega_i * np.power(c_i, omega_i) * np.power(t_ti + c_i, -(1.0 + omega_i))
    raise ValueError("Please choose exp or power_law as temporal kernel type")

# calculate the trigger part
def _trigger_weights(
    k_i: np.ndarray,
    alpha_i: np.ndarray,
    m_i: np.ndarray,
    b_i: np.ndarray,
    c_i: np.ndarray,
    omega_i: np.ndarray,
    t_ti: np.ndarray,
    temporal_kernel_type: str,
) -> np.ndarray:
    """Per-source triggering weights: production_i * temporal_kernel_i(t)."""
    prod_i = _production(k_i, alpha_i, m_i)
    k_t = _temporal_kernel(b_i, c_i, omega_i, t_ti, temporal_kernel_type)
    return prod_i * k_t

# calculate the marginal temporal intensity lambda*(t)
def _lambda_t(
    k_i: np.ndarray,
    alpha_i: np.ndarray,
    m_i: np.ndarray,
    b_i: np.ndarray,
    c_i: np.ndarray,
    omega_i: np.ndarray,
    t_ti: np.ndarray,
    temporal_kernel_type: str,
    mu_area: float | np.ndarray = 0.0,
) -> float:
    """Marginal temporal intensity lambda*(t), used to sample event counts."""
    trigger = _trigger_weights(k_i,alpha_i,m_i,b_i,c_i,omega_i,t_ti,temporal_kernel_type)
    return float(mu_area + np.sum(trigger))


def _sample_location(
    k_i: np.ndarray,
    alpha_i: np.ndarray,
    m_i: np.ndarray,
    b_i: np.ndarray,
    c_i: np.ndarray,
    omega_i: np.ndarray,
    d_i: np.ndarray,
    gamma_i: np.ndarray,
    rho_i: np.ndarray,
    inv_var: np.ndarray,
    src_x_norm: np.ndarray,
    src_y_norm: np.ndarray,
    t_ti: np.ndarray,
    temporal_kernel_type: str,
    spatial_kernel_type: str,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Sample a triggered event location from the model spatial kernel mixture."""
    if rng is None:
        rng = np.random.default_rng()

    weights = _trigger_weights(k_i,alpha_i, m_i,b_i,c_i,omega_i,t_ti,temporal_kernel_type)
    total = float(np.sum(weights))
    probs = weights / total if total > 0.0 else np.ones(len(weights)) / len(weights)

    k = rng.choice(len(probs), p=probs)

    src_x = float(src_x_norm[k])
    src_y = float(src_y_norm[k])

    if spatial_kernel_type == "gaussian":
        sx = rng.normal(src_x, 1.0 / np.sqrt(max(float(inv_var[k, 0]), 1e-8)))
        sy = rng.normal(src_y, 1.0 / np.sqrt(max(float(inv_var[k, 1]), 1e-8)))
        return float(sx), float(sy)

    if spatial_kernel_type == "power_law":
        d_m = float(d_i[k]) * np.exp(float(gamma_i[k] * m_i[k]))
        rho = float(rho_i[k])
        u = rng.uniform(0.0, 1.0) # distance
        theta = rng.uniform(0.0, 2.0 * np.pi) 
        r = np.sqrt(d_m * ((1.0 - u) ** (-1.0 / rho) - 1.0))
        return float(src_x + r * np.cos(theta)), float(src_y + r * np.sin(theta))

    raise ValueError("Please choose gaussian or power_law as spatial kernel type")


def _sample_background_location(
    loader: SeisDeepSTPPLoader,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Sample a background event location in normalized coordinates."""
    if rng is None:
        rng = np.random.default_rng()

    if loader.background_type == "mu_constant":
        return float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))

    if loader.background_type == "mu_kde_deep":
        centers = loader.model.mu_kde.centers.detach().cpu().numpy()
        h_centers = loader.model.mu_kde.h_centers.detach().cpu().numpy()
        logits = loader.model.p_bg_logits.detach().cpu().numpy()
        weights = 1.0 / (1.0 + np.exp(-logits)) 
    else:
        raise ValueError(
            "Background sampling currently supports 'mu_constant', "
            f"'mu_kde_deep'; got {loader.background_type!r}."
        )

    total = float(weights.sum())
    probs = weights / total if total > 0.0 else np.ones(len(weights)) / len(weights) #normalize the weights to probabilities
    k = rng.choice(len(probs), p=probs)

    sx = rng.normal(float(centers[k, 0]), max(float(h_centers[k]), 1e-8))
    sy = rng.normal(float(centers[k, 1]), max(float(h_centers[k]), 1e-8))
    return float(sx), float(sy)

def _sample_magnitude(rng, b=1.0, mcut=2.5, max_mag=8.5):
    """
    Sample magnitude from a truncated Gutenberg-Richter distribution:
        P(M >= m | Mc <= M <= Mmax)
    """
    u = rng.uniform(0.0, 1.0)
    z = 1.0 - 10.0 ** (-b * (max_mag - mcut))
    mag = mcut - np.log10(1.0 - u * z) / b
    return float(mag)


# ---------------------------------------------------------------------------
# Single simulation
# ---------------------------------------------------------------------------

def _one_simulation(
        loader: SeisDeepSTPPLoader,
        x_km: np.ndarray,   # [≥seq_len] history x coords
        y_km: np.ndarray,   # [≥seq_len] history y coords
        t_days: np.ndarray, # [≥seq_len] history absolute times (days)
        magnitudes: np.ndarray, # [≥seq_len] history y coords
        t_forecast: float, # forecast day start (days since epoch)
        kdtree,
        n_cells: int,
        cell_half_diag:float,  
        n_steps: int,
        rng: np.random.Generator,
) -> np.ndarray:
    """
    Run one MC simulation and return per-cell event counts (M≥2.5 scale).
    """
    if not loader.magnitude:
        raise ValueError("Current forecast simulation requires loader.magnitude=True.")

    cell_counts = np.zeros(n_cells, dtype=np.float32)
    dt_days = 1.0 / n_steps

    cur_x = x_km.copy()
    cur_y = y_km.copy()
    cur_t = t_days.copy()
    cur_mag = magnitudes.copy()

    (qm,qv,k_i,b_i,inv_var,alpha_i, c_i, omega_i,d_i, gamma_i, rho_i, mu, mu_area, tn_ti, src_x_norm,src_y_norm, m_i) = loader.encode_history(
        cur_x[-loader.seq_len:], 
        cur_y[-loader.seq_len:], 
        cur_t[-loader.seq_len:], 
        cur_mag[-loader.seq_len:]
    )

    t_last = cur_t[-1]
    dt_norm = dt_days / loader.scale[-1]

    for step in range(n_steps):
        t_step = t_forecast + (step + 0.5) * dt_days # midpoint of the step
        elapsed_norm = (t_step - t_last) / loader.scale[-1]
        t_ti = tn_ti + elapsed_norm

        lam = _lambda_t( k_i,  alpha_i, m_i,  b_i,  c_i, omega_i, t_ti, loader.temporal_kernel_type, mu_area=mu_area)
        n_events = rng.poisson(lam * dt_norm)

        p_bg = mu_area / lam if lam > 0.0 else 0.0 # probability of background event

        for _ in range(n_events):
            if rng.uniform(0.0, 1.0) < p_bg:
                # background event
                sx_norm, sy_norm =  _sample_background_location(loader,rng=rng)
            else:
                # triggered event
                sx_norm, sy_norm = _sample_location( k_i, alpha_i, m_i, b_i, c_i, omega_i, d_i, gamma_i, rho_i, inv_var, src_x_norm, src_y_norm, t_ti, loader.temporal_kernel_type, loader.spatial_kernel_type, rng=rng)

            s_x_km = float(sx_norm * loader.scale[0] + loader.bias[0])
            s_y_km = float(sy_norm * loader.scale[1] + loader.bias[1])

            dist, idx = kdtree.query([s_x_km, s_y_km]) # calcultae the distance to the nearest grid cell center, and count
            if dist <= cell_half_diag:
                cell_counts[idx] += 1.0 

            # sample magnitude 
            mag= _sample_magnitude(rng, b=_GR_B, mcut=_MC_TRAIN,max_mag=8.5)
            
            # Slide the window and re-encode so the new event can influence the rest of the day.
            cur_x = np.append(cur_x, s_x_km)
            cur_y = np.append(cur_y, s_y_km)
            cur_t = np.append(cur_t, t_step)
            cur_mag = np.append(cur_mag, mag)
            t_last = t_step
            
            (qm, qv, k_i,b_i,inv_var,alpha_i, c_i, omega_i,d_i, gamma_i, rho_i, mu, mu_area, tn_ti, src_x_norm,src_y_norm, m_i) = loader.encode_history(
                cur_x[-loader.seq_len:], 
                cur_y[-loader.seq_len:], 
                cur_t[-loader.seq_len:], 
                cur_mag[-loader.seq_len:]
            )
            # for many events happening in the same step, we need to update the t_ti 
            elapsed_norm = (t_step - t_last) / loader.scale[-1]
            t_ti = tn_ti + elapsed_norm

    return cell_counts


# ---------------------------------------------------------------------------
# One forecast day
# ---------------------------------------------------------------------------
        

def _forecast_one_day(
        loader: SeisDeepSTPPLoader,
        catalog: pd.DataFrame,
        t_forecast: datetime,
        n_history: int,
        grid: dict,
        n_simulations: int,
        n_steps: int,
        seed: int,
        name: str,
) -> np.ndarray:
    """Return spatial_rates array (n_cells,) — NOT a GriddedForecast.

    Keeping the return value small (60 KB vs ~16 MB) avoids duplicating
    the region object across thousands of joblib worker results, which
    would OOM the main process during result collection.
    """

    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    t_days = (t_forecast - epoch).total_seconds() / 86400.0

    hist = history_window(catalog, t_days, seq_len = n_history) 

    x_km = hist["x"].values.astype(np.float64)
    y_km = hist["y"].values.astype(np.float64)
    t_hist = hist["time_days"].values.astype(np.float64)
    mag_hist = hist["magnitude"].values.astype(np.float64)

    kdtree = grid["kdtree"]
    n_cells = len(grid["x_km"])
    cell_half_diag = grid["cell_half_diag"]

    rng = np.random.default_rng(seed=seed)
    cell_sum = np.zeros(n_cells, dtype=np.float64)

    for _ in range(n_simulations):
        cell_sum += _one_simulation(
            loader, x_km, y_km, t_hist, mag_hist, t_days,
            kdtree, n_cells, cell_half_diag, n_steps, rng
        )
    
    # Average over simulations; apply GR correction M≥2.5 → M≥3.95
    spatial_rates = (cell_sum / n_simulations) * _GR_CORRECTION

    logger.info(
        "%s  total_M25=%.3f  total_M395=%.4f",
        t_forecast.strftime("%Y-%m-%d"),
        cell_sum.sum() / n_simulations,
        spatial_rates.sum(),
    )

    return spatial_rates

# ---------------------------------------------------------------------------
# Full forecast series
# ---------------------------------------------------------------------------

def build_rates_array(
        loader: SeisDeepSTPPLoader,
        catalog: pd.DataFrame,
        start_date: datetime,
        end_date:  datetime,
        n_history: int,
        grid: dict,
        name: str = "SeisDeepSTPP",
        n_simulations: int = 1000,
        n_steps: int = 200,
        verbose: bool = True,
        n_jobs: int = 1,
        seed: int = 42,
) -> tuple[np.ndarray, list[datetime]]:
    """
    Run the MC simulation and return raw spatial rates.

    Returns
    ------
    rates : np.ndarray, shape (N_days, n_cells), float32
        Expected M≥3.95 event rate per cell per day.
    days  : list of datetime
        One entry per row of `rates`.
    """
    days = []
    t = start_date
    while t < end_date:
        days.append(t)
        t += timedelta(days=1)
    logger.info("Generating %d daily forecasts", len(days))
    
    day_seeds = [np.random.SeedSequence([seed, day.toordinal()]).generate_state(1)[0] for day in days]


    def _job(t_forecast, job_seed):
        _worker_init() # reset CPU affinity in each worker
        return _forecast_one_day(
            loader,
            catalog,
            t_forecast,
            n_history,
            grid,
            n_simulations,
            n_steps,
            int(job_seed),
            name,
        )

    if n_jobs == 1:
        rates_list = [
            _job(d,s) for d,s in tqdm(zip(days, day_seeds), total = len(days), disable = not verbose)
        ]
    else:
        rates_list = Parallel(n_jobs=n_jobs)(
            delayed(_job)(d, int(s))
            for d, s in tqdm(zip(days, day_seeds), total=len(days), disable=not verbose)
        )
    
    rates = np.stack(rates_list, axis = 0).astype(np.float32) # [N_days, n_cells]

    return rates, days


def rates_to_forecast_series(
        rates: np.ndarray,
        days:  list[datetime],
        grid:  dict,
        name:  str = "SeisDeepSTPP",
) -> pd.Series:
    """Assemble a pd.Series[DatetimeIndex → GriddedForecast] from raw rates.
    
    All GriddedForecast objects share the SAME region instance so that pickle writes the region only once (back-references for subsequent entries).
    """
    region = grid["region"]
    magnitudes = grid["magnitudes"]
    forecasts = [
         _build_gridded_forecast(rates[i], region, magnitudes, start_time=d, name=name) 
         for i, d in enumerate(days)
    ] # [n_cells, n_magnitude_bins]
    index = pd.DatetimeIndex(
        [d.replace(tzinfo=timezone.utc) for d in days], freq=None
    )
    return pd.Series(forecasts, index = index) # for pyCSEP format

def build_forecast_series(
    loader:        SeisDeepSTPPLoader,
    catalog:       pd.DataFrame,
    start_date:    datetime,
    end_date:      datetime,
    n_history:     int,
    grid:          dict,
    name:          str   = "SeisDeepSTPP",
    n_simulations: int   = 1000,
    n_steps:       int   = 200,
    verbose:       bool  = True,
    n_jobs:        int   = 1,
    seed:          int   = 42,
)-> pd.Series:
    """Convenience wrapper: simulate then assemble GriddedForecast series."""
    rates, days = build_rates_array(
        loader, catalog, start_date, end_date, n_history, grid,
        name, n_simulations, n_steps, verbose, n_jobs, seed,
    )
    return rates_to_forecast_series(rates, days, grid, name)
