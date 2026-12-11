"""Reproduce Supplementary Figure S17: binary spatial tests of next-day forecasts.

Use the archived smoothed Seis-DeepSTPP forecast and the CSEP benchmark's
catalogs, model dates, and precomputed daily spatial quantiles. Recompute
Seis-DeepSTPP's active-day quantiles using the original normalized binary
test with replacement, then weight by observed events rather than unique
days. Preserve the original two-sample KS calculation and export only the
paper figure as PDF and PNG.
"""

import datetime
import pickle
from pathlib import Path

import csep
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from csep.utils import time_utils
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPRODUCTION_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_day/results_for_reproduction"
BENCHMARK_DIR = REPRODUCTION_DIR / "CSEP_California_Experiments"
SEIS_NPZ = (
    REPRODUCTION_DIR / "forecast"
    / "ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_benchmark_simu10000_step10000_smooth_powerlaw2.75km.npz"
)
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
OUTPUT_STEM = "Fig_S17_spatial_quantiles"


STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 7.5,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.linewidth': 0.55,
    'text.color': '#302E2C',
    'axes.labelcolor': '#302E2C',
    'xtick.color': '#565452',
    'ytick.color': '#565452',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
}

RATE_FLOOR = 1e-20
N_SPATIAL_SIMS = 10000
SEED = 42

PLOT_ORDER = [
    "ETAS_HWMd2",
    "ETAS_HWMd3",
    "ETAS_HW_K3_AVERAGE_Md2",
    "ETAS_HW_K3_AVERAGE_Md3",
    "STEPJAVA",
    "STEP",
    "ETAS",
    "SeisDeepSTPP",
]

DISPLAY_NAMES = {
    "ETAS": "ETAS-SMOOTHING-V0",
    "SeisDeepSTPP": "Seis-DeepSTPP",
    "STEP": "STEP",
    "STEPJAVA": "STEPJAVA",
    "ETAS_HWMd2": "ETAS-ADAPTIVE-M2",
    "ETAS_HWMd3": "ETAS-ADAPTIVE-M3",
    "ETAS_HW_K3_AVERAGE_Md2": "ETAS-HW-KERNEL-M2",
    "ETAS_HW_K3_AVERAGE_Md3": "ETAS-HW-KERNEL-M3",
}


def read_dates(model):
    df = pd.read_csv(BENCHMARK_DIR / "preprocessed_inputs" / model / f"{model}_dates.csv")
    return [pd.Timestamp(d).to_pydatetime() for d in df["date"]]


def load_space_quantiles(model, updated=False):
    suffix = "daily_space_quantiles_updated.dat" if updated else "daily_space_quantiles.dat"
    return np.genfromtxt(BENCHMARK_DIR / "preprocessed_inputs" / model / f"{model}_{suffix}", delimiter="\t")


def filter_catalogue_by_dates(date_list, spatial_region=None, source="catalogue_2007_2018.obj"):
    start_epoch = time_utils.strptime_to_utc_epoch(str(min(date_list)))
    end_epoch = time_utils.strptime_to_utc_epoch(str(max(date_list)))
    filters = [f"origin_time >= {start_epoch}", f"origin_time < {end_epoch}"]
    with open(BENCHMARK_DIR / "data/catalogues" / source, "rb") as obj:
        cat = pickle.load(obj)
    cat = cat.filter(filters)
    if spatial_region is not None:
        cat = cat.filter_spatial(region=spatial_region, update_stats=False, in_place=True)
    return cat


def _load_benchmark_inputs():
    """Load the original observations and use each model's evaluation coverage."""
    with (BENCHMARK_DIR / "data/catalogues/catalogue_2007_2018.obj").open("rb") as stream:
        catalogue = pickle.load(stream)
    stepjava_region = csep.load_gridded_forecast(
        str(BENCHMARK_DIR / "data/forecasts/STEPJAVA_8_24_2014-fromXML.dat"),
        name="STEPJAVA",
    ).region

    forecast_dates = {
        "ETAS": read_dates("ETAS"),
        "STEP": read_dates("STEP"),
        "STEPJAVA": read_dates("STEPJAVA"),
        "ETAS_HWMd2": read_dates("ETAS_HWMd2"),
        "ETAS_HWMd3": read_dates("ETAS_HWMd3"),
        "ETAS_HW_K3_AVERAGE_Md2": read_dates("ETAS_HW_K3_AVERAGE_Md2"),
        "ETAS_HW_K3_AVERAGE_Md3": read_dates("ETAS_HW_K3_AVERAGE_Md3"),
        "KJSSFiveYearCalifornia": read_dates("KJSSFiveYearCalifornia"),
    }

    catalogues = {
        "ETAS": catalogue,
        "SeisDeepSTPP": catalogue,
        "STEP": filter_catalogue_by_dates(forecast_dates["STEP"]),
        "STEPJAVA": filter_catalogue_by_dates(forecast_dates["STEPJAVA"], spatial_region=stepjava_region),
        "ETAS_HWMd2": filter_catalogue_by_dates(forecast_dates["ETAS_HWMd2"]),
        "ETAS_HWMd3": filter_catalogue_by_dates(forecast_dates["KJSSFiveYearCalifornia"]),
        "ETAS_HW_K3_AVERAGE_Md2": filter_catalogue_by_dates(forecast_dates["ETAS_HWMd2"]),
        "ETAS_HW_K3_AVERAGE_Md3": filter_catalogue_by_dates(forecast_dates["KJSSFiveYearCalifornia"]),
    }

    benchmark_quantiles = {
        "ETAS": load_space_quantiles("ETAS"),
        "STEP": load_space_quantiles("STEP"),
        "STEPJAVA": load_space_quantiles("STEPJAVA"),
        "ETAS_HWMd2": load_space_quantiles("ETAS_HWMd2"),
        "ETAS_HWMd3": load_space_quantiles("ETAS_HWMd3"),
        "ETAS_HW_K3_AVERAGE_Md2": load_space_quantiles("ETAS_HW_K3_AVERAGE_Md2", updated=True),
        "ETAS_HW_K3_AVERAGE_Md3": load_space_quantiles("ETAS_HW_K3_AVERAGE_Md3"),
    }
    return catalogues, forecast_dates, benchmark_quantiles


def _catalog_event_dates(cat):
    return [datetime.datetime(d.year, d.month, d.day) for d in cat.get_datetimes()]


def _daily_spatial_counts(cat, day, region):
    next_day = day + datetime.timedelta(days=1)
    start_epoch = time_utils.strptime_to_utc_epoch(str(day))
    end_epoch = time_utils.strptime_to_utc_epoch(str(next_day))
    daily = cat.filter(
        [f"origin_time >= {start_epoch}", f"origin_time < {end_epoch}"],
        in_place=False,
    )
    counts = np.zeros(len(region.midpoints()), dtype=float)
    for lon, lat in zip(daily.get_longitudes(), daily.get_latitudes()):
        idx = region.get_index_of(float(lon), float(lat))
        counts[idx] += 1.0
    return counts


def _binary_score_terms(forecast):
    """Precompute the empty-catalog score and one activation contribution."""
    lam = np.asarray(forecast, dtype=float).ravel()
    empty_score = -float(lam.sum())
    # Floor enters only the event log term; leave original rates unchanged.
    event_lam = np.where(lam > 0.0, lam, RATE_FLOOR)
    activation_terms = np.log(-np.expm1(-event_lam)) + lam
    return empty_score, activation_terms


def _binomial_likelihood_test(
    forecast_data, observed_data, num_simulations=10000, seed=None
):
    """Condition on observed active-cell count and compare binary scores.

    K = count(observed_data > 0); normalized rates sum to K, not event count.
    Multiplying all input rates by a common constant leaves this test unchanged.
    Draw K locations with replacement, then score their binary occupancies.
    """
    forecast_data = np.asarray(forecast_data, dtype=float).ravel()
    observed_data = np.asarray(observed_data, dtype=float).ravel()
    n_active = int(np.count_nonzero(observed_data))
    if n_active == 0:
        return 1.0, 0.0, np.empty(0, dtype=float)

    n_fore = float(forecast_data.sum())
    if n_fore <= 0.0:
        raise ValueError("An active day requires a positive total forecast rate.")

    # Form sampling weights before normalization, exactly as in Tono's script.
    sampling_weights = np.cumsum(forecast_data) / n_fore
    sampling_weights[-1] = 1.0  # Avoid a roundoff-only index beyond the last cell.
    # Remove the daily total-rate scale while preserving spatial proportions.
    normalized_forecast = forecast_data * (n_active / n_fore)

    # These terms are identical for every catalog in this day's likelihood test.
    empty_score, activation_terms = _binary_score_terms(normalized_forecast)
    obs_active = np.flatnonzero(observed_data > 0)
    obs_ll = float(empty_score + activation_terms[obs_active].sum())

    # Draw the same RandomState sequence, without clearing a full grid per replicate.
    rng = np.random.RandomState(seed)
    draws = np.searchsorted(sampling_weights, rng.rand(num_simulations, n_active), side="right")
    if n_active == 1:
        simulated_ll = empty_score + activation_terms[draws[:, 0]]
    else:
        draws.sort(axis=1)
        distinct = np.ones(draws.shape, dtype=bool)
        distinct[:, 1:] = draws[:, 1:] != draws[:, :-1]
        # Sum sorted unique cells in the same order as the original flatnonzero.
        simulated_ll = np.fromiter(
            (empty_score + activation_terms[row[mask]].sum() for row, mask in zip(draws, distinct)),
            dtype=float, count=num_simulations,
        )

    quantile = float(np.mean(simulated_ll <= obs_ll))
    return quantile, obs_ll, simulated_ll


def compute_seis_daily_space_quantiles(
    rates, dates, cat, region, num_simulations=N_SPATIAL_SIMS, seed=SEED
):
    quantiles = np.ones(len(dates), dtype=float)
    event_days = set(_catalog_event_dates(cat))
    for i, day in enumerate(dates):
        if day not in event_days:
            # This placeholder is excluded by the active-date merge below.
            continue
        observed_counts = _daily_spatial_counts(cat, day, region)
        quantiles[i], _, _ = _binomial_likelihood_test(
            rates[i], observed_counts,
            num_simulations=num_simulations, seed=seed + i,
        )
    return quantiles


def catalog_dates_frame(cat):
    return pd.DataFrame({"dates": _catalog_event_dates(cat)})

def quantile_dates_frame(dates, quantiles):
    return pd.DataFrame({"dates": dates, "squantiles": quantiles})


def _active_quantiles(catalogue, dates, quantiles):
    # Preserve repeated rows for multiple events or duplicate forecast dates.
    return pd.merge(
        catalog_dates_frame(catalogue),
        quantile_dates_frame(dates, quantiles),
        how="inner",
        on="dates",
    )


def quantile_stats(values):
    values = np.sort(np.asarray(values, dtype=float))
    uniform = np.linspace(0.0, 1.0, len(values))
    diff = np.abs(values - uniform)
    area = float(np.trapezoid(y=diff, x=uniform))
    pvalue = float(stats.ks_2samp(values, uniform).pvalue)
    return area, pvalue, len(values), values, uniform


def _compute_plot_data():
    catalogues, forecast_dates, daily_quantiles = _load_benchmark_inputs()
    with np.load(SEIS_NPZ) as forecast:
        rates = forecast["rates"].astype(float)
        dates = [pd.Timestamp(str(day)).to_pydatetime() for day in forecast["dates"]]
    forecast_dates["SeisDeepSTPP"] = dates
    daily_quantiles["SeisDeepSTPP"] = compute_seis_daily_space_quantiles(
        rates, dates, catalogues["SeisDeepSTPP"], csep.core.regions.california_relm_region(),
    )
    plot_data = {}
    for model in PLOT_ORDER:
        active = _active_quantiles(catalogues[model], forecast_dates[model], daily_quantiles[model])
        area, pvalue, n, values, uniform = quantile_stats(active.squantiles.values)
        plot_data[model] = {
            "area": area, "pvalue": pvalue, "n": n, "values": values, "uniform": uniform,
        }
    return plot_data


def _draw_figure(plot_data):
    fig, axes = plt.subplots(
        2, 4, figsize=(9.5, 5.1), sharex=True, sharey=True, facecolor="white"
    )
    for i, (ax, model) in enumerate(zip(axes.flat, PLOT_ORDER)):
        result = plot_data[model]
        x, y = result["values"], result["uniform"]

        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(linestyle="--", color="#D8D4CF", linewidth=0.45, alpha=0.8)
        ax.plot([0, 1], [0, 1], "--", color="#96908B", linewidth=0.75, zorder=3)
        ax.plot(x, y, color="#615D59", linewidth=0.65, zorder=4)

        # Preserve the original sign convention: above and below the diagonal.
        ax.fill_between(
            x, y, x, where=(y > x), interpolate=True,
            color="#B66A63", alpha=0.40, linewidth=0, zorder=2,
        )
        ax.fill_between(
            x, y, x, where=(y <= x), interpolate=True,
            color="#3F7F5F", alpha=0.30, linewidth=0, zorder=2,
        )

        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks(np.arange(0, 1.001, 0.2))
        ax.set_yticks(np.arange(0, 1.001, 0.2))
        ax.tick_params(length=2.5, width=0.5, pad=3)
        for spine in ax.spines.values():
            spine.set_color("#ABA8A4")
            spine.set_linewidth(0.55)

        ax.text(0, 1.035, chr(ord("a") + i), transform=ax.transAxes,
                fontsize=10, fontweight="bold", ha="left", va="bottom")
        ax.text(0.04, 0.96, DISPLAY_NAMES[model], transform=ax.transAxes,
                fontsize=7.5, ha="left", va="top", zorder=5,
                fontweight="bold" if model == "SeisDeepSTPP" else "normal",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
        ax.text(
            0.96, 0.04,
            f"A = {result['area']:.3f}\n" + rf"$K_s = {result['pvalue']:.3f}$",
            transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
            linespacing=1.3,
            bbox=dict(facecolor="white", edgecolor="#D8D4CF",
                      linewidth=0.45, alpha=0.95, pad=2.5),
        )

    fig.supxlabel("Observed spatial quantiles", fontsize=9, y=0.025)
    fig.supylabel("Uniform spatial quantiles", fontsize=9, x=0.015)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.10, top=0.94,
                        wspace=0.20, hspace=0.27)
    return fig


def plot_spatial_quantiles():
    """Generate only the paper's eight-panel binary spatial test figure."""
    plot_data = _compute_plot_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{OUTPUT_STEM}.png"
    pdf_path = png_path.with_suffix(".pdf")
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        fig = _draw_figure(plot_data)
        try:
            fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06)
            fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
        finally:
            plt.close(fig)
    print("Saved:", png_path)
    print("Vector PDF:", pdf_path)
    return png_path
