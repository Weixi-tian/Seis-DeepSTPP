"""Reproduce Supplementary Figure S16: cumulative next-day earthquake counts.

Read the archived smoothed Seis-DeepSTPP forecast and the CSEP California
benchmark catalogs, regions, dates, and daily counts. Preserve the published
offsets and model-specific evaluation periods; plot the cumulative Poisson
and negative-binomial number tests, returning the summary for display.
"""

import datetime
import pickle
from copy import copy
from pathlib import Path

import csep
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from csep.models import EvaluationResult
from csep.utils import time_utils
from matplotlib.lines import Line2D
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPRODUCTION_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_day/results_for_reproduction"
BENCHMARK_DIR = REPRODUCTION_DIR / "CSEP_California_Experiments"
SEIS_NPZ = (
    REPRODUCTION_DIR / "forecast"
    / "ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_benchmark_simu10000_step10000_smooth_powerlaw2.75km.npz"
)
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
OUTPUT_STEM = "Fig_S16_cumulative_counts"


STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Helvetica', 'Arial', 'DejaVu Sans'],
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

MODEL_NAMES = [
    "ETAS",
    "SeisDeepSTPP",
    "STEP",
    "STEPJAVA",
    "ETAS_HW_K3_AVERAGE_Md3",
    "ETAS_HWMd3",
    "ETAS_HW_K3_AVERAGE_Md2",
    "ETAS_HWMd2",
]

HISTORICAL_WINDOWS = {
    "ETAS": 6,
    "SeisDeepSTPP": 6,
    "STEP": 13,
    "STEPJAVA": 10,
    "ETAS_HW_K3_AVERAGE_Md3": 14,
    "ETAS_HWMd3": 14,
    "ETAS_HW_K3_AVERAGE_Md2": 20,
    "ETAS_HWMd2": 20,
}


# Published names are used only for labels, not file paths or calculation keys.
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
MODEL_COLORS = {
    "ETAS": "#6086A5",
    "SeisDeepSTPP": "#B66A63",
    "STEP": "#77736E",
    "STEPJAVA": "#A783A5",
    "ETAS_HWMd2": "#3F7F5F",
    "ETAS_HWMd3": "#AE8C43",
    "ETAS_HW_K3_AVERAGE_Md2": "#527B78",
    "ETAS_HW_K3_AVERAGE_Md3": "#6B5F73",
}
# Pair related models by line style as well as color for grayscale readability.
MODEL_LINESTYLES = {
    model: "--" if model.startswith("ETAS_HW_K3") else "-"
    for model in MODEL_NAMES
}
# Delta = 100 * |observed - forecast| / max(observed, forecast).
# This is a count discrepancy, not an N-test p-value. Larger means worse agreement.
DELTA_BOUNDS = [20, 40, 60, 80, 100]
DELTA_COLORS = ["#6086A5", "#3F7F5F", "#AE8C43", "#A783A5", "#B66A63", "#6B5F73"]
DELTA_LABELS = [
    r"$\Delta < 20\%$",
    r"$20\% \leq \Delta < 40\%$",
    r"$40\% \leq \Delta < 60\%$",
    r"$60\% \leq \Delta < 80\%$",
    r"$80\% \leq \Delta < 100\%$",
    r"$\Delta = 100\%$",
]


def delta_color(delta):
    return DELTA_COLORS[np.searchsorted(DELTA_BOUNDS, delta, side="right")]


def _read_catalogue(filename):
    with (BENCHMARK_DIR / "data/catalogues" / filename).open("rb") as stream:
        return pickle.load(stream)


def _filter_observations(catalogue, dates, spatial_region=None):
    start_epoch = time_utils.strptime_to_utc_epoch(str(min(dates)))
    end_epoch = time_utils.strptime_to_utc_epoch(str(max(dates)))
    filters = [f"origin_time >= {start_epoch}", f"origin_time < {end_epoch}"]
    subset = copy(catalogue).filter(filters)
    if spatial_region is not None:
        subset = subset.filter_spatial(region=spatial_region, update_stats=False, in_place=True)
    return subset


def load_forecast_dates(model):
    path = BENCHMARK_DIR / "preprocessed_inputs" / model / f"{model}_dates.csv"
    dates = pd.read_csv(path)["date"]
    return [datetime.datetime.strptime(day, "%Y-%m-%d") for day in dates]


def load_forecast_counts(model):
    path = BENCHMARK_DIR / "preprocessed_inputs" / model / f"{model}_ncounts.dat"
    return np.genfromtxt(path, delimiter="\t")


def _load_inputs():
    """Keep each benchmark model's original date and regional coverage."""
    forecast_dates = {
        model: load_forecast_dates(model)
        for model in MODEL_NAMES if model != "SeisDeepSTPP"
    }
    late_period_dates = load_forecast_dates("KJSSFiveYearCalifornia")

    forecast_counts = {
        model: load_forecast_counts(model)
        for model in MODEL_NAMES if model != "SeisDeepSTPP"
    }

    with np.load(SEIS_NPZ) as forecast:
        forecast_counts["SeisDeepSTPP"] = forecast["rates"].sum(axis=1).astype(float)
        forecast_dates["SeisDeepSTPP"] = [
            pd.Timestamp(str(day)).to_pydatetime().replace(tzinfo=None)
            for day in forecast["dates"]
        ]

    catalogue = _read_catalogue("catalogue_2007_2018.obj")
    stepjava_region = csep.load_gridded_forecast(
        str(BENCHMARK_DIR / "data/forecasts/STEPJAVA_8_24_2014-fromXML.dat"), name="STEPJAVA",
    ).region
    late_period_catalogue = _filter_observations(catalogue, late_period_dates)
    md2_period_catalogue = _filter_observations(catalogue, forecast_dates["ETAS_HWMd2"])
    observed_catalogues = {
        "ETAS": catalogue,
        "SeisDeepSTPP": catalogue,
        "STEP": _filter_observations(catalogue, forecast_dates["STEP"]),
        "STEPJAVA": _filter_observations(
            catalogue, forecast_dates["STEPJAVA"], spatial_region=stepjava_region
        ),
        "ETAS_HW_K3_AVERAGE_Md3": late_period_catalogue,
        "ETAS_HWMd3": late_period_catalogue,
        "ETAS_HW_K3_AVERAGE_Md2": md2_period_catalogue,
        "ETAS_HWMd2": md2_period_catalogue,
    }

    print("Seis-DeepSTPP forecast:", SEIS_NPZ)
    print("CSEP benchmark:", BENCHMARK_DIR)
    for model in MODEL_NAMES:
        start, end = forecast_dates[model][0], forecast_dates[model][-1]
        print(f"{model}: {start:%Y-%m-%d} to {end:%Y-%m-%d}; "
              f"{observed_catalogues[model].event_count} observed events")
    return {
        "catalogue": catalogue, "late_period_catalogue": late_period_catalogue,
        "stepjava_region": stepjava_region, "observed_catalogues": observed_catalogues,
        "forecast_dates": forecast_dates, "forecast_counts": forecast_counts,
    }


def _number_test_ndarray(fore_cnt, obs_cnt, epsilon=1e-6):
    delta1 = 1.0 - stats.poisson.cdf(obs_cnt - epsilon, fore_cnt)
    delta2 = stats.poisson.cdf(obs_cnt + epsilon, fore_cnt)
    return delta1, delta2


def number_test(forecast, observed_catalog):
    result = EvaluationResult()
    obs_cnt = observed_catalog.event_count
    fore_cnt = np.float64(sum(forecast))
    epsilon = 1e-6
    delta1, delta2 = _number_test_ndarray(fore_cnt, obs_cnt, epsilon=epsilon)
    result.test_distribution = ("poisson", fore_cnt)
    result.name = "Poisson N-Test"
    result.observed_statistic = obs_cnt
    result.quantile = (delta1, delta2)
    result.status = "normal"
    result.min_mw = 3.95
    return result


def _nbd_number_test_ndarray(fore_cnt, obs_cnt, variance, epsilon=1e-6):
    var = variance
    mean = fore_cnt
    upsilon = 1.0 - ((var - mean) / var)
    tau = mean**2 /(var - mean)
    delta1 = 1.0 - stats.nbinom.cdf(obs_cnt - epsilon, tau, upsilon, loc=0)
    delta2 = stats.nbinom.cdf(obs_cnt + epsilon, tau, upsilon, loc=0)
    return delta1, delta2


def number_test_nbd(forecast, observed_catalog, variance):
    result = EvaluationResult()
    obs_cnt = observed_catalog.event_count
    fore_cnt = np.float64(sum(forecast))
    epsilon = 1e-6
    delta1, delta2 = _nbd_number_test_ndarray(fore_cnt, obs_cnt, variance, epsilon=epsilon)
    result.test_distribution = ("negative_binomial", fore_cnt)
    result.name = "NBD N-Test"
    result.observed_statistic = obs_cnt
    result.quantile = (delta1, delta2)
    result.status = "normal"
    result.min_mw = 3.95
    return result


def historical_window_count(historical_catalogue, dates, window_index, stepjava_region):
    cat4_1932 = copy(historical_catalogue)

    duration = datetime.timedelta(milliseconds=(time_utils.strptime_to_utc_epoch(str(max(dates))) -
                                  time_utils.strptime_to_utc_epoch(str(min(dates))))).days
    start_date = min(dates) - datetime.timedelta(days=(duration * (window_index + 1)))
    end_date = min(dates) - datetime.timedelta(days=(duration * window_index))

    start_timex = time_utils.strptime_to_utc_epoch(str(start_date))
    end_timex = time_utils.strptime_to_utc_epoch(str(end_date))
    filters = ([f"origin_time >= {start_timex}", f"origin_time < {end_timex}"])

    cat4_1932 = cat4_1932.filter(filters)

    # Preserve the historical STEPJAVA-region convention used by this figure.
    cat4_1932 = cat4_1932.filter_spatial(
        region=stepjava_region, update_stats=False, in_place=True
    )
    return cat4_1932.event_count


def _evaluate_counts(inputs):
    """Use the original historical STEPJAVA region and model-specific window lengths."""
    forecast_dates = inputs["forecast_dates"]
    forecast_counts = inputs["forecast_counts"]
    observed_catalogues = inputs["observed_catalogues"]
    historical_catalogue = _read_catalogue("anss_catalog1932.obj")
    nbd_variances = {}
    poisson_results = {}
    nbd_results = {}
    summary_rows = []

    for model in MODEL_NAMES:
        window_counts = [
            historical_window_count(historical_catalogue, forecast_dates[model], i, inputs["stepjava_region"])
            for i in range(HISTORICAL_WINDOWS[model])
        ]
        variance = np.var(window_counts)
        counts = forecast_counts[model]
        observed = observed_catalogues[model]
        label = f"{model}_1day"

        nbd_variances[model] = variance
        poisson_results[model] = number_test(counts, observed)
        nbd_results[model] = number_test_nbd(counts, observed, variance)
        poisson_results[model].sim_name = label

        summary_rows.append({
            "model": label,
            "forecast_total": sum(counts),
            "observed_count": observed.event_count,
            "nbd_variance": variance,
        })
    return poisson_results, nbd_results, nbd_variances, pd.DataFrame(summary_rows)


def poisson_interval(mean, percentile=95.0):
    lo = stats.poisson.ppf((1 - percentile/100.)/2., mean)
    hi = stats.poisson.ppf(1 - (1 - percentile/100.)/2., mean)
    return float(lo), float(hi)


def nbd_interval(mean, variance, percentile=95.0):
    upsilon = 1.0 - ((variance - mean) / variance)
    tau = mean**2 / (variance - mean)
    q1 = stats.nbinom.ppf((1 - percentile/100.)/2., tau, upsilon)
    q2 = stats.nbinom.ppf(1 - (1 - percentile/100.)/2., tau, upsilon)
    return float(min(q1, q2)), float(max(q1, q2))


def _draw_panels(inputs, poisson_results, nbd_results, nbd_variances, summary):
    catalogue, late_period_catalogue = inputs["catalogue"], inputs["late_period_catalogue"]
    forecast_dates, forecast_counts = inputs["forecast_dates"], inputs["forecast_counts"]
    fig = plt.figure(figsize=(9.5, 6.3), facecolor="white",dpi=300)
    # Leave space between the left panels and c for non-overlapping direct labels.
    ax_a = fig.add_axes([0.075, 0.72, 0.44, 0.24])
    ax_b = fig.add_axes([0.075, 0.13, 0.44, 0.49], sharex=ax_a)
    ax_c = fig.add_axes([0.67, 0.22, 0.185, 0.74])

    for ax in (ax_a, ax_b, ax_c):
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=0.5, pad=3)
        ax.grid(axis="y", color="#D8D4CF", linestyle="--", linewidth=0.45, alpha=0.75)
    for ax in (ax_a, ax_b):
        for spine in ax.spines.values():
            spine.set_visible(False)
    for spine in ax_c.spines.values():
        spine.set_color("#ABA8A4")
        spine.set_linewidth(0.55)

    # a) Magnitudes: muted plum points and orthogonal annotation leaders.
    ax_a.set_ylim(3.8, 8.15)
    ax_a.set_yticks(np.arange(4, 7.6, 0.5))
    ax_a.vlines(catalogue.get_datetimes(), 3.8, catalogue.get_magnitudes(),
                color="#B5AFAB", alpha=0.7, linewidth=0.35)
    ax_a.scatter(catalogue.get_datetimes(), catalogue.get_magnitudes(),
                 color="#A783A5", edgecolor="none", s=3.6, zorder=2)
    ax_a.set_ylabel("Magnitude")
    ax_a.tick_params(axis="x", bottom=False, labelbottom=False)

    event_labels = [
        ("2010 $M_w$ 6.5\nFerndale earthquake",
         datetime.datetime(2010, 1, 10), 6.5, datetime.datetime(2008, 8, 1), 6.95),
        ("2010 $M_w$ 7.2 El Mayor-\nCucapah earthquake",
         datetime.datetime(2010, 4, 4), 7.2, datetime.datetime(2010, 12, 1), 7.9),
        ("2012 $M_w$ $\\geq$ 3.95 Brawley\nseismic swarm",
         datetime.datetime(2012, 8, 26), 5.6, datetime.datetime(2012, 5, 1), 6.6),
        ("2014 $M_w$ 6.8 Mendocino\narea earthquake",
         datetime.datetime(2014, 3, 10), 6.8, datetime.datetime(2015, 7, 1), 7.5),
        ("2014 $M_w$ 6.0 South\nNapa earthquake",
         datetime.datetime(2014, 8, 24), 6.0, datetime.datetime(2017, 1, 1), 6.6),
    ]
    for text, date, mag, label_date, label_mag in event_labels:
        ax_a.annotate(
            text, xy=(date, mag), xytext=(label_date, label_mag),
            ha="center", va="center", fontsize=5.7, linespacing=1.12,
            bbox=dict(boxstyle="round,pad=0.23,rounding_size=0.12",
                      facecolor="white", edgecolor="#ABA8A4", linewidth=0.45),
            arrowprops=dict(arrowstyle="-", color="#96908B", lw=0.45,
                            connectionstyle="angle,angleA=0,angleB=90,rad=0",
                            shrinkA=2, shrinkB=1),
            zorder=4,
        )

    # b) Preserve all cumulative values and the original late-entry offsets.
    ax_b.set_xlim(datetime.datetime(2007, 8, 1), datetime.datetime(2018, 8, 1))
    ax_b.set_ylim(0, 780)
    ax_b.set_yticks(np.arange(0, 701, 100))
    ax_b.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_b.set_ylabel(r"Cumulative number of $M_w\geq 3.95$ earthquakes")
    ax_b.set_xlabel("Year")

    cum_series = {
        "ETAS": (forecast_dates["ETAS"], forecast_counts["ETAS"].cumsum()),
        "SeisDeepSTPP": (forecast_dates["SeisDeepSTPP"], forecast_counts["SeisDeepSTPP"].cumsum()),
        "STEP": (forecast_dates["STEP"], forecast_counts["STEP"].cumsum()),
        "STEPJAVA": (forecast_dates["STEPJAVA"], forecast_counts["STEPJAVA"].cumsum() + 248.0),
        "ETAS_HW_K3_AVERAGE_Md3": (forecast_dates["ETAS_HW_K3_AVERAGE_Md3"], forecast_counts["ETAS_HW_K3_AVERAGE_Md3"].cumsum() + (catalogue.event_count - late_period_catalogue.event_count)),
        "ETAS_HWMd3": (forecast_dates["ETAS_HWMd3"], forecast_counts["ETAS_HWMd3"].cumsum() + (catalogue.event_count - late_period_catalogue.event_count)),
        "ETAS_HW_K3_AVERAGE_Md2": (forecast_dates["ETAS_HW_K3_AVERAGE_Md2"], forecast_counts["ETAS_HW_K3_AVERAGE_Md2"].cumsum() + (catalogue.event_count - late_period_catalogue.event_count)),
        "ETAS_HWMd2": (forecast_dates["ETAS_HWMd2"], forecast_counts["ETAS_HWMd2"].cumsum() + (catalogue.event_count - late_period_catalogue.event_count)),
    }
    for model, (dates, values) in cum_series.items():
        is_seis = model == "SeisDeepSTPP"
        ax_b.step(
            dates, values, where="mid", color=MODEL_COLORS[model],
            linestyle=MODEL_LINESTYLES[model],
            linewidth=1.25 if is_seis else 0.85,
            alpha=1.0 if is_seis else 0.9, zorder=4 if is_seis else 2,
        )

    obs_dates = list(catalogue.get_datetimes())
    obs_counts = list(catalogue.get_cumulative_number_of_events())
    obs_end = max(dates[-1] for dates, _ in cum_series.values())
    if obs_dates[-1].tzinfo is not None and obs_end.tzinfo is None:
        obs_end = obs_end.replace(tzinfo=obs_dates[-1].tzinfo)
    elif obs_dates[-1].tzinfo is None and obs_end.tzinfo is not None:
        obs_end = obs_end.replace(tzinfo=None)
    if obs_dates[-1] < obs_end:
        obs_dates.append(obs_end)
        obs_counts.append(obs_counts[-1])
    ax_b.step(obs_dates, obs_counts, color="#302E2C", zorder=5,
              linewidth=1.2, where="mid")

    # Data start dates, not inferred publication dates. Seis is a retrospective forecast.
    introduction_groups = [
        (forecast_dates["ETAS"][0], "ETAS / STEP\nSeis-DeepSTPP", "left"),
        (forecast_dates["STEPJAVA"][0], "STEPJAVA", "center"),
        (forecast_dates["ETAS_HWMd2"][0], "Adaptive / ensemble", "center"),
    ]
    for date, label, align in introduction_groups:
        ax_b.axvline(date, color="#B89BAA", linestyle=(0, (1.5, 2.0)),
                     linewidth=0.55, alpha=0.85, zorder=0)
        ax_b.annotate(f"{date:%Y-%m}\n{label}", xy=(date, 777),
                       xytext=(3 if align == "left" else 0, 0),
                       textcoords="offset points", ha=align, va="top",
                       fontsize=5.6, color="#6B5F73", linespacing=1.2)

    # Spread endpoint labels vertically without changing the curves themselves.
    endpoints = [
        (model, dates[-1], float(values[-1]), DISPLAY_NAMES[model], MODEL_COLORS[model])
        for model, (dates, values) in cum_series.items() if model != "STEP"
    ]
    endpoints.append(("observed", obs_dates[-1], float(obs_counts[-1]),
                      "Observations", "#302E2C"))
    endpoints.sort(key=lambda item: item[2])
    label_levels = []
    for _, _, value, _, _ in endpoints:
        label_levels.append(max(value, label_levels[-1] + 23) if label_levels else value)
    for (_, date, value, label, color), level in zip(endpoints, label_levels):
        ax_b.annotate(
            label, xy=(date, value), xycoords="data",
            xytext=(1.025, level), textcoords=ax_b.get_yaxis_transform(),
            ha="left", va="center", fontsize=5.8, color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.4, linestyle=":",
                            connectionstyle="angle3,angleA=0,angleB=90"),
            annotation_clip=False,
        )

    # STEP stops in 2013: label its endpoint locally, without a line to 2018.
    step_dates, step_values = cum_series["STEP"]
    ax_b.annotate("STEP", xy=(step_dates[-1], step_values[-1]),
                  xytext=(8, -9), textcoords="offset points",
                  ha="left", va="top", color=MODEL_COLORS["STEP"], fontsize=5.8)

    # c) Same number tests and variances; only the display names and styling change.
    # Display order only; the statistical calculations stay unchanged.
    PANEL_C_MODELS = ["SeisDeepSTPP", "ETAS", "STEP"] + [
        model for model in MODEL_NAMES if model not in {"SeisDeepSTPP", "ETAS", "STEP"}
    ]
    y_positions = np.arange(len(PANEL_C_MODELS))[::-1]
    interval_rows = []
    for row, (model, y) in enumerate(zip(PANEL_C_MODELS, y_positions)):
        if row % 2 == 0:
            ax_c.axhspan(y - 0.5, y + 0.5, color="#F0EFED", zorder=0)
        ntest = poisson_results[model]
        mean = float(ntest.test_distribution[1])
        obs = float(ntest.observed_statistic)
        p_lo, p_hi = poisson_interval(mean)
        nbd_lo, nbd_hi = nbd_interval(
            float(nbd_results[model].test_distribution[1]), nbd_variances[model]
        )
        delta = abs(obs - mean) / max(mean, obs) * 100.0
        interval_rows.append({
            "model": f"{model}_1day",
            "poisson_lower": p_lo, "poisson_upper": p_hi,
            "nbd_lower": nbd_lo, "nbd_upper": nbd_hi,
            "count_discrepancy_percent": delta,
        })
        ax_c.hlines(y, nbd_lo, nbd_hi, linestyle="--", color="#AAA6A2",
                    linewidth=0.85, zorder=1)
        ax_c.errorbar(mean, y, xerr=np.array([[mean - p_lo], [p_hi - mean]]),
                      color="#4B4947", linewidth=0.8, capsize=1.5,
                      capthick=0.7, zorder=3)
        ax_c.scatter(mean, y, color="#302E2C", s=8, zorder=4)
        ax_c.scatter(obs, y, color=delta_color(delta),
                     edgecolor="#615D59", s=22, linewidth=0.5, zorder=5)
        # Keep omega inside the left edge; offset vertically to avoid the intervals.
        ax_c.text(0.035, y + 0.28, rf"$\omega = {int(obs)}$",
                   transform=ax_c.get_yaxis_transform(), ha="left", va="center",
                   fontsize=6.1, color="#4B4947")

    ax_c.set_yticks(y_positions)
    ax_c.set_yticklabels([DISPLAY_NAMES[model] for model in PANEL_C_MODELS], fontsize=6.1)
    ax_c.yaxis.tick_right()
    ax_c.tick_params(axis="y", length=0, pad=5)
    ax_c.set_xlabel("Number of earthquakes")
    ax_c.set_xlim(-40, 1120)
    ax_c.set_xticks(np.arange(0, 1001, 200))
    ax_c.set_ylim(-0.5, len(PANEL_C_MODELS) - 0.5)
    ax_c.grid(False)

    legend_handles = [
        Line2D([0], [0], color="#4B4947", lw=0.8, label="Poisson 95% interval"),
        Line2D([0], [0], color="#AAA6A2", lw=0.85, ls="--", label="NBD 95% interval"),
        Line2D([0], [0], marker="o", color="#302E2C", lw=0,
               markersize=2.5, label="Forecast mean"),
    ]
    # Center this legend on the c axes itself, excluding the right-hand model labels.
    INTERVAL_LEGEND_ANCHOR = (0.5, -0.075)
    interval_legend = ax_c.legend(
        handles=legend_handles, loc="upper center",
        bbox_to_anchor=INTERVAL_LEGEND_ANCHOR, bbox_transform=ax_c.transAxes,
        frameon=False, fontsize=6.2, handlelength=2.4,
        labelspacing=0.5, borderaxespad=0,
    )
    ax_c.add_artist(interval_legend)

    # Separate colored markers replace the continuous colorbar, inside c's lower right.
    DELTA_LEGEND_ANCHOR = (0.98, 0.015)
    delta_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=3.4,
               markerfacecolor=color, markeredgecolor="#615D59", markeredgewidth=0.4,
               label=label)
        for color, label in zip(DELTA_COLORS, DELTA_LABELS)
    ]
    ax_c.legend(
        handles=delta_handles, loc="lower right",
        bbox_to_anchor=DELTA_LEGEND_ANCHOR, bbox_transform=ax_c.transAxes,
        fontsize=5.2,
        frameon=True, facecolor="white", edgecolor="#D8D4CF", framealpha=0.95,
        borderpad=0.45, handlelength=0.9, handletextpad=0.45,
        labelspacing=0.35, borderaxespad=0,
    )

    for ax, label in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.text(0, 1.025, label, transform=ax.transAxes,
                 fontsize=10, fontweight="bold", va="bottom")

    number_test_summary = summary.merge(pd.DataFrame(interval_rows), on="model", validate="one_to_one")
    return fig, number_test_summary


def plot_cumulative_counts():
    """Save the paper figure as PDF and PNG and return the number-test summary."""
    inputs = _load_inputs()
    tests = _evaluate_counts(inputs)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{OUTPUT_STEM}.png"
    pdf_path = png_path.with_suffix(".pdf")
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        fig, summary = _draw_panels(inputs, *tests)
        try:
            fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06)
            fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
        finally:
            plt.close(fig)
    for path in (png_path, pdf_path):
        print("Saved:", path)
    return png_path, summary
