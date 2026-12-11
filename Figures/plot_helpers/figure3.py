"""Reproduce Figure 3, Supplementary Figures S2, S6 and S18, and Table S3.

Align archived Seis-DeepSTPP and full-history ETAS test scores with the
earthquake catalogs. Draw event-wise and cumulative information gains,
sequence annotations, and fault maps. Also summarize temporal gains
before and after excluding major aftershock sequences for Table S3.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator, FuncFormatter
import numpy as np
import pandas as pd
from shapely.geometry import box, GeometryCollection, LineString, MultiLineString


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
FAULT_PATH = PROJECT_ROOT / "Datasets/assets/faults/CFM7.0/obj/preferred/traces/shp/CFM7.0_traces.shp"
RESULT_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/loglikelihood/ghost_trigger_time_mag_new_reproduce"

CATALOGS = {

    "Simulated_incomplete": {
        "catalog": PROJECT_ROOT / "Datasets/ETAS_simulated/data/preprocessed_catalog/ETAS_simulated_incompleted.csv", 
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/Synthetic/20_incompleted/augmented_catalog.csv", 
        "seis": RESULT_DIR / "Simulated_incomplete_M20_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2000-01-01", "end": "2020-12-31", "mcut": 2.0, 
    },

    "ComCat": {
        "catalog": PROJECT_ROOT / "Datasets/Comcat/data/Preprocessed_catalog/ComCat_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/ComCat/25_1980/augmented_catalog.csv",
        "seis": RESULT_DIR / "ComCat_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2014-01-01", "end": "2020-01-17", "mcut": 2.5,
    },
    "SCEDC": {
        "catalog": PROJECT_ROOT / "Datasets/SCEDC/data/processed_catalog/SCEDC_catalog_M25.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/SCEDC/25/augmented_catalog.csv",
        "seis": RESULT_DIR / "SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2014-01-01", "end": "2020-01-01", "mcut": 2.5,
    },
    "SanJac": {
        "catalog": PROJECT_ROOT / "Datasets/QTM/SanJac_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/SanJac/10/augmented_catalog.csv",
        "seis": RESULT_DIR / "SanJac_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2016-01-01", "end": "2018-01-01", "mcut": 1.0,
    },
    "SaltonSea": {
        "catalog": PROJECT_ROOT / "Datasets/QTM/SaltonSea_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/SaltonSea/10/augmented_catalog.csv",
        "seis": RESULT_DIR / "SaltonSea_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2016-01-01", "end": "2018-01-01", "mcut": 1.0,
    },
    "WHITE": {
        "catalog": PROJECT_ROOT / "Datasets/WHITE/WHITE_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/WHITE/06/augmented_catalog.csv",
        "seis": RESULT_DIR / "White_M06_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2017-01-01", "end": "2021-01-01", "mcut": 0.6,
    },
}
COLORS = {
    "seis": "#6F4C8B", "etas": "#2F2F2F", "deep": "#C9972B",
    "positive": "#C06A5C", "negative": "#5B87AF", "cumulative": "#76866B",
    "magnitude": "#BEB7AF", "large_magnitude": "#6D6259", "grid": "#D8D2CA",
    "fault": "#B9B4AE", "zero": "#8B8986",
}
BASE_CMAP = LinearSegmentedColormap.from_list(
    "nature_ig_base",
    ["#4E7FA8", "#F5F2ED", "#B85647"],
)

def narrow_center_preserve_tails(
    base_cmap,
    center_width=0.08,
    neutral_span=0.24,
    n=256,
):
    x = np.linspace(0, 1, n)

    x0 = 0.5 - center_width / 2
    x1 = 0.5 + center_width / 2
    y0 = 0.5 - neutral_span / 2
    y1 = 0.5 + neutral_span / 2

    mapped = np.empty_like(x)

    left = x <= x0
    middle = (x > x0) & (x < x1)
    right = x >= x1

    mapped[left] = x[left] / x0 * y0
    mapped[middle] = y0 + (x[middle] - x0) / (x1 - x0) * (y1 - y0)
    mapped[right] = y1 + (x[right] - x1) / (1 - x1) * (1 - y1)

    return LinearSegmentedColormap.from_list(
        "nature_ig_contrast",
        base_cmap(mapped),
        N=n,
    )

CMAP = narrow_center_preserve_tails(
    BASE_CMAP,
    center_width=0.08,
    neutral_span=0.24,
)

# ------------------------------ Figure styles ------------------------------
FIG3_FINAL_DISPLAY_WIDTH_MM = 180.0
FIG3_TEXT_SCALE = 1.0


def set_style(source_width_mm=FIG3_FINAL_DISPLAY_WIDTH_MM, font_factor=1.0):
    global FIG3_TEXT_SCALE
    FIG3_TEXT_SCALE = float(source_width_mm) / FIG3_FINAL_DISPLAY_WIDTH_MM * float(font_factor)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "dejavusans", "font.size": 8.6 * FIG3_TEXT_SCALE,
        "axes.labelsize": 7.6 * FIG3_TEXT_SCALE, "axes.titlesize": 9.2 * FIG3_TEXT_SCALE,
        "xtick.labelsize": 7.6 * FIG3_TEXT_SCALE, "ytick.labelsize": 7.6 * FIG3_TEXT_SCALE, "legend.fontsize": 7.6 * FIG3_TEXT_SCALE,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def set_supplement_style():
    global FIG3_TEXT_SCALE
    FIG3_TEXT_SCALE = 1.0
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 10.5,
        "axes.labelsize": 10.5, "axes.titlesize": 11.0,
        "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 8.8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# --------------------------- Data and fault traces --------------------------
def load_catalog(name, cfg):
    full = pd.read_csv(cfg["catalog"])
    full["time"] = pd.to_datetime(full["time"], format="mixed")
    full["magnitude"] = pd.to_numeric(full["magnitude"], errors="coerce")
    full = full[full["magnitude"] >= cfg["mcut"]].sort_values("time").reset_index(drop=True)
    start, end = pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"])
    test = full[(full.time >= start) & (full.time < end)].copy().reset_index(drop=True)

    etas = pd.read_csv(cfg["etas"])
    etas["time"] = pd.to_datetime(etas["time"], format="mixed")
    etas = etas[(etas.time >= start) & (etas.time < end)].sort_values("time").reset_index(drop=True)
    seis = np.load(cfg["seis"])
    lengths = {"catalog": len(test), "ETAS": len(etas), "Seis": len(seis["tll_all_scaled"])}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{name}: unaligned event-wise arrays {lengths}")
    if not np.array_equal(test.time.to_numpy(), etas.time.to_numpy()):
        raise ValueError(f"{name}: ETAS times do not align with the catalog")

    test["seis_tll"] = seis["tll_all_scaled"].astype(float)
    test["seis_sll"] = seis["sll_all_scaled"].astype(float)
    test["etas_tll"] = etas["TLL"].to_numpy(float)
    test["etas_sll"] = etas["SLL"].to_numpy(float)
    test["temporal_ig"] = test.seis_tll - test.etas_tll
    test["spatial_ig"] = test.seis_sll - test.etas_sll
    print(f"{name}: loaded {len(test):,} aligned test events")
    return test


def iter_lines(geometry):
    if geometry is None or geometry.is_empty:
        return
    if isinstance(geometry, LineString):
        yield geometry
    elif isinstance(geometry, MultiLineString):
        yield from geometry.geoms
    elif isinstance(geometry, GeometryCollection):
        for part in geometry.geoms:
            yield from iter_lines(part)


def load_faults(test):
    lon_min, lon_max = test.longitude.min(), test.longitude.max()
    lat_min, lat_max = test.latitude.min(), test.latitude.max()
    lon_pad = max((lon_max - lon_min) * 0.03, 0.01)
    lat_pad = max((lat_max - lat_min) * 0.03, 0.01)
    region = box(lon_min - lon_pad, lat_min - lat_pad, lon_max + lon_pad, lat_max + lat_pad)
    gdf = gpd.read_file(FAULT_PATH)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    segments = []
    for geom in gdf.geometry:
        clipped = geom.intersection(region)
        segments.extend(np.asarray(line.coords) for line in iter_lines(clipped) if len(line.coords) >= 2)
    return segments


# ---------------------------- Plotting primitives ---------------------------
def clean_axis(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.35, alpha=0.72)


def panel_label(ax, label, x=-0.12, y=1.15, fontsize=None):
    fontsize = 9.5 * FIG3_TEXT_SCALE if fontsize is None else fontsize
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize, fontweight="bold", ha="left", va="top")


MAGNITUDE_MAX_SIZE = {
    "ComCat": 54.0, "SCEDC": 54.0, "SanJac": 46.0,
    "SaltonSea": 46.0, "WHITE": 36.0,
}


def magnitude_marker_sizes(name, magnitudes):
    magnitudes = np.asarray(magnitudes, dtype=float)
    if name == "Simulated_incomplete":
        return 0.034 * np.power(4.0, magnitudes)
    m_min, m_max = float(np.nanmin(magnitudes)), float(np.nanmax(magnitudes))
    scaled = np.zeros_like(magnitudes) if m_max <= m_min else (magnitudes - m_min) / (m_max - m_min)
    max_size = MAGNITUDE_MAX_SIZE[name]
    return 2.0 + (max_size - 2.0) * scaled ** 2.0


def event_index_formatter(value, position):
    return f"{value / 1000:.0f}k" if abs(value) >= 1000 else f"{value:.0f}"


def add_event_index_minor_ticks(ax, name):
    if name != "WHITE":
        return
    ax.xaxis.set_minor_locator(MultipleLocator(1000))
    ax.tick_params(axis="x", which="major", bottom=True, length=3.5, width=0.60)
    ax.tick_params(axis="x", which="minor", bottom=True, length=2.0, width=0.45, color="#4A4744")


def shared_row_norm(values, quantile=0.98):
    robust = max(float(np.nanquantile(np.abs(values), quantile)), 0.05)
    return TwoSlopeNorm(vmin=-robust, vcenter=0.0, vmax=robust)


def draw_event_sequence(ax_top, ax_magnitude, test, metric, norm, name, cumulative_labelpad=2):
    index = np.arange(len(test))
    values = test[metric].to_numpy(float)
    magnitudes = test.magnitude.to_numpy(float)
    marker_sizes = magnitude_marker_sizes(name, magnitudes)
    alpha = 0.55 if name == "WHITE" else 0.82

    ax_top.scatter(index, values, c=values, s=3.2, cmap=CMAP, norm=norm,
                   alpha=0.9, linewidths=0, rasterized=True, zorder=2)
    ax_top.axhline(0, color=COLORS["zero"], linestyle=(0, (3, 2)),
                   linewidth=0.65, alpha=0.8, zorder=1)
    ax_top.set_ylabel("Temporal Information Gain" if metric == "temporal_ig"
                      else "Spatial Information Gain")
    ax_top.tick_params(axis="x", labelbottom=False)
    clean_axis(ax_top)

    cumulative_axis = ax_top.twinx()
    cumulative_axis.plot(index, np.nancumsum(values), color=COLORS["cumulative"],
                         linewidth=1.15, zorder=3)
    score = "TLL" if metric == "temporal_ig" else "SLL"
    cumulative_axis.set_ylabel(rf"Cumulative $\Delta${score}",
                               color=COLORS["cumulative"], labelpad=cumulative_labelpad)
    cumulative_axis.tick_params(axis="y", colors=COLORS["cumulative"], pad=1.5)
    cumulative_axis.spines["top"].set_visible(False)
    cumulative_axis.spines["right"].set_color(COLORS["cumulative"])

    magnitude_scatter = ax_magnitude.scatter(
        index, magnitudes, c=values, s=marker_sizes, cmap=CMAP, norm=norm,
        alpha=alpha, linewidths=0, rasterized=True, zorder=2,
    )
    ax_magnitude.set_ylabel("Magnitude")
    ax_magnitude.set_xlabel("Event index")
    add_event_index_minor_ticks(ax_magnitude, name)
    ax_magnitude.set_ylim(float(np.nanmin(magnitudes)) - 0.15,
                          float(np.nanmax(magnitudes)) + 0.30)
    clean_axis(ax_magnitude)
    return magnitude_scatter


# -------------------------- Manual event annotations ------------------------
# Manually specified intervals in event-index coordinates. Add or remove as many
# intervals as needed. Each tuple is (start_index, end_index, label), with
# optional fields (mainshock_indices, include_in_statistics, interval_kind).
MANUAL_SHADED_INTERVALS = {
    "ComCat": [(6146, 7574, "2019 Ridgecrest sequence")],
    "SCEDC": [(2084, 3350, "2019 Ridgecrest sequence")],
    "SanJac": [(688, 937, "2016 Borrego Springs earthquake sequence")],
    "SaltonSea": [(2209, 2807, "2017 Brawley swarm", [], False, "swarm")],
    "WHITE": [
        (9118, 13518, "2018 Cahuilla swarm activation", [], False, "swarm"),
        (19472, 20688, "2020 Anza earthquake sequence", [19472], True),
    ],
}

# Statistics-label positions: x is event index and y is an axis-height fraction.
INTERVAL_STATS_POSITIONS = {
    "ComCat": {"x": 7500, "y": 0.22, "ha": "center"},
    "SCEDC": {"x": 3100, "y": 0.22, "ha": "center"},
    "SanJac": {"x": 1500, "y": 0.22, "ha": "center"},
    "WHITE": {"x": 21200, "y": 0.22, "ha": "right"},
}

# Large events marked independently of the shaded intervals.
BIG_EVENT_INDICES = {
    "ComCat": [6146, 6452],
    "SCEDC": [2084, 2388],
    "SanJac": [688],
    "SaltonSea": [],
    "WHITE": [19472],
}

# Optional label offsets in display points: (horizontal, vertical).
# Edit these values to reposition labels without changing interval detection.
EVENT_LABEL_OFFSETS = {
    "ComCat": (7, 0), "SCEDC": (7, 0), "SanJac": (7, 0),
    "SaltonSea": (7, 0), "WHITE": (7, 0),
}

# Horizontal offsets for the sequence labels in event-index units.
EPISODE_LABEL_INDEX_OFFSETS = {
    "ComCat": 0, "SCEDC": 0, "SanJac": 690,
    "SaltonSea": 0, "WHITE": 1000,
}
EPISODE_LABEL_Y = {
    "ComCat": 0.95, "SCEDC": 0.86, "SanJac": 0.42,
    "SaltonSea": 0.95, "WHITE": 0.95,
}

# Optional manually adjusted display boxes in (lon_min, lon_max, lat_min, lat_max).
# Leave lists empty to show only the cells selected by the Fig. S2 rule.
MANUAL_REGION_BOXES = {
    "ComCat": {
        "seis": [(-126, -124, 40, 41),(-120.70, -119.90, 36.00, 36.70),(-116.25, -115.50, 31.35, 32.05), (-117.25, -116.250, 33.35, 34.25),], #
        "etas": [(-121.50, -120.65, 35.25, 35.95), (-116.00, -115.20, 32.30, 33.05),(-121.50, -118.5, 40.30, 42.05)],
    },
    "SCEDC": {
        "seis": [(-116.60, -116.05, 33.15, 33.55), (-117.05, -116.50, 33.75, 34.15)],
        "etas": [ (-115.95, -114.85, 31.95, 32.75)], #(-117.85, -117.25, 35.35, 36.0),
    },
    "SanJac": {
        "seis": [(-116.9, -116.65, 33.60, 33.75)],
        "etas": [(-116.98, -116.85, 33.90, 34.02), (-116.87, -116.75, 33.52, 33.63),(-116.15, -116.00, 33.05, 33.35)],
    },
    "SaltonSea": {
        "seis": [(-115.80, -115.65, 32.53, 32.68)],
        "etas": [(-115.66, -115.54, 33.00, 33.19), (-115.53, -115.44, 32.85, 32.95)],
    },
    "WHITE": {
        "seis": [(-116.48, -116.28, 33.30, 33.43),(-116.85, -116.7, 33.65, 33.78)],
        "etas": [(-116.96, -116.76, 33.86, 33.98), (-116.83, -116.69, 33.46, 33.57)],
    },
}


def configured_intervals(name):
    intervals = []
    for item in MANUAL_SHADED_INTERVALS.get(name, ()):
        start, end, label = item[:3]
        mainshocks = item[3] if len(item) > 3 else BIG_EVENT_INDICES[name]
        include_in_statistics = item[4] if len(item) > 4 else True
        kind = item[5] if len(item) > 5 else "sequence"
        intervals.append({
            "start": start, "end": end, "label": label,
            "mainshocks": mainshocks,
            "include_in_statistics": include_in_statistics, "kind": kind,
        })
    return intervals


def episode_label(interval):
    return interval["label"]


def interval_date_range(test, interval):
    start = pd.Timestamp(test.iloc[interval["start"]]["time"])
    end = pd.Timestamp(test.iloc[interval["end"]]["time"])
    dash = "\N{EN DASH}"
    if start.date() == end.date():
        return f"{start.day} {start:%b %Y}"
    if start.year == end.year and start.month == end.month:
        return f"{start.day}{dash}{end.day} {end:%b %Y}"
    if start.year == end.year:
        return f"{start.day} {start:%b}{dash}{end.day} {end:%b %Y}"
    return f"{start.day} {start:%b %Y}{dash}{end.day} {end:%b %Y}"


def add_calendar_year_axis(ax, test, end_time, month_labels=None, *, year_step=1):
    times = pd.to_datetime(test["time"]).reset_index(drop=True)
    years = times.dt.year.to_numpy()
    unique_years = np.unique(years)[::year_step]
    tick_indices = [int(np.flatnonzero(years == year)[0]) for year in unique_years]
    tick_labels = [str(year) for year in unique_years]
    end = pd.Timestamp(end_time)
    end_label = str(end.year) if (end.month, end.day) == (1, 1) else end.strftime("%b %Y")
    if end.year not in unique_years:
        tick_indices.append(len(test) - 1)
        tick_labels.append(end_label)
    date_axis = ax.secondary_xaxis("top")
    date_axis.set_xticks(tick_indices)
    date_axis.set_xticklabels(tick_labels)
    date_axis.tick_params(axis="x", which="major", length=2.2, width=0.6, pad=2)
    if month_labels:
        month_indices, month_tick_labels = [], []
        for date, label in month_labels:
            matches = np.flatnonzero(times >= pd.Timestamp(date))
            if len(matches):
                month_indices.append(int(matches[0]))
                month_tick_labels.append(label)
        date_axis.set_xticks(month_indices, minor=True)
        date_axis.set_xticklabels(month_tick_labels, minor=True)
        date_axis.tick_params(
            axis="x", which="minor", direction="in", length=2.0, width=0.5,
            pad=-10, labelsize=6.8 * FIG3_TEXT_SCALE, colors="#6F6A64",
        )
    date_axis.spines["top"].set_linewidth(0.6)
    return date_axis


def annotate_gain_episodes(axes, test, intervals, name, shade=False, add_labels=False):
    for interval in intervals:
        if shade:
            shade_color = "#86A7A4" if interval.get("kind") == "swarm" else "#B8A99A"
            for ax in axes:
                ax.axvspan(interval["start"], interval["end"], color=shade_color,
                           alpha=0.11, linewidth=0, zorder=0)
        for index in interval["mainshocks"]:
            for ax in axes:
                ax.axvline(index, color="#4B4947", linestyle=(0, (3, 2)),
                           linewidth=0.72, alpha=0.88, zorder=4)
            magnitude = float(test.iloc[index].magnitude)
            axes[1].scatter(index, magnitude, marker="*", s=60,
                            facecolor="#F4EEE6", edgecolor="#3D3A37",
                            linewidth=0.78, zorder=6)
            axes[1].annotate(
                f"M{magnitude:.1f}", (index, magnitude),
                xytext=EVENT_LABEL_OFFSETS[name], textcoords="offset points",
                ha="left", va="center", fontsize=6.5 * FIG3_TEXT_SCALE, color="#302E2C",
            )
        if add_labels:
            midpoint = (0.5 * (interval["start"] + interval["end"])
                        + EPISODE_LABEL_INDEX_OFFSETS[name])
            label = (f"{episode_label(interval)}\n"
                     f"{interval_date_range(test, interval)}")
            label_color = "#527B78" if interval.get("kind") == "swarm" else "#4A4541"
            axes[0].text(midpoint, EPISODE_LABEL_Y[name], label,
                         transform=axes[0].get_xaxis_transform(), ha="center",
                         va="top", fontsize=6.5 * FIG3_TEXT_SCALE, color=label_color)


def temporal_interval_statistics(test, intervals):
    if not intervals:
        return None
    interval_mask = np.zeros(len(test), dtype=bool)
    for interval in intervals:
        if not interval.get("include_in_statistics", True):
            continue
        start = max(0, int(interval["start"]))
        end = min(len(test) - 1, int(interval["end"]))
        if end >= start:
            interval_mask[start:end + 1] = True
    if not np.any(interval_mask):
        return None
    values = test["temporal_ig"].to_numpy(dtype=float)
    valid = np.isfinite(values)
    inside = valid & interval_mask
    outside = valid & ~interval_mask
    total_gain = float(np.sum(values[valid]))
    interval_gain = float(np.sum(values[inside]))
    outside_gain = float(np.sum(values[outside]))
    contribution = np.nan if np.isclose(total_gain, 0.0) else 100.0 * interval_gain / total_gain
    mean_all = float(np.mean(values[valid])) if np.any(valid) else np.nan
    mean_interval = float(np.mean(values[inside])) if np.any(inside) else np.nan
    mean_outside = float(np.mean(values[outside])) if np.any(outside) else np.nan
    return {
        "n_interval": int(np.sum(interval_mask)), "n_total": int(len(test)),
        "event_fraction": 100.0 * np.mean(interval_mask),
        "gain_contribution": contribution,
        "total_gain": total_gain, "interval_gain": interval_gain,
        "outside_gain": outside_gain, "mean_all": mean_all,
        "mean_interval": mean_interval, "mean_outside": mean_outside,
        "mean_change": mean_outside - mean_all,
    }


def print_temporal_interval_statistics(name, stats):
    print(f"{name}: shaded-interval temporal information gain")
    print(f"  Events in interval: {stats['n_interval']:,}/{stats['n_total']:,} "
          f"({stats['event_fraction']:.2f}%)")
    print(f"  Cumulative net Delta TLL: all={stats['total_gain']:.6f}, "
          f"interval={stats['interval_gain']:.6f}, outside={stats['outside_gain']:.6f}")
    contribution = ("undefined" if not np.isfinite(stats['gain_contribution'])
                    else f"{stats['gain_contribution']:.2f}%")
    print(f"  Interval contribution to cumulative net Delta TLL: {contribution}")
    print(f"  Mean Delta TLL (nats event^-1): all={stats['mean_all']:.6f}, "
          f"interval={stats['mean_interval']:.6f}, "
          f"after exclusion={stats['mean_outside']:.6f}")
    print(f"  Change after exclusion: {stats['mean_change']:+.6f} nats event^-1")


def annotate_temporal_interval_statistics(ax, test, intervals, name):
    stats = temporal_interval_statistics(test, intervals)
    if stats is None:
        return
    print_temporal_interval_statistics(name, stats)
    contribution = ("undefined" if not np.isfinite(stats["gain_contribution"])
                    else f'{stats["gain_contribution"]:.2f}%')
    text = (f'{stats["event_fraction"]:.1f}% of events\n'
            f'\N{RIGHTWARDS ARROW} {contribution} of total temporal IG')
    position = INTERVAL_STATS_POSITIONS[name]
    x = float(np.clip(position["x"], 0, max(len(test) - 1, 0)))
    ax.text(x, position["y"], text, transform=ax.get_xaxis_transform(),
            ha=position["ha"], va="top",
            fontsize=5 * FIG3_TEXT_SCALE, color="#34312F", zorder=8,
            bbox={"facecolor": "#B8A99A", "edgecolor": "#8F8174",
                  "linewidth": 0.35, "alpha": 0.16, "pad": 1.8})


# ------------------------- Geographic distributions -------------------------
def draw_dominant_regions(ax, name):
    for key, color in [("seis", COLORS["positive"]), ("etas", COLORS["negative"])]:
        for lon_min, lon_max, lat_min, lat_max in MANUAL_REGION_BOXES[name][key]:
            ax.add_patch(Rectangle(
                (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                facecolor=mpl.colors.to_rgba(color, 0.10), edgecolor=color, linewidth=1.15,
                linestyle=(0, (4, 2)), zorder=6,
            ))


def draw_geographic_distribution(ax, test, metric, norm, faults, intervals, name,
                                 show_dominant_regions=False, dominant_legend=True,
                                 plot_major_name=False):
    values = test[metric].to_numpy(float)
    for segment in faults:
        ax.plot(segment[:, 0], segment[:, 1], color="#B8B3AD",
                linewidth=0.28, alpha=0.50, zorder=1)
    scatter = ax.scatter(test.longitude, test.latitude, c=values, s=3.0,
                         cmap=CMAP, norm=norm, alpha=0.9, linewidths=0,
                         rasterized=True, zorder=3)

    lon_pad = max((test.longitude.max() - test.longitude.min()) * 0.025, 0.005)
    lat_pad = max((test.latitude.max() - test.latitude.min()) * 0.025, 0.005)
    ax.set_xlim(test.longitude.min() - lon_pad, test.longitude.max() + lon_pad)
    ax.set_ylim(test.latitude.min() - lat_pad, test.latitude.max() + lat_pad)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    clean_axis(ax, grid_axis="both")

    # Use the same square map frame as the original Figure 3. The
    # supplementary canvas is widened so this square can fill the row height.
    ax.set_box_aspect(1)

    # Narrow regional catalogs need fewer longitude ticks to avoid labels
    # running together in the square map panels.
    longitude_span = float(test.longitude.max() - test.longitude.min())
    if longitude_span < 2.0:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    if show_dominant_regions:
        draw_dominant_regions(ax, name)
        handles = [
            Rectangle((0, 0), 1, 1, facecolor=COLORS["positive"],
                      edgecolor=COLORS["positive"], alpha=0.18,
                      label="Seis-DeepSTPP dominant"),
            Rectangle((0, 0), 1, 1, facecolor=COLORS["negative"],
                      edgecolor=COLORS["negative"], alpha=0.18,
                      label="ETAS dominant"),
        ]
        if dominant_legend:
            ax.legend(handles=handles, loc="lower left", frameon=False,
                      fontsize=5 * FIG3_TEXT_SCALE, handlelength=1.2, borderaxespad=0.3)

    if plot_major_name:
        labeled = False
        for interval in intervals:
            for index in interval["mainshocks"]:
                event = test.iloc[index]
                ax.scatter(event.longitude, event.latitude, marker="*", s=60,
                        facecolor="#F4EEE6", edgecolor="#343230", linewidth=0.75,
                        zorder=7)
                if not labeled:
                    ax.annotate(episode_label(interval),
                                (event.longitude, event.latitude), xytext=(0, 14),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=6.5 * FIG3_TEXT_SCALE, color="#302E2C", zorder=8)
                    labeled = True
    return scatter


# ----------------------- Shared figure composition --------------------------
def build_catalog_plot_context(name, test, report_intervals=False):
    intervals = configured_intervals(name)
    if report_intervals:
        summary = [(item["start"], item["end"], item["mainshocks"]) for item in intervals]
        print(f"{name}: manual shaded intervals = {summary}")
    return {
        "name": name,
        "test": test,
        "faults": load_faults(test),
        "intervals": intervals,
        "temporal_norm": shared_row_norm(test.temporal_ig.to_numpy(float)),
        "spatial_norm": shared_row_norm(test.spatial_ig.to_numpy(float)),
    }


def add_sequence_axes(fig, subplot_spec, sharex=None):
    grid = subplot_spec.subgridspec(2, 1, height_ratios=[4.0, 2.5], hspace=0.08)
    top = fig.add_subplot(grid[0], sharex=sharex) if sharex is not None else fig.add_subplot(grid[0])
    magnitude = fig.add_subplot(grid[1], sharex=top)
    return top, magnitude


def add_map_axes(fig, subplot_spec, gap=0.40):
    grid = subplot_spec.subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=gap)
    return fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])


def add_ig_colorbar(fig, color_axis, scatter, label):
    colorbar = fig.colorbar(scatter, cax=color_axis)
    colorbar.set_label(label)
    colorbar.outline.set_linewidth(0.45)
    return colorbar


def annotate_cumulative_origin(axis, name, metric, label_side=None):
    # Mark the baseline before the first scored event without shifting the data.
    curve = axis.lines[0]
    cumulative = np.asarray(curve.get_ydata(), dtype=float)
    xlim, ylim = axis.get_xlim(), axis.get_ylim()
    color = COLORS["cumulative"]
    right = label_side == "right"
    below = (label_side == "below" if label_side is not None
             else metric == "spatial_ig" and name in {"SanJac", "SaltonSea"})
    axis.axhline(0, color=color, linewidth=0.75,
                 linestyle=(0, (1.2, 2.5)), alpha=0.75, zorder=2)
    axis.plot([-1, 0], [0, cumulative[0]], color=color, linewidth=1.15, zorder=4)
    axis.plot(-1, 0, marker="o", markersize=4.5, markerfacecolor="white",
              markeredgecolor=color, markeredgewidth=1.0, zorder=5)
    axis.annotate(
        "CIG = 0", xy=(-1, 0), xycoords="data",
        xytext=(7, 0) if right else (0, -7 if below else 7),
        textcoords="offset points",
        ha="left" if right else "center",
        va="center" if right else ("top" if below else "bottom"),
        fontsize=6.5 * FIG3_TEXT_SCALE, color=color, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
    )
    axis.set_xlim(xlim)
    axis.set_ylim(ylim)
    assert np.array_equal(curve.get_ydata(), cumulative)


def draw_catalog_panels(fig, axes, context, cumulative_labelpad,
                        compact_sequence_labels=False, dominant_legend=True,
                        show_dominant_regions=True, cumulative_origin_sides=None):
    name = context["name"]
    test = context["test"]
    intervals = context["intervals"]
    temporal_scatter = draw_event_sequence(
        axes["t_top"], axes["t_magnitude"], test, "temporal_ig",
        context["temporal_norm"], name, cumulative_labelpad=cumulative_labelpad,
    )
    spatial_scatter = draw_event_sequence(
        axes["s_top"], axes["s_magnitude"], test, "spatial_ig",
        context["spatial_norm"], name, cumulative_labelpad=cumulative_labelpad,
    )
    for metric, left_axis, score in [
        ("temporal_ig", axes["t_top"], "TLL"),
        ("spatial_ig", axes["s_top"], "SLL"),
    ]:
        cumulative_axes = [axis for axis in fig.axes
                           if axis is not left_axis
                           and axis.get_ylabel().startswith("Cumulative ")
                           and axis.get_ylabel().endswith(score)
                           and axis.get_subplotspec() == left_axis.get_subplotspec()]
        if len(cumulative_axes) != 1:
            raise ValueError(f"Expected one cumulative {score} axis for {name}")
        side = (cumulative_origin_sides or {}).get((name, metric))
        annotate_cumulative_origin(cumulative_axes[0], name, metric, label_side=side)

    # The Ridgecrest sequence expands July 2019 over much of the event-index axis.
    # Two restrained month labels add calendar context without crowding the year ticks.
    scedc_months = [("2019-07-01", "Jul"), ("2019-08-01", "Aug")] if name == "SCEDC" else None
    add_calendar_year_axis(axes["t_top"], test, CATALOGS[name]["end"], scedc_months)

    draw_geographic_distribution(
        axes["t_map"], test, "temporal_ig", context["temporal_norm"],
        context["faults"], intervals, name,
    )
    draw_geographic_distribution(
        axes["s_map"], test, "spatial_ig", context["spatial_norm"],
        context["faults"], intervals, name,
        show_dominant_regions=show_dominant_regions,
        dominant_legend=dominant_legend, plot_major_name=True,
    )

    add_ig_colorbar(fig, axes["t_color"], temporal_scatter, "Temporal IG")
    add_ig_colorbar(fig, axes["s_color"], spatial_scatter, "Spatial IG")
    annotate_gain_episodes(
        [axes["t_top"], axes["t_magnitude"]], test, intervals, name,
        shade=True, add_labels=True,
    )
    annotate_temporal_interval_statistics(axes["t_top"], test, intervals, name)
    annotate_gain_episodes(
        [axes["s_top"], axes["s_magnitude"]], test, intervals, name,
    )
    if compact_sequence_labels:
        axes["t_top"].set_ylabel("Temporal IG")
        axes["s_top"].set_ylabel("Spatial IG")


# ------------------------------- Main figure --------------------------------
def figure3_cumulative_axis_on_left(fig, axes, compact_labels=False):
    # Change presentation only; retain both original scales, curves and origin annotations.
    for key, score in [("t_top", "TLL"), ("s_top", "SLL")]:
        if key not in axes:
            continue
        event_axis = axes[key]
        matches = [axis for axis in fig.axes if axis is not event_axis
                   and axis.get_ylabel().startswith("Cumulative ")
                   and axis.get_ylabel().endswith(score)
                   and axis.get_subplotspec() == event_axis.get_subplotspec()]
        if len(matches) != 1:
            raise ValueError(f"Expected one Figure 3 cumulative {score} axis")
        cumulative_axis = matches[0]
        limits = (event_axis.get_ylim(), cumulative_axis.get_ylim())
        curve = cumulative_axis.lines[0].get_ydata().copy()
        event_axis.yaxis.tick_right()
        event_axis.yaxis.set_label_position("right")
        event_axis.tick_params(axis="y", which="both", left=False, labelleft=False,
                               right=True, labelright=True, colors="black")
        event_axis.spines["left"].set_visible(False)
        event_axis.spines["right"].set_visible(True)
        event_axis.spines["right"].set_color("black")
        event_axis.grid(False, axis="y")
        cumulative_axis.yaxis.tick_left()
        cumulative_axis.yaxis.set_label_position("left")
        cumulative_axis.tick_params(axis="y", which="both", left=True, labelleft=True,
                                    right=False, labelright=False, colors=COLORS["cumulative"])
        cumulative_axis.spines["right"].set_visible(False)
        cumulative_axis.spines["left"].set_visible(True)
        cumulative_axis.spines["left"].set_color(COLORS["cumulative"])
        cumulative_axis.grid(axis="y", color=COLORS["grid"], linewidth=0.35, alpha=0.72)
        cumulative_axis.set_ylabel("Cumulative IG" if compact_labels else "Cumulative Information Gain",
                                   color=COLORS["cumulative"])
        if compact_labels:
            event_axis.set_ylabel("Temporal IG" if key == "t_top" else "Spatial IG")
        assert event_axis.yaxis.get_label_position() == "right"
        assert cumulative_axis.yaxis.get_label_position() == "left"
        assert (event_axis.get_ylim(), cumulative_axis.get_ylim()) == limits
        np.testing.assert_array_equal(cumulative_axis.lines[0].get_ydata(), curve)


def make_figure(name, test, filename=None):
    set_style(source_width_mm=14.0 * 25.4, font_factor=0.8)
    context = build_catalog_plot_context(name, test, report_intervals=True)
    fig = plt.figure(figsize=(14, 8.7), dpi=600)
    outer = fig.add_gridspec(2, 2, width_ratios=[2.20, 1.05],
                             hspace=0.27, wspace=0.29)
    t_top, t_magnitude = add_sequence_axes(fig, outer[0, 0])
    s_top, s_magnitude = add_sequence_axes(fig, outer[1, 0], sharex=t_top)
    t_map, t_color = add_map_axes(fig, outer[0, 1])
    s_map, s_color = add_map_axes(fig, outer[1, 1])
    axes = {
        "t_top": t_top, "t_magnitude": t_magnitude,
        "s_top": s_top, "s_magnitude": s_magnitude,
        "t_map": t_map, "t_color": t_color,
        "s_map": s_map, "s_color": s_color,
    }
    draw_catalog_panels(fig, axes, context, cumulative_labelpad=0.5)
    figure3_cumulative_axis_on_left(fig, axes)

    panel_label(t_top, "a", x=-0.05)
    panel_label(t_map, "b")
    panel_label(s_top, "c", x=-0.05)
    panel_label(s_map, "d")
    fig.subplots_adjust(left=0.082, right=0.965, bottom=0.075, top=0.955)
    path = OUTPUT_DIR / (filename or f"Fig_eventwise_integrated_{name}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    if path.suffix.lower() == ".pdf":
        fig.savefig(path.with_name(f"{path.stem}_preview.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path

NO_GHOST_RESULT_DIR = (
    PROJECT_ROOT
    / "SeisDeepSTPP_next_event/results_for_reproduction/loglikelihood/no_ghost_reproduce"
)
NO_GHOST_CATALOGS = {
    "ComCat": {
        **CATALOGS["ComCat"],
        "seis": NO_GHOST_RESULT_DIR / "ComCat_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
    },
    "SCEDC": {
        **CATALOGS["SCEDC"],
        "seis": NO_GHOST_RESULT_DIR / "SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
    },
    "SanJac": {
        **CATALOGS["SanJac"],
        "seis": NO_GHOST_RESULT_DIR / "SanJac_M10_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
    },
    "SaltonSea": {
        **CATALOGS["SaltonSea"],
        "seis": NO_GHOST_RESULT_DIR / "SaltonSea_M10_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
    },
    "WHITE": {
        **CATALOGS["WHITE"],
        "seis": NO_GHOST_RESULT_DIR / "White_M06_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
    },
}

def _make_supplement_rows(catalog_names, filename, with_representative_points):
    catalogs = CATALOGS if with_representative_points else NO_GHOST_CATALOGS
    horizontal_scale = 0.78
    vertical_scale = 0.62
    source_width_in = 28.0 * horizontal_scale
    set_supplement_style()
    fig = plt.figure(
        figsize=(source_width_in, 4.35 * len(catalog_names) * vertical_scale),
        dpi=300,
    )
    stack = fig.add_gridspec(len(catalog_names), 1, hspace=0.34)
    panel_letters = iter(chr(ord("a") + i) for i in range(4 * len(catalog_names)))

    for row, name in enumerate(catalog_names):
        test = load_catalog(name, catalogs[name])
        context = build_catalog_plot_context(name, test)

        catalog_row = stack[row].subgridspec(1, 2, wspace=0.20)
        temporal_pair = catalog_row[0, 0].subgridspec(
            1, 2, width_ratios=[2.20, 1.05], wspace=0.34,
        )
        spatial_pair = catalog_row[0, 1].subgridspec(
            1, 2, width_ratios=[2.20, 1.05], wspace=0.34,
        )

        t_top, t_magnitude = add_sequence_axes(fig, temporal_pair[0, 0])
        t_map, t_color = add_map_axes(fig, temporal_pair[0, 1])
        s_top, s_magnitude = add_sequence_axes(fig, spatial_pair[0, 0], sharex=t_top)
        s_map, s_color = add_map_axes(fig, spatial_pair[0, 1])
        axes = {
            "t_top": t_top, "t_magnitude": t_magnitude,
            "s_top": s_top, "s_magnitude": s_magnitude,
            "t_map": t_map, "t_color": t_color,
            "s_map": s_map, "s_color": s_color,
        }
        draw_catalog_panels(
            fig, axes, context, cumulative_labelpad=2,
            compact_sequence_labels=True, dominant_legend=False,
            show_dominant_regions=with_representative_points,
            # The WHITE cumulative origin is near the upper edge in this ablation.
            cumulative_origin_sides=None if with_representative_points else {("WHITE", "temporal_ig"): "below"},
        )

        figure3_cumulative_axis_on_left(fig, axes, compact_labels=True)

        t_top.text(
            -0.13, 1.30, name, transform=t_top.transAxes,
            fontsize=12.0, fontweight="bold", ha="left", va="bottom",
        )
        for ax, panel_x in [
            (t_top, -0.08), (t_map, -0.12),
            (s_top, -0.08), (s_map, -0.12),
        ]:
            panel_label(ax, next(panel_letters), x=panel_x, fontsize=12.0)

    bottom, top = (0.038, 0.978) if with_representative_points else (0.032, 0.982)
    fig.subplots_adjust(left=0.045, right=0.982, bottom=bottom, top=top)
    output_path = OUTPUT_DIR / filename
    fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path

def _make_synthetic_figure(name, test, filename):
    with mpl.rc_context():
        set_style(source_width_mm=14.0 * 25.4, font_factor=0.8)
        intervals = configured_intervals(name)
        norm = shared_row_norm(test["temporal_ig"].to_numpy(float))
        fig = plt.figure(figsize=(8.4, 4.4), dpi=600)
        try:
            grid = fig.add_gridspec(1, 1)
            temporal_axis, magnitude_axis = add_sequence_axes(fig, grid[0, 0])
            draw_event_sequence(
                temporal_axis, magnitude_axis, test, "temporal_ig",
                norm, name, cumulative_labelpad=0.5,
            )
            _, _, cumulative_axis = fig.axes
            annotate_cumulative_origin(
                cumulative_axis, name, "temporal_ig", label_side="right",
            )
            add_calendar_year_axis(
                temporal_axis, test, CATALOGS[name]["end"], year_step=5,
            )
            annotate_gain_episodes(
                [temporal_axis, magnitude_axis], test, intervals, name,
                shade=True, add_labels=True,
            )
            annotate_temporal_interval_statistics(temporal_axis, test, intervals, name)
            figure3_cumulative_axis_on_left(fig, {"t_top": temporal_axis})
            fig.subplots_adjust(left=0.105, right=0.895, bottom=0.14, top=0.91)
            path = OUTPUT_DIR / filename
            fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
            if path.suffix.lower() == ".pdf":
                fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight",
                            facecolor="white")
        finally:
            plt.close(fig)
    return path

def plot_figure_3():
    """Reproduce the temporal and spatial information gains in SCEDC."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        test = load_catalog("SCEDC", CATALOGS["SCEDC"])
        return make_figure("SCEDC", test, filename="Fig_3_event_wise_IG.png")


def plot_figure_s2():
    """Reproduce the event-wise gains in the other four real catalogs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        return _make_supplement_rows(
            ("ComCat", "SanJac", "SaltonSea", "WHITE"),
            "Fig_S2_event_wise_IG.png", with_representative_points=True,
        )


def plot_figure_s6():
    """Reproduce the five-catalog ablation without representative points."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        return _make_supplement_rows(
            ("ComCat", "SCEDC", "SanJac", "SaltonSea", "WHITE"),
            "Fig_S6_event_wise_IG_no_ghost.png", with_representative_points=False,
        )


def plot_figure_s18():
    """Reproduce the temporal information gain for the incomplete synthetic catalog."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "Simulated_incomplete"
    test = load_catalog(name, CATALOGS[name])
    with mpl.rc_context():
        mpl.rcdefaults()
        path = _make_synthetic_figure(name, test, "Fig_S18_event_wise_IG_Simulated_incomplete.pdf")
    return path.with_suffix(".png")

def table_s3_results():
    """Return the temporal gains before and after excluding the annotated sequences."""
    figure3_exclusion_rows = []
    for catalog_name in ["ComCat", "SCEDC", "SanJac", "WHITE"]:
        catalog_test = load_catalog(catalog_name, CATALOGS[catalog_name])
        catalog_intervals = configured_intervals(catalog_name)
        included_intervals = [
            interval for interval in catalog_intervals
            if interval.get("include_in_statistics", True)
        ]
        stats = temporal_interval_statistics(catalog_test, included_intervals)
        if stats is None:
            continue

        figure3_exclusion_rows.append({
            "Catalog": catalog_name,
            "Excluded sequence": "; ".join(interval["label"] for interval in included_intervals),
            "All test events, n": stats["n_total"],
            "Excluded events, n": stats["n_interval"],
            "Excluded events (%)": stats["event_fraction"],
            "Temporal IG/event (all)": stats["mean_all"],
            "Temporal IG/event (after exclusion)": stats["mean_outside"],
            "Difference (after - all)": stats["mean_change"],
        })
    return figure3_exclusion_rows
