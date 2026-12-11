"""Reproduce the source-event parameter maps and time series in Figures 4 and S7-S11.

Align the archived temporal information gains to their test events. For each
event as a source, summarize its parameters across the later test prediction
windows in which it appears. Plot the resulting medians and interquartile
ranges alongside temporal gains and maps, without refitting either model.
"""

import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import (
    FormatStrFormatter, FuncFormatter, MaxNLocator, MultipleLocator, ScalarFormatter,
)

from .figure5 import etas_space_integral_base, etas_time_integral

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
DATASETS = PROJECT_ROOT / "Datasets"
ETAS_ARCHIVE = PROJECT_ROOT / "ETAS/results_for_reproduction/outputs"
NEXT_EVENT_ARCHIVE = PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction"
RESULT_SET = "ghost_trigger_time_mag_new_reproduce"
FAULT_PATH = DATASETS / "assets/faults/CFM7.0/obj/preferred/traces/shp/CFM7.0_traces.shp"
DEFAULT_ROLLING_WINDOW = 101
REGION_RADIUS_KM = {"ComCat": 120.0, "SCEDC": 120.0, "SanJac": 35.0, "SaltonSea": 35.0, "WHITE": 35.0}
REGION_DISPLAY_EXPANSION = 0.60

CATALOGS = {
    "SCEDC": {
        "catalog": DATASETS / "SCEDC/data/processed_catalog/SCEDC_catalog_M25.csv",
        "etas": ETAS_ARCHIVE / "SCEDC/25/augmented_catalog.csv",
        "score_file": "SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2014-01-01",
        "end": "2020-01-01",
        "mc": 2.5,
        "bounds": (-122.0, -114.0, 32.0, 37.0),
        "window": (2084, 3350),
        "mainshocks": [2084, 2388],
        "sequence_label": "2019 Ridgecrest sequence",
        "etas_label_corners": {
            "k": ("left", "bottom"),
            "alpha": ("right", "top"),
            "c": ("left", "top"),
            "omega": ("left", "top"),
            "d": ("left", "top"),
            "gamma": ("right", "top"),
            "rho": ("right", "top"),
        },
    },
    "ComCat": {
        "catalog": DATASETS / "Comcat/data/Preprocessed_catalog/ComCat_catalog.csv",
        "etas": ETAS_ARCHIVE / "ComCat/25_1980/augmented_catalog.csv",
        "score_file": "ComCat_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2014-01-01",
        "end": "2020-01-17",
        "mc": 2.5,
        "bounds": (-125.9, -112.6, 31.0, 43.5),
        "window": (6146, 7574),
        "mainshocks": [6146, 6452],
        "sequence_label": "2019 Ridgecrest sequence",
    },
    "SanJac": {
        "catalog": DATASETS / "QTM/SanJac_catalog.csv",
        "etas": ETAS_ARCHIVE / "SanJac/10/augmented_catalog.csv",
        "score_file": "SanJac_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2016-01-01",
        "end": "2018-01-01",
        "mc": 1.0,
        "bounds": (-117.0, -116.0, 33.0, 34.0),
        "window": (688, 937),
        "mainshocks": [688],
        "sequence_label": "2016 Borrego Springs earthquake sequence",
    },
    "SaltonSea": {
        "catalog": DATASETS / "QTM/SaltonSea_catalog.csv",
        "etas": ETAS_ARCHIVE / "SaltonSea/10/augmented_catalog.csv",
        "score_file": "SaltonSea_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2016-01-01",
        "end": "2018-01-01",
        "mc": 1.0,
        "bounds": (-116.0, -115.0, 32.5, 33.3),
        "window": (2209, 2807),
        "window_kind": "swarm",
        "selection_center": (-115.5504, 32.96936),
        "selection_radius_km": 5.0,
        "roi_display_expansion": 0.2,
        "mainshocks": [],
        "sequence_label": "2017 Brawley swarm",
    },
    "WHITE": {
        "catalog": DATASETS / "WHITE/WHITE_catalog.csv",
        "etas": ETAS_ARCHIVE / "WHITE/06/augmented_catalog.csv",
        "score_file": "White_M06_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2017-01-01",
        "end": "2021-01-01",
        "mc": 0.6,
        "bounds": None,
        "window": (19472, 20688),
        "mainshocks": [19472],
        "sequence_label": "2020 Anza earthquake sequence",
        "context_windows": [(9118, 13518, '2018 Cahuilla swarm activation', 'swarm')],
        "window_label_positions": {'2018 Cahuilla swarm activation': (15000, 0.28)},
        "roi_display_expansion": 0.25,
    },
    "Simulated": {
        "catalog": DATASETS / "ETAS_simulated/data/preprocessed_catalog/ETAS_simulated.csv",
        "etas": ETAS_ARCHIVE / "Synthetic/20_complete_ideal/augmented_catalog.csv",
        "score_file": "Simulated_M20_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "start": "2000-01-01",
        "end": "2020-12-31",
        "mc": 2.0,
        "bounds": (-125.9, -112.6, 31.0, 43.5),
        "window": None,
        "mainshocks": [],
        "sequence_label": None,
    },
}

MAGNITUDE_SIZE_RULES = {
    "Simulated": (6.0, 0.0007),
    "ComCat": (4.5, 0.003),
    "SCEDC": (4.5, 0.003),
    "SanJac": (5.0, 0.03),
    "SaltonSea": (5.0, 0.03),
    "WHITE": (5.0, 0.02),
}
BOUNDARY_PATHS = {
    "Simulated": DATASETS / "ETAS_simulated/data/california_shape.npy",
    "ComCat": DATASETS / "Comcat/data/california_shape.npy",
    "WHITE": DATASETS / "WHITE/WHITE_shape.npy",
}

PARAM_SPECS = {
    "k": {"label": r"$\log_{10}K$", "transform": "log10"},
    "alpha": {"label": r"$\alpha$", "transform": "linear"},
    "c": {"label": r"$\log_{10}c$", "transform": "log10"},
    "omega": {"label": r"$\omega$", "transform": "linear"},
    "d": {"label": r"$\log_{10}d$", "transform": "log10"},
    "gamma": {"label": r"$\gamma$", "transform": "linear"},
    "rho": {"label": r"$\rho$", "transform": "linear"},
}
TEMPORAL_KEYS = ["k", "alpha", "c", "omega"]
SPATIAL_KEYS = ["d", "gamma", "rho"]
NEG, POS = "#4F789B", "#B65A4A"
NEUTRAL, GRID = "#F4F1EC", "#D8D3CD"
CUMULATIVE = "#76866B"
WINDOW, ROI = "#D7B46A", "#9A6B22"
SWARM, SWARM_ROI = "#86A7A4", "#527B78"
FAULT, BOUNDARY, BACKGROUND = "#B9B3AB", "#625E59", "#A9A49E"
TEMPORAL = "#6B5F73"
ETAS_LABEL_COLOR = "#435A68"
CMAP = LinearSegmentedColormap.from_list("fig4_source_gain", [NEG, NEUTRAL, POS])

STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "font.size": 7.0, "axes.labelsize": 7.4, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.2, "axes.linewidth": 0.55, "pdf.fonttype": 42, "ps.fonttype": 42}

def _gain_norm(values, q=0.98):
    limit = max(float(np.nanquantile(np.abs(values), q)), 1e-8)
    return TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)

def _parameter_norm(values, q=(0.02, 0.98)):
    finite = np.asarray(values, float)
    finite = finite[np.isfinite(finite)]
    lo, hi = np.nanquantile(finite, q)
    center = float(np.nanmedian(finite))
    if not lo < center:
        lo = center - max(abs(center) * 0.03, 1e-8)
    if not center < hi:
        hi = center + max(abs(center) * 0.03, 1e-8)
    return TwoSlopeNorm(vmin=float(lo), vcenter=center, vmax=float(hi))

def _rolling(values, rolling_window):
    values = np.asarray(values, float)
    if rolling_window == 1:
        return values
    min_periods = min(rolling_window, max(10, rolling_window // 4))
    return pd.Series(values).rolling(rolling_window, center=True, min_periods=min_periods).median().to_numpy()

def _magnitude_sizes(name, magnitudes):
    magnitudes = np.asarray(magnitudes, float)
    base, scale = MAGNITUDE_SIZE_RULES[name]
    return scale * np.power(base, magnitudes)

def _k_formatter(value, position):
    if abs(value) < 1000:
        return f"{value:.0f}"
    scaled = value / 1000
    return f"{scaled:.0f}k" if np.isclose(scaled, round(scaled)) else f"{scaled:.1f}k"


def _set_event_index_ticks(ax, name, nbins):
    if name == "WHITE" and nbins == 3:
        ax.xaxis.set_major_locator(MultipleLocator(10000))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.tick_params(axis="x", which="major", bottom=True, length=3.5, width=0.60)
    if nbins == 3 or name == "WHITE":
        ax.xaxis.set_minor_locator(MultipleLocator(1000))
        ax.tick_params(axis="x", which="minor", bottom=True, length=2.0, width=0.45, color="#4A4744")


def _display_windows(cfg):
    windows = []
    if cfg.get("window") is not None:
        windows.append((*cfg["window"], cfg.get("sequence_label"), cfg.get("window_kind", "sequence")))
    windows.extend(cfg.get("context_windows", []))
    return windows


def _window_colors(kind):
    return (SWARM, SWARM_ROI) if kind == "swarm" else (WINDOW, ROI)

def _panel(ax, label, x=-0.13, y=1.10):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", ha="left", va="top")

def _clean(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.30, alpha=0.70)

def _haversine(lon0, lat0, lon, lat):
    lon0, lat0, lon, lat = map(np.deg2rad, [lon0, lat0, np.asarray(lon), np.asarray(lat)])
    dlon, dlat = lon - lon0, lat - lat0
    a = np.sin(dlat / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def _load_faults(map_limits):
    lon_min, lon_max, lat_min, lat_max = map_limits
    frame = gpd.read_file(FAULT_PATH, bbox=(lon_min, lat_min, lon_max, lat_max))
    if frame.crs is not None and frame.crs.to_epsg() != 4326:
        frame = frame.to_crs(epsg=4326)
    segments = []
    for geometry in frame.geometry:
        if geometry is None:
            continue
        lines = geometry.geoms if geometry.geom_type == "MultiLineString" else [geometry]
        for line in lines:
            if line.geom_type == "LineString":
                segments.append(np.asarray(line.coords)[:, :2])
    return segments

def _load_boundary(name):
    path = BOUNDARY_PATHS.get(name)
    if path is None or not path.exists():
        return np.empty((0, 2), dtype=float)
    coordinates = np.asarray(np.load(path), float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"{name}: boundary must have shape (n, 2), got {coordinates.shape}")
    boundary = coordinates[:, [1, 0]]  # Stored as latitude, longitude; plot as longitude, latitude.
    boundary = boundary[np.all(np.isfinite(boundary), axis=1)]
    if len(boundary) > 2 and not np.allclose(boundary[0], boundary[-1]):
        boundary = np.vstack([boundary, boundary[0]])
    return boundary

def _square_limits(cfg, lon, lat, boundary):
    bounds = cfg.get("bounds")
    if bounds is None:
        lon_min, lon_max = float(np.nanmin(lon)), float(np.nanmax(lon))
        lat_min, lat_max = float(np.nanmin(lat)), float(np.nanmax(lat))
    else:
        lon_min, lon_max, lat_min, lat_max = map(float, bounds)
    if len(boundary):
        lon_min, lon_max = min(lon_min, float(np.nanmin(boundary[:, 0]))), max(lon_max, float(np.nanmax(boundary[:, 0])))
        lat_min, lat_max = min(lat_min, float(np.nanmin(boundary[:, 1]))), max(lat_max, float(np.nanmax(boundary[:, 1])))
        lon_pad = max((lon_max - lon_min) * 0.025, 0.005)
        lat_pad = max((lat_max - lat_min) * 0.025, 0.005)
        lon_min, lon_max = lon_min - lon_pad, lon_max + lon_pad
        lat_min, lat_max = lat_min - lat_pad, lat_max + lat_pad
    elif bounds is None:
        lon_pad, lat_pad = max(np.ptp(lon) * 0.03, 0.005), max(np.ptp(lat) * 0.03, 0.005)
        lon_min, lon_max = lon_min - lon_pad, lon_max + lon_pad
        lat_min, lat_max = lat_min - lat_pad, lat_max + lat_pad
    geo_aspect = 1 / np.cos(np.deg2rad(float(np.nanmean(lat))))
    lon_center, lat_center = 0.5 * (lon_min + lon_max), 0.5 * (lat_min + lat_max)
    lon_span, lat_span = lon_max - lon_min, lat_max - lat_min
    if lat_span * geo_aspect < lon_span:
        lat_span = lon_span / geo_aspect
    else:
        lon_span = lat_span * geo_aspect
    return (lon_center - lon_span / 2, lon_center + lon_span / 2, lat_center - lat_span / 2, lat_center + lat_span / 2), geo_aspect

def _auto_region(lon, lat, selected, anchor, radius_km):
    distance = _haversine(lon[anchor], lat[anchor], lon, lat)
    core = selected & (distance <= radius_km)
    if core.sum() < 20:
        core = selected.copy()
    core_lon, core_lat = lon[core], lat[core]
    lon_min, lon_max = np.nanquantile(core_lon, [0.01, 0.99])
    lat_min, lat_max = np.nanquantile(core_lat, [0.01, 0.99])
    lon_min, lon_max = min(lon_min, lon[anchor]), max(lon_max, lon[anchor])
    lat_min, lat_max = min(lat_min, lat[anchor]), max(lat_max, lat[anchor])
    lon_pad = max((lon_max - lon_min) * 0.10, 0.01)
    lat_pad = max((lat_max - lat_min) * 0.10, 0.01)
    return (lon_min - lon_pad, lon_max + lon_pad, lat_min - lat_pad, lat_max + lat_pad), core

def _summarize_source_parameters(parameter_path, n):
    """Pool parameters across later windows for each source, one array at a time."""
    medians = {}
    intervals = {}
    expected_shape = None
    with np.load(parameter_path) as parameters:
        for key, spec in PARAM_SPECS.items():
            values = np.asarray(parameters[f"{key}_real"], float)
            if values.ndim != 2 or values.shape[0] != n or values.shape[1] < 1:
                raise ValueError(f"{parameter_path}: {key}_real has shape {values.shape}; expected {n} test rows")
            if expected_shape is None:
                expected_shape = values.shape
                length = values.shape[1]
                counts = np.minimum(length, n - 1 - np.arange(n))
                all_gaps = np.arange(1, length + 1)
            elif values.shape != expected_shape:
                raise ValueError(f"{parameter_path}: {key}_real has shape {values.shape}; expected {expected_shape}")
            median = np.full(n, np.nan)
            iqr = np.full((2, n), np.nan)
            for source, count in enumerate(counts[:-1]):
                gaps = all_gaps[:count]
                # Oldest-to-newest history: source s is at column L-gap for target s+gap.
                sample = values[source + gaps, length - gaps]
                if spec["transform"] == "log10":
                    sample = np.log10(np.clip(sample, np.finfo(float).tiny, None))
                iqr[:, source] = np.nanquantile(sample, [0.25, 0.75])
                median[source] = np.nanmedian(sample)
            medians[key], intervals[key] = median, iqr
            del values
    return medians, intervals, counts

def _load_context(name):
    cfg = CATALOGS[name]
    catalog = pd.read_csv(cfg["catalog"])
    catalog["time"] = pd.to_datetime(catalog["time"], format="mixed")
    catalog["magnitude"] = pd.to_numeric(catalog["magnitude"], errors="coerce")
    catalog = catalog[catalog["magnitude"] >= cfg["mc"]].sort_values("time").reset_index(drop=True)
    test = catalog[(catalog.time >= pd.Timestamp(cfg["start"])) & (catalog.time < pd.Timestamp(cfg["end"]))].reset_index(drop=True)
    etas = pd.read_csv(cfg["etas"])
    etas["time"] = pd.to_datetime(etas["time"], format="mixed")
    etas = etas[(etas.time >= pd.Timestamp(cfg["start"])) & (etas.time < pd.Timestamp(cfg["end"]))].sort_values("time").reset_index(drop=True)
    score_file = cfg["score_file"]
    with np.load(NEXT_EVENT_ARCHIVE / "loglikelihood" / RESULT_SET / score_file) as scores:
        seis_tll = np.asarray(scores["tll_all_scaled"], float)
    n = len(test)
    if len(etas) != n or seis_tll.shape != (n,):
        raise ValueError(
            f"{name}: mismatched test counts (catalog={n}, ETAS={len(etas)}, Seis-DeepSTPP={seis_tll.shape})"
        )
    if not np.array_equal(test.time.to_numpy(), etas.time.to_numpy()):
        raise ValueError(f"{name}: catalog and ETAS test-event times are not aligned")
    temporal_ig = seis_tll - etas["TLL"].to_numpy(float)
    lon_col, lat_col = ("longitude" if "longitude" in test else "lon"), ("latitude" if "latitude" in test else "lat")
    lon, lat, mag = test[lon_col].to_numpy(float), test[lat_col].to_numpy(float), test.magnitude.to_numpy(float)
    parameters, parameter_iqr, source_counts = _summarize_source_parameters(NEXT_EVENT_ARCHIVE / "params" / RESULT_SET / score_file, n)
    print(f"Source occurrences per event: {source_counts.min()}--{source_counts.max()}; "
          f"{np.count_nonzero(source_counts == 0)} event(s) without subsequent histories")
    window = cfg.get("window")
    if window is None:
        selected = np.ones(n, dtype=bool)
    else:
        start, end = map(int, window)
        if not (0 <= start <= end < n):
            raise IndexError(f"{name}: sequence window {window} is outside {n} test events")
        selected = (np.arange(n) >= start) & (np.arange(n) <= end)
        if cfg.get("selection_center") is not None:
            center_lon, center_lat = cfg["selection_center"]
            selected &= _haversine(center_lon, center_lat, lon, lat) <= cfg["selection_radius_km"]
    mainshocks = [int(index) for index in cfg["mainshocks"] if 0 <= int(index) < n]
    if mainshocks:
        anchor = max(mainshocks, key=lambda index: mag[index])
    elif window is not None:
        selected_indices = np.flatnonzero(selected)
        anchor = int(selected_indices[np.nanargmax(mag[selected_indices])])
    else:
        anchor = int(np.nanargmax(mag))
        mainshocks = [anchor]
    return {
        "name": name, "cfg": cfg, "index": np.arange(n), "lon": lon, "lat": lat,
        "mag": mag, "tll": temporal_ig, "params": parameters, "param_iqr": parameter_iqr,
        "selected": selected, "mainshocks": mainshocks, "anchor": anchor,
    }

def _add_faults(ax, data):
    for segment in data["faults"]:
        ax.plot(segment[:, 0], segment[:, 1], color=FAULT, linewidth=0.27, alpha=0.56, zorder=1)

def _add_study_boundary(ax, data):
    boundary = data["boundary"]
    if len(boundary) > 1:
        ax.plot(boundary[:, 0], boundary[:, 1], color=BOUNDARY, linewidth=0.68, alpha=0.82, solid_capstyle="round", solid_joinstyle="round", zorder=1.8)

def _set_map(ax, data, show_xlabel, show_ylabel):
    lon_min, lon_max, lat_min, lat_max = data["map_limits"]
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(data["geo_aspect"])
    ax.set_box_aspect(1)
    ax.set_xlabel("Longitude" if show_xlabel else "")
    ax.set_ylabel("Latitude" if show_ylabel else "")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)
    if not show_ylabel:
        ax.tick_params(axis="y", labelleft=False)
    _clean(ax, "both")

def _add_roi(ax, data, add_legend=False):
    if data["roi"] is None:
        return
    lon_min, lon_max, lat_min, lat_max = data["roi"]
    width, height = lon_max - lon_min, lat_max - lat_min
    expansion = data["cfg"].get("roi_display_expansion", REGION_DISPLAY_EXPANSION)
    lon_min -= width * expansion
    lat_min -= height * expansion
    width *= 1 + 2 * expansion
    height *= 1 + 2 * expansion
    window_color, roi_color = _window_colors(data["cfg"].get("window_kind", "sequence"))
    ax.add_patch(Rectangle((lon_min, lat_min), width, height, facecolor=window_color, edgecolor="none", alpha=0.055, zorder=6))
    ax.add_patch(Rectangle((lon_min, lat_min), width, height, fill=False, edgecolor=roi_color, linewidth=0.72, linestyle=(0, (4, 2)), zorder=7))
    if add_legend:
        handle = Patch(facecolor=window_color, edgecolor=roi_color, linewidth=0.72, linestyle=(0, (4, 2)), alpha=0.28, label="Highlighted sequence region")
        ax.legend(handles=[handle], loc="upper left", frameon=False, handlelength=1.45, borderaxespad=0.30)

def _colorbar(figure, ax, scatter, label):
    cax = ax.inset_axes([1.015, 0.07, 0.025, 0.86])
    colorbar = figure.colorbar(scatter, cax=cax)
    norm = scatter.norm
    if isinstance(norm, TwoSlopeNorm):
        ticks = np.unique(np.asarray([norm.vmin, norm.vcenter, norm.vmax], float))
        colorbar.set_ticks(ticks)
        magnitude = float(np.nanmax(np.abs(ticks)))
        if 0 < magnitude < 1e-3 or magnitude >= 1e4:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))
        else:
            steps = np.diff(ticks)
            min_step = float(np.nanmin(steps[steps > 0])) if np.any(steps > 0) else 1.0
            decimals = int(np.clip(np.ceil(-np.log10(min_step)) + 1, 0, 5))
            formatter = FormatStrFormatter(f"%.{decimals}f")
        colorbar.formatter = formatter
        colorbar.update_ticks()
    colorbar.set_label(label, labelpad=1.0)
    colorbar.outline.set_linewidth(0.35)
    colorbar.ax.tick_params(length=1.7, width=0.4, pad=1.0)

def _draw_temporal_gain(fig, container, data):
    inner = container.subgridspec(2, 1, height_ratios=[4.0, 1.15], hspace=0.05)
    ax = fig.add_subplot(inner[0, 0])
    ax_mag = fig.add_subplot(inner[1, 0], sharex=ax)
    values, index = data["tll"], data["index"]
    norm = _gain_norm(values)
    ax.scatter(index, values, c=values, s=1.6, cmap=CMAP, norm=norm, alpha=0.60, linewidths=0, rasterized=True, zorder=2)
    ax.axhline(0, color="#969696", linestyle=(0, (3, 2)), linewidth=0.60)
    cumulative = ax.twinx()
    cumulative.plot(index, np.nancumsum(values), color=CUMULATIVE, linewidth=0.85)
    cumulative.set_ylabel(r"Cumulative $\Delta$TLL", color=CUMULATIVE, labelpad=1.5)
    cumulative.tick_params(axis="y", colors=CUMULATIVE, pad=1.2)
    cumulative.spines["top"].set_visible(False)
    cumulative.spines["right"].set_color(CUMULATIVE)
    display_windows = _display_windows(data["cfg"])
    for start, end, label, kind in display_windows:
        window_color, label_color = _window_colors(kind)
        for axis in (ax, ax_mag):
            axis.axvspan(start, end, color=window_color, alpha=0.13, linewidth=0, zorder=0)
        if label:
            label_x, label_y = data["cfg"].get("window_label_positions", {}).get(label, ((start + end) / 2, 0.95))
            ax.text(label_x, label_y, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.2, color=label_color)
    for event_index in data["mainshocks"]:
        ax.axvline(event_index, color="#555555", linestyle=(0, (2, 2)), linewidth=0.50)
        ax_mag.axvline(event_index, color="#555555", linestyle=(0, (2, 2)), linewidth=0.50)
    ax.set_ylabel(r"$\Delta$TLL")
    ax.tick_params(axis="x", labelbottom=False)
    _clean(ax)
    magnitude_order = np.argsort(data["mag"])
    ax_mag.scatter(index[magnitude_order], data["mag"][magnitude_order], c=values[magnitude_order], s=data["mag_sizes"][magnitude_order], cmap=CMAP, norm=norm, alpha=0.82 if data["name"] != "WHITE" else 0.55, linewidths=0, rasterized=True)
    ax_mag.set_ylabel("Magnitude", labelpad=2.0)
    ax_mag.set_xlabel("Event index")
    _set_event_index_ticks(ax_mag, data["name"], nbins=5)
    _clean(ax_mag)
    _panel(ax, "a", x=-0.05)

def _etas_reference_values(parameter_path):
    """Express the fitted ETAS parameters on the panel's plotting scales."""
    params = json.loads(parameter_path.read_text(encoding="utf-8"))["final_parameters"]
    # Seis-DeepSTPP uses normalized kernels; ETAS K0 multiplies unnormalized kernels.
    time_mass = etas_time_integral(10 ** params["log10_c"], params["omega"], 10 ** params["log10_tau"])
    space_mass = etas_space_integral_base(10 ** params["log10_d"], params["rho"])
    return {
        "k": params["log10_k0"] + np.log10(time_mass * space_mass),
        "alpha": params["a"] - params["rho"] * params["gamma"],
        "c": params["log10_c"],
        "omega": params["omega"],
        "d": params["log10_d"],
        "gamma": params["gamma"],
        "rho": params["rho"],
    }

def _draw_parameter_traces(fig, container, data, rolling_window):
    inner = container.subgridspec(4, 2, hspace=0.08, wspace=0.42)
    display_windows = _display_windows(data["cfg"])
    label_corners = data["cfg"].get("etas_label_corners", {})
    etas_values = _etas_reference_values(data["cfg"]["etas"].with_name("parameters_0.json")) if label_corners else {}
    column_axes = [[], []]
    for column, keys in enumerate((TEMPORAL_KEYS, SPATIAL_KEYS)):
        for row, key in enumerate(keys):
            ax = fig.add_subplot(inner[row, column], sharex=column_axes[column][0] if column_axes[column] else None)
            values = data["params"][key]
            q25, q75 = data["param_iqr"][key]
            ax.scatter(data["index"], values, s=0.65, color=TEMPORAL, alpha=0.12, linewidths=0, rasterized=True)
            ax.fill_between(data["index"], _rolling(q25, rolling_window), _rolling(q75, rolling_window), color=TEMPORAL, alpha=0.15, linewidth=0)
            ax.plot(data["index"], _rolling(values, rolling_window), color=TEMPORAL, linewidth=0.82)
            for start, end, _, kind in display_windows:
                window_color, _ = _window_colors(kind)
                ax.axvspan(start, end, color=window_color, alpha=0.13, linewidth=0)
            for event_index in data["mainshocks"]:
                ax.axvline(event_index, color="#555555", linestyle=(0, (2, 2)), linewidth=0.45)
            ax.set_ylabel(PARAM_SPECS[key]["label"], labelpad=2.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            y_formatter = ScalarFormatter(useMathText=True)
            y_formatter.set_powerlimits((-3, 3))
            y_formatter.set_useOffset(False)
            ax.yaxis.set_major_formatter(y_formatter)
            ax.yaxis.get_offset_text().set_visible(False)
            finite_values = np.asarray(values, float)
            finite_values = finite_values[np.isfinite(finite_values)]
            magnitude_order = int(np.floor(np.log10(np.nanmax(np.abs(finite_values))))) if finite_values.size and np.nanmax(np.abs(finite_values)) > 0 else 0
            if magnitude_order <= -3 or magnitude_order >= 3:
                ax.text(0.02, 0.86, rf"$\times10^{{{magnitude_order}}}$", transform=ax.transAxes, ha="left", va="top", fontsize=mpl.rcParams["ytick.labelsize"], color="black")
            if key in label_corners:
                ha, va = label_corners[key]
                value = ScalarFormatter.fix_minus(f"{etas_values[key]:.3f}")
                ax.text(0.04 if ha == "left" else 0.96, 0.10 if va == "bottom" else 0.90,
                        f"ETAS: {value}", transform=ax.transAxes, ha=ha, va=va,
                        fontsize=6.2, color=ETAS_LABEL_COLOR)
            _clean(ax)
            is_last = row == len(keys) - 1
            if not is_last:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("Event index")
                _set_event_index_ticks(ax, data["name"], nbins=3)
            column_axes[column].append(ax)
    legend_ax = fig.add_subplot(inner[3, 1])
    legend_ax.axis("off")
    line_handle, = legend_ax.plot([], [], color=TEMPORAL, linewidth=0.82, label="Rolling median")
    band_handle = Patch(facecolor=TEMPORAL, edgecolor="none", alpha=0.15, label="Source-context IQR")
    legend_ax.legend(handles=[line_handle, band_handle], frameon=False, loc="lower center", ncol=2, handlelength=1.4, columnspacing=0.8, borderaxespad=0.0)
    _panel(column_axes[0][0], "b", y=1.34)

def _draw_bridge(fig, ax, data):
    _add_faults(ax, data)
    _add_study_boundary(ax, data)
    ax.scatter(data["lon"], data["lat"], s=0.45, color=BACKGROUND, alpha=0.10, linewidths=0, rasterized=True, zorder=1.5)
    selected = data["selected"]
    scatter = ax.scatter(data["lon"][selected], data["lat"][selected], c=data["tll"][selected], s=data["mag_sizes"][selected], cmap=CMAP, norm=_gain_norm(data["tll"][selected]), alpha=0.76, linewidths=0, rasterized=True, zorder=3)
    _set_map(ax, data, False, True)
    _add_roi(ax, data, add_legend=True)
    if data["cfg"].get("sequence_label"):
        anchor = data["anchor"]
        ax.annotate(data["cfg"]["sequence_label"], (data["lon"][anchor], data["lat"][anchor]), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=6.2, color="#302E2C", clip_on=True, zorder=9)
    _colorbar(fig, ax, scatter, r"$\Delta$TLL")
    _panel(ax, "c")

def _draw_parameter_map(fig, ax, data, key, panel, show_xlabel, show_ylabel):
    _add_faults(ax, data)
    _add_study_boundary(ax, data)
    values = data["params"][key]
    scatter = ax.scatter(data["lon"], data["lat"], c=values, s=1.15, cmap=CMAP, norm=_parameter_norm(values), alpha=0.56, linewidths=0, rasterized=True, zorder=2)
    _set_map(ax, data, show_xlabel, show_ylabel)
    _add_roi(ax, data)
    _colorbar(fig, ax, scatter, PARAM_SPECS[key]["label"])
    _panel(ax, panel)

def _draw_figure(data, rolling_window):
    fig = plt.figure(figsize=(240 / 25.4, 178 / 25.4), constrained_layout=False, dpi=600)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.82, 1.18], hspace=0.24)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.38)
    bottom = outer[1].subgridspec(2, 4, hspace=0.20, wspace=0.30)
    fig.subplots_adjust(left=0.070, right=0.968, top=0.975, bottom=0.060)

    _draw_temporal_gain(fig, top[0, 0], data)
    _draw_parameter_traces(fig, top[0, 1], data, rolling_window)
    ax_bridge = fig.add_subplot(bottom[0, 0])
    _draw_bridge(fig, ax_bridge, data)
    parameter_map_layout = [("k", "d", 0, 1), ("alpha", "e", 0, 2), ("c", "f", 0, 3), ("omega", "g", 1, 0), ("d", "h", 1, 1), ("gamma", "i", 1, 2), ("rho", "j", 1, 3)]
    for key, panel, row, column in parameter_map_layout:
        _draw_parameter_map(fig, fig.add_subplot(bottom[row, column]), data, key, panel, row == 1, column == 0)
    return fig

def plot_source_event_parameters(catalog, filename, *, rolling_window=DEFAULT_ROLLING_WINDOW):
    """Generate one catalog's figure; use rolling_window=1 to display raw summaries."""
    if rolling_window < 1:
        raise ValueError("rolling_window must be at least 1")
    data = _load_context(catalog)
    data["boundary"] = _load_boundary(catalog)
    data["map_limits"], data["geo_aspect"] = _square_limits(
        data["cfg"], data["lon"], data["lat"], data["boundary"],
    )
    data["faults"] = _load_faults(data["map_limits"])
    print(f"{catalog}: {len(data['index']):,} aligned test events")
    if data["cfg"].get("window") is None:
        data["roi"] = None
        print(f"No sequence window: marking the largest test event at index {data['anchor']:,}")
    else:
        data["roi"], core = _auto_region(
            data["lon"], data["lat"], data["selected"], data["anchor"], REGION_RADIUS_KM[catalog],
        )
        print(f"Selected sequence: {data['selected'].sum():,} events; core region: {core.sum():,} events")
        print(f"Core-region bounds: {tuple(round(value, 4) for value in data['roi'])}")
    data["mag_sizes"] = _magnitude_sizes(catalog, data["mag"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        fig = _draw_figure(data, rolling_window)
        try:
            fig.savefig(path, dpi=600, bbox_inches="tight")
            fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        finally:
            plt.close(fig)
    return path
