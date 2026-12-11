"""Reproduce the regional spatial information-gain analysis in Figures S3-S5.

Use archived test scores to identify grid cells where either model performs
better. Compare the recent seismicity density and distance to representative
points for the selected events. The three figures differ only in the
within-cell majority threshold set in the notebook.
"""

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from omegaconf import OmegaConf
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from shapely.geometry import box

from Datasets.catalog_utils import azimuthal_equidistant_inverse, new_azimuthal_equidistant_projection
from SeisDeepSTPP_next_event.utils import create_dataset
from .figure3 import CATALOGS, FAULT_PATH, OUTPUT_DIR, PROJECT_ROOT, iter_lines

NEXT_EVENT_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_event"
MORANDI = {"neg": "#6F94B8", "pos": "#C97F75", "zero": "#8A8A8A", "grid": "#D8D2CA", "text": "#222222"}

# -------------------------- User-facing settings --------------------------
summary_catalogs = ["ComCat", "SCEDC", "SanJac", "SaltonSea", "WHITE"]
summary_radius_km = 30.0
summary_lookback_days = 30.0
summary_ghost_k = 50
spatial_grid_size = 50
underperform_quantile = 1
outperform_quantile = 0

under_color = MORANDI["neg"]
out_color = MORANDI["pos"]
other_color = "#8A837C"
all_event_color = "#C9C3BB"
fault_color = "#B8B2AA"

MODEL_CONFIGS = {
    "ComCat": "configs/ghost_use/ComCat_M25_1000_1554_power_power_kdedeep_mag2.yaml",
    "SCEDC": "configs/ghost_use/SCEDC_M25_1000_1554_power_power_kdedeep_mag2.yaml",
    "SanJac": "configs/ghost_use/SanJac_M10_500_1554_power_power_kdedeep_mag2.yaml",
    "SaltonSea": "configs/ghost_use/SaltonSea_M10_500_1554_power_power_kdedeep_mag2.yaml",
    "WHITE": "configs/ghost_use/White_M06_1000_1554_power_power_kdedeep_mag2.yaml",
}
REPRODUCE_CHECKPOINT_DIR = NEXT_EVENT_DIR / "results_for_reproduction/checkpoints/ghost_trigger_t_m_s_new_reproduce"

FAULT_STYLE = {"color": fault_color, "linewidth": 0.35, "alpha": 0.75, "zorder": 1}

def load_projection_catalog(path, Mcut):
    """Load the full catalog from the current dataset directory for projection-center fitting."""
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(by="time").reset_index(drop=True)
    df = df[df["magnitude"] >= Mcut].reset_index(drop=True)
    return df[["time", "x", "y", "longitude", "latitude"]].copy()

def infer_projection_center(catalog_df):
    """Infer the projection center so inverse conversion matches the preprocessing geometry."""
    lat = catalog_df["latitude"].to_numpy(dtype=np.float64)
    lon = catalog_df["longitude"].to_numpy(dtype=np.float64)
    x_true = catalog_df["x"].to_numpy(dtype=np.float64)
    y_true = catalog_df["y"].to_numpy(dtype=np.float64)

    def objective(center):
        lat0, lon0 = center
        x_pred, y_pred = new_azimuthal_equidistant_projection(lat, lon, lat0, lon0)
        return np.mean((x_pred - x_true) ** 2 + (y_pred - y_true) ** 2)

    initial_center = np.array([np.median(lat), np.median(lon)], dtype=np.float64)
    result = minimize(
        objective,
        x0=initial_center,
        method="L-BFGS-B",
        bounds=[(-89.999, 89.999), (-179.999, 179.999)],
    )
    if not result.success:
        raise RuntimeError(f"Failed to infer projection center: {result.message}")
    return float(result.x[0]), float(result.x[1])

def convert_physical_points_to_geographic(xy_physical, projection_center):
    """Convert projected x/y points to longitude/latitude with the inverse projection."""
    lat0, lon0 = projection_center
    xy_physical = np.asarray(xy_physical, dtype=np.float64)
    lat, lon = azimuthal_equidistant_inverse(xy_physical[:, 0], xy_physical[:, 1], lat0, lon0)
    return np.stack([lon, lat], axis=-1).astype(np.float32)

def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.deg2rad, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def compute_local_density_for_events(event_df, history_df, radius_km=30.0, lookback_days=30.0):
    history_df = history_df.dropna(subset=["time_dt", "longitude", "latitude"]).sort_values("time_dt").reset_index(drop=True)
    event_df = event_df.sort_values("time_dt").reset_index(drop=True)
    hist_time = history_df["time_dt"].to_numpy(dtype="datetime64[ns]")
    hist_lon = history_df["longitude"].to_numpy(dtype=float)
    hist_lat = history_df["latitude"].to_numpy(dtype=float)
    target_time = event_df["time_dt"].to_numpy(dtype="datetime64[ns]")
    lookback_ns = np.timedelta64(int(lookback_days * 24 * 3600), "s")
    event_count = np.zeros(len(event_df), dtype=int)
    for i, row in event_df.iterrows():
        t_i = target_time[i]
        start = np.searchsorted(hist_time, t_i - lookback_ns, side="left")
        end = np.searchsorted(hist_time, t_i, side="left")
        if end > start:
            distances = haversine_km(row["longitude"], row["latitude"], hist_lon[start:end], hist_lat[start:end])
            event_count[i] = int(np.sum(distances <= radius_km))
    space_time_volume = np.pi * radius_km ** 2 * lookback_days
    event_df["local_event_count"] = event_count
    event_df["local_density"] = np.maximum(event_count, 1) / space_time_volume
    return event_df


def load_full_catalog_with_density(cat):
    cfg = CATALOGS[cat]
    catalog_path, etas_path, deep_path = cfg["catalog"], cfg["etas"], cfg["seis"]
    test_start, test_end = (f"{cfg[key]} 00:00:00" for key in ("start", "end"))
    Mcut = float(cfg["mcut"])

    full_catalog = pd.read_csv(catalog_path)
    full_catalog["time_dt"] = pd.to_datetime(full_catalog["time"])
    full_catalog["magnitude"] = pd.to_numeric(full_catalog["magnitude"], errors="coerce")
    history_catalog = full_catalog[full_catalog["magnitude"] >= Mcut].copy()

    event_df = full_catalog[(full_catalog["time"] >= test_start) & (full_catalog["time"] < test_end) & (full_catalog["magnitude"] >= Mcut)].copy()
    event_df = event_df.sort_values("time_dt").reset_index(drop=True)
    event_df["event_index"] = np.arange(len(event_df))

    data_etas = pd.read_csv(etas_path)
    if "time" in data_etas.columns:
        data_etas = data_etas[(data_etas["time"] >= test_start) & (data_etas["time"] < test_end)].sort_values("time").reset_index(drop=True)
    else:
        data_etas = data_etas.tail(len(event_df)).reset_index(drop=True)

    data_deepstpp = np.load(deep_path)
    event_df["sll"] = data_deepstpp["sll_all_scaled"].astype(np.float32)[:len(event_df)]
    event_df["tll"] = data_deepstpp["tll_all_scaled"].astype(np.float32)[:len(event_df)]
    event_df["sll_etas"] = data_etas["SLL"].to_numpy()[-len(event_df):]
    event_df["tll_etas"] = data_etas["TLL"].to_numpy()[-len(event_df):]
    event_df["sll_diff"] = event_df["sll"] - event_df["sll_etas"]
    event_df["tll_diff"] = event_df["tll"] - event_df["tll_etas"]
    event_df = compute_local_density_for_events(event_df, history_catalog, summary_radius_km, summary_lookback_days)
    keep_cols = ["event_index", "time", "time_dt", "longitude", "latitude", "magnitude", "sll_diff", "tll_diff", "local_event_count", "local_density"]
    return event_df[keep_cols].copy()


def select_regional_events(event_df, neg_fraction_threshold, pos_fraction_threshold):
    df = event_df.dropna(subset=["longitude", "latitude", "magnitude", "sll_diff", "local_density"]).copy()
    lon_edges = np.linspace(df["longitude"].min(), df["longitude"].max(), spatial_grid_size + 1)
    lat_edges = np.linspace(df["latitude"].min(), df["latitude"].max(), spatial_grid_size + 1)
    df["lon_bin"] = pd.cut(df["longitude"], lon_edges, labels=False, include_lowest=True)
    df["lat_bin"] = pd.cut(df["latitude"], lat_edges, labels=False, include_lowest=True)
    df = df.dropna(subset=["lon_bin", "lat_bin"]).copy()
    df["lon_bin"] = df["lon_bin"].astype(int)
    df["lat_bin"] = df["lat_bin"].astype(int)

    grid_stats = df.groupby(["lon_bin", "lat_bin"]).agg(
        n_events=("sll_diff", "size"),
        mean_delta_sll=("sll_diff", "mean"),
        frac_negative=("sll_diff", lambda x: np.mean(np.asarray(x) < 0)),
        frac_positive=("sll_diff", lambda x: np.mean(np.asarray(x) > 0)),
    ).reset_index()
    min_events_per_cell = max(12, int(0.002 * len(df)))
    populated = grid_stats[grid_stats["n_events"] >= min_events_per_cell].copy()

    under_threshold = populated["mean_delta_sll"].quantile(underperform_quantile)
    under_cells = grid_stats[(grid_stats["n_events"] >= min_events_per_cell) & (grid_stats["frac_negative"] >= neg_fraction_threshold) & (grid_stats["mean_delta_sll"] <= under_threshold) & (grid_stats["mean_delta_sll"] < 0)].copy()
    out_threshold = populated["mean_delta_sll"].quantile(outperform_quantile)
    out_cells = grid_stats[(grid_stats["n_events"] >= min_events_per_cell) & (grid_stats["frac_positive"] >= pos_fraction_threshold) & (grid_stats["mean_delta_sll"] >= out_threshold) & (grid_stats["mean_delta_sll"] > 0)].copy()

    for cells in [under_cells, out_cells]:
        cells["lon_min"] = lon_edges[cells["lon_bin"].to_numpy()]
        cells["lon_max"] = lon_edges[cells["lon_bin"].to_numpy() + 1]
        cells["lat_min"] = lat_edges[cells["lat_bin"].to_numpy()]
        cells["lat_max"] = lat_edges[cells["lat_bin"].to_numpy() + 1]

    under_keys = set(zip(under_cells["lon_bin"], under_cells["lat_bin"]))
    out_keys = set(zip(out_cells["lon_bin"], out_cells["lat_bin"]))
    under_region_mask = np.array([key in under_keys for key in zip(df["lon_bin"], df["lat_bin"])], dtype=bool)
    out_region_mask = np.array([key in out_keys for key in zip(df["lon_bin"], df["lat_bin"])], dtype=bool)
    under = df[under_region_mask & (df["sll_diff"].to_numpy() < 0)].copy()
    out = df[out_region_mask & (df["sll_diff"].to_numpy() > 0)].copy()
    return under, out, under_cells, out_cells


def load_ghost_points(cat):
    model_config_path = NEXT_EVENT_DIR / MODEL_CONFIGS[cat]
    model_cfg = OmegaConf.load(model_config_path)
    ckpt_path = REPRODUCE_CHECKPOINT_DIR / CATALOGS[cat]["seis"].name.replace("_test.npz", "_latest_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing reproduce checkpoint for {cat}: {ckpt_path}")
    catalog_config_path = NEXT_EVENT_DIR / model_cfg.catalog.path

    datasets_for_ghost = create_dataset(
        path=str(catalog_config_path),
        Mcut=model_cfg.catalog.Mcut,
        lookback=model_cfg.data.seq_len,
        auxiliarystart=model_cfg.catalog.auxiliary_start,
        trainstart=model_cfg.catalog.train_nll_start,
        valstart=model_cfg.catalog.val_nll_start,
        teststart=model_cfg.catalog.test_nll_start,
        testend=model_cfg.catalog.test_nll_end,
        magnitude=model_cfg.data.magnitude,
        auxiliary=model_cfg.catalog.auxiliary,
    )
    # The training loader takes these bounds before generating sliding windows.
    # Match its float32 rounding before converting back to physical coordinates.
    train_xy = datasets_for_ghost["train"][..., 1:3]
    xy_min = train_xy.min(axis=(0, 1)).astype(np.float32).astype(float)
    xy_max = train_xy.max(axis=(0, 1)).astype(np.float32).astype(float)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    ghost_key = "ghost" if "ghost" in state else next((key for key in state if key.endswith(".ghost")), None)
    if ghost_key is None:
        raise KeyError(f"No ghost parameter found in checkpoint for {cat}.")
    ghost_norm = state[ghost_key].detach().cpu().numpy().astype(float)
    ghost_xy_physical = xy_min + (xy_max - xy_min) * ghost_norm
    projection_catalog = load_projection_catalog(str(catalog_config_path), model_cfg.catalog.Mcut)
    projection_center = infer_projection_center(projection_catalog)
    ghost_lonlat = convert_physical_points_to_geographic(ghost_xy_physical, projection_center)
    return pd.DataFrame({"longitude": ghost_lonlat[:, 0], "latitude": ghost_lonlat[:, 1]})


def add_latent_distance(all_events, under, out, ghost):
    k = min(summary_ghost_k, len(ghost))
    distance_col = f"mean_{k}_nearest_ghost_km"
    mean_lat = np.nanmean(all_events["latitude"])
    km_per_lon = 111.32 * np.cos(np.deg2rad(mean_lat))
    km_per_lat = 110.57
    ghost_xy = np.column_stack([ghost["longitude"].to_numpy() * km_per_lon, ghost["latitude"].to_numpy() * km_per_lat])
    tree = cKDTree(ghost_xy)

    def apply(df):
        event_xy = np.column_stack([df["longitude"].to_numpy() * km_per_lon, df["latitude"].to_numpy() * km_per_lat])
        dist, _ = tree.query(event_xy, k=k)
        dist = np.atleast_2d(dist)
        if dist.shape[0] != len(df):
            dist = dist.T
        out_df = df.copy()
        out_df[distance_col] = np.mean(dist, axis=1)
        return out_df

    return apply(all_events), apply(under), apply(out), distance_col


def _catalog_region_box(catalog, pad_fraction=0.03):
    lon_min, lon_max = float(catalog["longitude"].min()), float(catalog["longitude"].max())
    lat_min, lat_max = float(catalog["latitude"].min()), float(catalog["latitude"].max())
    lon_pad, lat_pad = (lon_max - lon_min) * pad_fraction, (lat_max - lat_min) * pad_fraction
    return box(lon_min - lon_pad, lat_min - lat_pad, lon_max + lon_pad, lat_max + lat_pad)


def load_fault_segments_by_catalog(cat, catalog, pad_fraction=0.03):
    path = FAULT_PATH
    region_box = _catalog_region_box(catalog, pad_fraction=pad_fraction)
    gdf = gpd.read_file(path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    segments = []
    for geom in gdf.geometry:
        clipped = geom.intersection(region_box)
        segments.extend([np.asarray(line.coords, dtype=float) for line in iter_lines(clipped) if len(line.coords) >= 2])
    return segments


def plot_fault_segments(ax, segments):
    for seg in segments:
        ax.plot(seg[:, 0], seg[:, 1], **FAULT_STYLE)


def ecdf(ax, values, color, label, lw=1.0):
    values = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    if len(values) == 0:
        return
    y = np.arange(1, len(values) + 1) / len(values)
    ax.step(values, y, where="post", color=color, linewidth=lw, alpha=0.95, label=label)


# -------------------------- Plot helpers --------------------------
def draw_spatial_panel(ax, cat, all_events, under, out, under_cells, out_cells):
    ax.scatter(all_events["longitude"], all_events["latitude"], s=0.18, color=all_event_color, alpha=0.18, linewidths=0, rasterized=True, label="Other events", zorder=1)
    try:
        plot_fault_segments(ax, load_fault_segments_by_catalog(cat, all_events))
    except Exception:
        pass

    for _, cell in under_cells.iterrows():
        ax.add_patch(Rectangle((cell["lon_min"], cell["lat_min"]), cell["lon_max"] - cell["lon_min"], cell["lat_max"] - cell["lat_min"], facecolor=under_color, edgecolor=under_color, alpha=0.20, linewidth=0.45, zorder=2))
    for _, cell in out_cells.iterrows():
        ax.add_patch(Rectangle((cell["lon_min"], cell["lat_min"]), cell["lon_max"] - cell["lon_min"], cell["lat_max"] - cell["lat_min"], facecolor=out_color, edgecolor=out_color, alpha=0.20, linewidth=0.45, zorder=2))

    ax.scatter(under["longitude"], under["latitude"], s=1.6, color=under_color, alpha=0.62, linewidths=0, rasterized=True, label=r"ETAS-dominant", zorder=3)
    ax.scatter(out["longitude"], out["latitude"], s=1.6, color=out_color, alpha=0.62, linewidths=0, rasterized=True, label=r"Seis-DeepSTPP*-dominant", zorder=3)
    lon_pad = (all_events["longitude"].max() - all_events["longitude"].min()) * 0.03
    lat_pad = (all_events["latitude"].max() - all_events["latitude"].min()) * 0.03
    ax.set_xlim(all_events["longitude"].min() - lon_pad, all_events["longitude"].max() + lon_pad)
    ax.set_ylim(all_events["latitude"].min() - lat_pad, all_events["latitude"].max() + lat_pad)
    ax.set_ylabel("Latitude")
    ax.grid(color=MORANDI["grid"], linewidth=0.30, alpha=0.70)
    ax.spines[["top", "right"]].set_visible(False)


def draw_density_cdf(ax, other, under, out):
    ecdf(ax, other["local_density"], other_color, "Other events", lw=0.95)
    ecdf(ax, under["local_density"], under_color, r"ETAS-dominant", lw=1.10)
    ecdf(ax, out["local_density"], out_color, r"Seis-DeepSTPP*-dominant", lw=1.10)
    ax.set_xscale("log")
    ax.set_ylabel("Cumulative probability")
    ax.grid(color=MORANDI["grid"], linewidth=0.30, alpha=0.70)
    ax.spines[["top", "right"]].set_visible(False)


def draw_latent_scatter(ax, other, under, out, distance_col):
    ax.scatter(other[distance_col], other["sll_diff"], s=1.2, color=all_event_color, alpha=0.18, linewidths=0, rasterized=True, label="Other events")
    ax.scatter(under[distance_col], under["sll_diff"], s=5, color=under_color, alpha=0.58, linewidths=0, rasterized=True, label=r"ETAS-dominant")
    ax.scatter(out[distance_col], out["sll_diff"], s=5, color=out_color, alpha=0.58, linewidths=0, rasterized=True, label=r"Seis-DeepSTPP*-dominant")
    ax.axhline(0, color=MORANDI["zero"], linestyle=(0, (3, 2)), linewidth=0.65, alpha=0.85)
    ax.set_ylabel(r"$\Delta$SLL")
    ax.grid(color=MORANDI["grid"], linewidth=0.30, alpha=0.70)
    ax.spines[["top", "right"]].set_visible(False)

def prepare_spatial_data(catalog_names, neg_fraction_threshold, pos_fraction_threshold):
    prepared = {}
    for cat in catalog_names:
        print(f"Preparing spatial diagnostic data for {cat}...")
        all_events = load_full_catalog_with_density(cat)
        n_zero = int((all_events["local_event_count"] == 0).sum())
        print(f"  zero-density events: {n_zero}/{len(all_events)} ({n_zero / len(all_events):.2%})")
        under, out, under_cells, out_cells = select_regional_events(all_events, neg_fraction_threshold, pos_fraction_threshold)
        representative_points = load_ghost_points(cat)
        all_events, under, out, distance_col = add_latent_distance(
            all_events, under, out, representative_points,
        )
        selected_ids = set(under["event_index"]).union(set(out["event_index"]))
        other = all_events[~all_events["event_index"].isin(selected_ids)].copy()
        prepared[cat] = {
            "all_events": all_events,
            "under": under,
            "out": out,
            "other": other,
            "under_cells": under_cells,
            "out_cells": out_cells,
            "distance_col": distance_col,
        }
    return prepared


def style_s2_map_axis(ax, events):
    ax.set_box_aspect(1)
    longitude_span = float(events["longitude"].max() - events["longitude"].min())
    if longitude_span < 2.0:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def _draw_spatial_mechanism(
    prepared,
    output_path,
    figure_size_mm=(185, 295),
    analytic_box_aspect=1.0,
):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.8,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.55,
        "axes.unicode_minus": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    width_mm, height_mm = figure_size_mm
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=300)
    grid = fig.add_gridspec(
        len(summary_catalogs), 3,
        width_ratios=[1.0, 1.0, 1.0],
        hspace=0.43,
        wspace=0.32,
    )
    panel_letters = iter("abcdefghijklmno")

    for row, cat in enumerate(summary_catalogs):
        data = prepared[cat]
        all_events = data["all_events"]
        under = data["under"]
        out = data["out"]
        other = data["other"]
        distance_col = data["distance_col"]

        ax_map = fig.add_subplot(grid[row, 0])
        ax_density = fig.add_subplot(grid[row, 1])
        ax_distance = fig.add_subplot(grid[row, 2])

        draw_spatial_panel(
            ax_map, cat, all_events, under, out,
            data["under_cells"], data["out_cells"],
        )
        draw_density_cdf(ax_density, other, under, out)
        draw_latent_scatter(ax_distance, other, under, out, distance_col)

        style_s2_map_axis(ax_map, all_events)
        ax_density.set_box_aspect(0.75)
        ax_distance.set_box_aspect(0.75)

        # Remove helper-generated legends because some labels contain the
        # ablation asterisk. Add corrected, encoding-specific legends only to
        # the first row: points for maps/scatters and lines for the CDF.
        for ax in (ax_map, ax_density, ax_distance):
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
            ax.tick_params(direction="out", pad=1.8)

        if row == 0:
            point_handles = [
                Line2D([], [], marker="o", linestyle="none", markersize=3.8,
                       markerfacecolor=all_event_color, markeredgewidth=0,
                       label="Other events"),
                Line2D([], [], marker="o", linestyle="none", markersize=3.8,
                       markerfacecolor=under_color, markeredgewidth=0,
                       label="ETAS dominant"),
                Line2D([], [], marker="o", linestyle="none", markersize=3.8,
                       markerfacecolor=out_color, markeredgewidth=0,
                       label="Seis-DeepSTPP dominant"),
            ]
            line_handles = [
                Line2D([], [], color=other_color, linewidth=1.2,
                       label="Other events"),
                Line2D([], [], color=under_color, linewidth=1.2,
                       label="ETAS dominant"),
                Line2D([], [], color=out_color, linewidth=1.2,
                       label="Seis-DeepSTPP dominant"),
            ]
            legend_kwargs = dict(
                loc="upper right", frameon=False, fontsize=5.8,
                handlelength=1.35, handletextpad=0.45, labelspacing=0.28,
                borderaxespad=0.25,
            )
            ax_map.legend(handles=point_handles, **legend_kwargs)
            distance_legend_kwargs = dict(legend_kwargs)
            distance_legend_kwargs["loc"] = "lower right"
            ax_density.legend(handles=line_handles, **distance_legend_kwargs)
            ax_distance.legend(handles=point_handles, **distance_legend_kwargs)

        for ax in (ax_map, ax_density, ax_distance):
            ax.text(
                -0.15, 1.08, next(panel_letters), transform=ax.transAxes,
                fontsize=8.2, fontweight="bold", ha="left", va="bottom",
            )

        if row < len(summary_catalogs) - 1:
            ax_map.set_xlabel("")
            ax_density.set_xlabel("")
            ax_distance.set_xlabel("")
        else:
            ax_map.set_xlabel("Longitude")
            ax_density.set_xlabel(r"Recent seismicity density (events km$^{-2}$ day$^{-1}$)")
            ax_distance.set_xlabel("Mean representative-point distance (km)")

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.052, top=0.975)
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path

def plot_spatial_mechanism(*, neg_fraction_threshold, pos_fraction_threshold, filename):
    """Reproduce a spatial mechanism figure at the requested within-cell thresholds."""
    prepared = prepare_spatial_data(summary_catalogs, neg_fraction_threshold, pos_fraction_threshold)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        return _draw_spatial_mechanism(
            prepared, OUTPUT_DIR / filename, figure_size_mm=(195, 270),
            analytic_box_aspect=0.82,
        )
