"""Reproduce Figure 5 and Supplementary Figures S12-S15.

Read the archived Seis-DeepSTPP triggering parameters and align each test
prediction window to its historical source events in the corresponding
catalog. Compare temporal rates or kernel densities, spatial densities,
and productivity to full-history ETAS (the generating ETAS for Synthetic).
Kernel summaries and observed ranges use the original deterministic sample
of up to 4,000 source-target pairs per magnitude bin and history group.
"""

import gc
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.special import exp1, gamma as gamma_func, gammaincc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
DATASETS = PROJECT_ROOT / "Datasets"
PARAMS_DIR = (
    PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/params"
    / "ghost_trigger_time_mag_new_reproduce"
)
MAX_PAIRS_PER_GROUP = 4000
PARAMETER_KEYS = ("k", "alpha", "c", "omega", "d", "gamma", "rho")


CATALOGS = {
    'Simulated': {
        'params_path': PARAMS_DIR / 'Simulated_M20_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'ETAS_simulated/data/preprocessed_catalog/ETAS_simulated.csv',
        'test_nll_start': '2000-01-01 00:00:00',
        'test_nll_end': '2020-12-31 00:00:00',
        'mc': 2.0,
        'etas_k0': 10 ** -3.10,
        'etas_a': 2.65,
        'etas_c': 10 ** -2.95,
        'etas_omega': -0.03,
        'etas_tau': 10 ** 3.99,
        'etas_d': 10 ** -0.35,
        'etas_gamma': 1.22,
        'etas_rho': 0.51,
    },
    'SCEDC': {
        'params_path': PARAMS_DIR / 'SCEDC_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'SCEDC/data/processed_catalog/SCEDC_catalog.csv',
        'test_nll_start': '2014-01-01 00:00:00',
        'test_nll_end': '2020-01-01 00:00:00',
        'mc': 2.5,
        'etas_k0': 10 ** -2.4314003073980275,
        'etas_a': 1.4677468196748802,
        'etas_c': 10 ** -2.6344091065182678,
        'etas_omega': -0.03074473436632954,
        'etas_tau': 10 ** 3.5838355372511264,
        'etas_d': 10 ** -0.4747561424532042,
        'etas_gamma': 0.729333386902197,
        'etas_rho': 0.6389944378732885,
    },
    'ComCat': {
        'params_path': PARAMS_DIR / 'ComCat_M25_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'Comcat/data/Preprocessed_catalog/ComCat_catalog.csv',
        'test_nll_start': '2014-01-01 00:00:00',
        'test_nll_end': '2020-01-17 00:00:00',
        'mc': 2.5,
        'etas_k0': 10 ** -2.6257422938690524,
        'etas_a': 1.5639500075813355,
        'etas_c': 10 ** -2.81491027778712,
        'etas_omega': -0.06227910039680977,
        'etas_tau': 10 ** 3.6970594084384,
        'etas_d': 10 ** -0.697753732941171,
        'etas_gamma': 0.9811902623071536,
        'etas_rho': 0.5786630315131269,
    },
    'Sanjac': {
        'params_path': PARAMS_DIR / 'SanJac_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'QTM/SanJac_catalog.csv',
        'test_nll_start': '2016-01-01 00:00:00',
        'test_nll_end': '2018-01-01 00:00:00',
        'mc': 1.0,
        'etas_k0': 10 ** -3.458407150074455,
        'etas_a': 1.290266450335571,
        'etas_c': 10 ** -4.401074735563737,
        'etas_omega': -0.18319344720095407,
        'etas_tau': 10 ** 3.0069189314031943,
        'etas_d': 10 ** -2.5205227359555633,
        'etas_gamma': 0.9022467116806691,
        'etas_rho': 0.4447408292718962
    },
    'SaltonSea': {
        'params_path': PARAMS_DIR / 'SaltonSea_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'QTM/SaltonSea_catalog.csv',
        'test_nll_start': '2016-01-01 00:00:00',
        'test_nll_end': '2018-01-01 00:00:00',
        'mc': 1.0,
        'etas_k0': 10 ** -3.497992040391345,
        'etas_a': 1.6055129995983868,
        'etas_c': 10 ** -2.8310654749546083,
        'etas_omega': 0.03507404183537925,
        'etas_tau': 10 ** 2.8073060059633064,
        'etas_d': 10 ** -2.354277895941216,
        'etas_gamma': 1.1936282042333806,
        'etas_rho': 0.584378624861049,
    },
    'WHITE': {
        'params_path': PARAMS_DIR / 'White_M06_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz',
        'catalog_path': DATASETS / 'WHITE/WHITE_catalog.csv',
        'test_nll_start': '2017-01-01 00:00:00',
        'test_nll_end': '2021-01-01 00:00:00',
        'mc': 0.6,
        'etas_k0': 10 ** -3.679899597349064,
        'etas_a': 1.6761951505121166,
        'etas_c': 10 ** -3.8592930731361004,
        'etas_omega': -0.190002772851954,
        'etas_tau': 10 ** 2.919921919297197,
        'etas_d': 10 ** -2.839583712879503,
        'etas_gamma': 1.719270630355627,
        'etas_rho': 0.48971673237518576,
    },
}


DT_GRID = np.logspace(-4, 4, 700)
R_GRID = np.logspace(-3, 4, 700)
POSITION_COLORS = ["#4C7695", "#C17A58", "#668273"]
POSITION_MARKERS = ["o", "s", "D"]
ETAS_COLOR = "#292929"
GRID_COLOR = "#E8E4DF"
OBSERVED_RANGE_COLOR = "#77736E"
ALL_POSITION_COLOR = "#B65A4A"

STYLE = {
    'figure.dpi': 180,
    'savefig.dpi': 180,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'font.size': 7.5,
    'axes.labelsize': 8.0,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7.0,
    'ytick.labelsize': 7.0,
    'legend.fontsize': 7.2,
    'axes.linewidth': 1.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}

DIAGNOSTIC_BAR_Y = [0.026, 0.052, 0.078]


def etas_time_decay(dt, c, omega, tau=1.0):
    return np.exp(-dt / tau) / np.power(dt + c, 1.0 + omega)

def etas_temporal_kernel_normalized(dt, c, omega, tau):
    return etas_time_decay(dt, c, omega, tau=tau) / etas_time_integral(c, omega, tau)

def upper_gamma_ext(a, x):
    if a > 0:
        return gammaincc(a, x) * gamma_func(a)
    if a == 0:
        return exp1(x)
    return (upper_gamma_ext(a + 1, x) - np.power(x, a) * np.exp(-x)) / a

def etas_time_integral(c, omega, tau):
    if np.isinf(tau):
        return np.power(c, -omega) / omega
    return np.exp(c / tau) * np.power(tau, -omega) * upper_gamma_ext(-omega, c / tau)

def etas_space_integral_base(d, rho):
    return np.pi / (rho * np.power(d, rho))

def etas_k_eff_base_from_meta(meta):
    return float(meta['etas_k0']) * etas_time_integral(meta['etas_c'], meta['etas_omega'], meta['etas_tau']) * etas_space_integral_base(meta['etas_d'], meta['etas_rho'])

def etas_productivity(meta, m):
    return meta['etas_k_eff_mc'] * np.exp(meta['etas_alpha_eff'] * (np.asarray(m, dtype=np.float64) - meta['mc']))

def infer_mag_bins(mc, observed_max, max_edge=8.5):
    mc = float(mc)
    observed_max = float(observed_max)

    # Use a compact first bin tied to the completeness magnitude.
    # Examples: Mc=2.5 -> [2.5, 3.0), Mc=2.0 -> [2.0, 3.0).
    if np.isclose(mc, np.round(mc)):
        first_upper = mc + 1.0
    elif np.isclose(mc * 2.0, np.round(mc * 2.0)):
        first_upper = np.floor(mc) + 1.0
    else:
        first_upper = np.ceil(mc * 2.0) / 2.0
        if first_upper <= mc:
            first_upper = mc + 0.5

    edges = [mc, first_upper]
    next_edge = np.ceil(first_upper)
    if next_edge <= first_upper:
        next_edge += 1.0
    while next_edge < max_edge:
        edges.append(float(next_edge))
        next_edge += 1.0
    edges.append(float(max_edge))

    while len(edges) >= 3 and observed_max < edges[-2]:
        edges.pop()
    if observed_max >= edges[-1]:
        edges.append(np.ceil(observed_max * 2.0) / 2.0 + 0.5)
    return edges


def load_kernel_context(catalog_name):
    """Align parameter rows to test targets and retain the full observed history."""
    meta = dict(CATALOGS[catalog_name])
    catalog = pd.read_csv(meta["catalog_path"])
    catalog["time"] = pd.to_datetime(catalog["time"])
    catalog = catalog.sort_values("time")
    catalog = catalog.loc[catalog["magnitude"] >= meta["mc"]].reset_index(drop=True)
    is_test = (
        (catalog["time"] >= pd.Timestamp(meta["test_nll_start"]))
        & (catalog["time"] < pd.Timestamp(meta["test_nll_end"]))
    )
    target_indices = catalog.index[is_test].to_numpy(dtype=np.int64)
    with np.load(meta["params_path"]) as archive:
        params = {key: np.asarray(archive[f"{key}_real"], dtype=np.float64) for key in PARAMETER_KEYS}
        meta["m_ref"] = float(archive["bias"][2]) if "bias" in archive else float(meta["mc"])
    n_targets, seq_len = params["c"].shape
    if n_targets != len(target_indices) or any(values.shape != (n_targets, seq_len) for values in params.values()):
        raise ValueError(f"{catalog_name}: catalog targets and archived parameter rows do not align")
    if not len(target_indices) or target_indices[0] < seq_len:
        raise ValueError(f"{catalog_name}: catalog does not contain enough pre-test history")

    magnitude = catalog["magnitude"].to_numpy(dtype=np.float64)
    target_mag = magnitude[target_indices]
    time_days = catalog["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64) / 86400e9
    x_km = catalog["x"].to_numpy(dtype=np.float64)
    y_km = catalog["y"].to_numpy(dtype=np.float64)
    meta["etas_alpha_eff"] = meta["etas_a"] - meta["etas_rho"] * meta["etas_gamma"]
    meta["etas_k_eff_mc"] = etas_k_eff_base_from_meta(meta)
    edges = np.asarray(infer_mag_bins(meta["mc"], target_mag.max()), dtype=np.float64)
    return {
        "catalog": catalog_name, "meta": meta, "seq_len": seq_len, "params": params,
        "mag_bins": edges, "source_mag": target_mag,
        "pair_ctx": {"target_indices": target_indices, "magnitude": magnitude,
                     "time_days": time_days, "x_km": x_km, "y_km": y_km},
    }


def representative_magnitude_ranges(ctx):
    explicit_ranges = {
        "SCEDC": [(2.5, 3.0), (4.0, 5.0), (6.0, 8.0)],
        "ComCat": [(2.5, 3.0), (4.0, 5.0), (6.0, 8.0)],
    }
    ranges = explicit_ranges.get(ctx["catalog"])
    if ranges is None:
        available = [
            (float(ctx["mag_bins"][i]), float(ctx["mag_bins"][i + 1]))
            for i in range(len(ctx["mag_bins"]) - 1)
        ]
        if len(available) <= 3:
            ranges = available
        else:
            ranges = [available[0], available[len(available) // 2], available[-1]]
    return [
        (lo, hi, f"[{lo:.1f}, {hi:.1f})") for lo, hi in ranges
    ]

def history_groups(seq_len):
    """Use comparable relative history windows for 500- and 1000-event models."""
    seq_len = int(seq_len)
    window = max(1, int(round(seq_len * 0.10)))
    mid_start = max(1, (seq_len - window) // 2 + 1)
    return [
        {"label": "Early history", "start": 1, "end": min(window, seq_len)},
        {"label": "Intermediate history", "start": mid_start, "end": min(mid_start + window - 1, seq_len)},
        {"label": "Recent history", "start": max(1, seq_len - window + 1), "end": seq_len},
    ]


def sample_history_group_pairs(ctx, pair_ctx, group, magnitude_lo, magnitude_hi,
                               max_count=MAX_PAIRS_PER_GROUP):
    """Return target rows, parameter columns and source magnitudes in the legacy order."""
    seq_len = ctx["seq_len"]
    start, end = max(1, group["start"]), min(seq_len, group["end"])
    magnitudes = pair_ctx["magnitude"]
    if end < start:
        empty = np.array([], dtype=np.int64)
        return empty, empty, np.array([], dtype=float), 0

    # Count qualifying sources in each row without materializing the full pair matrix.
    candidates = np.flatnonzero(
        np.isfinite(magnitudes) & (magnitudes >= magnitude_lo) & (magnitudes < magnitude_hi)
    )
    targets = pair_ctx["target_indices"]
    first_col = targets - seq_len + start - 1
    after_last_col = targets - seq_len + end
    first = np.searchsorted(candidates, first_col)
    last = np.searchsorted(candidates, after_last_col)
    offsets = np.r_[0, np.cumsum(last - first)]
    total_count = int(offsets[-1])

    # Select the same evenly spaced ranks as a flattened, row-major mask.
    ranks = (np.linspace(0, total_count - 1, max_count, dtype=np.int64)
             if total_count > max_count else np.arange(total_count, dtype=np.int64))
    rows = np.searchsorted(offsets, ranks, side="right") - 1
    source_indices = candidates[first[rows] + ranks - offsets[rows]]
    columns = source_indices - targets[rows] + seq_len
    return rows, columns, magnitudes[source_indices], total_count


def count_unique_history_sources(ctx, pair_ctx, groups, magnitude_ranges):
    """Count earthquakes, rather than pairs, across the displayed histories."""
    targets = pair_ctx["target_indices"]
    magnitudes = pair_ctx["magnitude"]
    length = ctx["seq_len"]
    coverage = np.zeros(len(magnitudes) + 1, dtype=np.int64)
    for group in groups:
        start, end = max(1, group["start"]), min(length, group["end"])
        if end < start:
            continue
        np.add.at(coverage, np.clip(targets - length + start - 1, 0, len(magnitudes)), 1)
        np.add.at(coverage, np.clip(targets - length + end, 0, len(magnitudes)), -1)
    covered = magnitudes[(np.cumsum(coverage[:-1]) > 0) & np.isfinite(magnitudes)]
    return [np.count_nonzero((covered >= lo) & (covered < hi)) for lo, hi, _ in magnitude_ranges]


def curve_quantiles(curves):
    curves = np.asarray(curves, dtype=np.float64)
    return {
        "median": np.nanmedian(curves, axis=0),
        "q25": np.nanquantile(curves, 0.25, axis=0),
        "q75": np.nanquantile(curves, 0.75, axis=0),
    }

def collect_group_kernel_quantile_stats(
    ctx, pair_ctx, group, dt_grid, r_grid,
    magnitude_ranges,
):
    """Collect temporal and spatial kernel curves over a history-position group."""
    meta = ctx["meta"]
    output = []
    for lo, hi, label in magnitude_ranges:
        rows, columns, magnitudes, total_count = sample_history_group_pairs(
            ctx, pair_ctx, group, lo, hi
        )
        result = {"label": label, "n": total_count, "n_used": len(rows)}
        if len(rows) == 0:
            for name in ["deep_t", "etas_t", "deep_s", "etas_s"]:
                result[f"{name}_median"] = None
                result[f"{name}_q25"] = None
                result[f"{name}_q75"] = None
            output.append(result)
            continue

        c = np.asarray(ctx["params"]["c"])[rows, columns]
        omega = np.asarray(ctx["params"]["omega"])[rows, columns]
        deep_t = (
            omega[:, None] * np.power(c[:, None], omega[:, None])
            * np.power(dt_grid[None, :] + c[:, None], -(1.0 + omega[:, None]))
        )
        deep_t_stats = curve_quantiles(deep_t)
        for statistic, values in deep_t_stats.items():
            result[f"deep_t_{statistic}"] = values
        del deep_t

        etas_t = etas_temporal_kernel_normalized(
            dt_grid, meta["etas_c"], meta["etas_omega"], meta["etas_tau"]
        )
        result["etas_t_median"] = etas_t
        result["etas_t_q25"] = etas_t
        result["etas_t_q75"] = etas_t

        d = np.asarray(ctx["params"]["d"])[rows, columns]
        gamma = np.asarray(ctx["params"]["gamma"])[rows, columns]
        rho = np.asarray(ctx["params"]["rho"])[rows, columns]
        dm = d * np.exp(gamma * (magnitudes - meta["m_ref"]))
        deep_s = (
            rho[:, None] / (np.pi * dm[:, None])
            * np.power(
                1.0 + r_grid[None, :] ** 2 / dm[:, None],
                -(1.0 + rho[:, None]),
            )
        )
        deep_s_stats = curve_quantiles(deep_s)
        for statistic, values in deep_s_stats.items():
            result[f"deep_s_{statistic}"] = values
        del deep_s

        etas_dm = meta["etas_d"] * np.exp(
            meta["etas_gamma"] * (magnitudes - meta["mc"])
        )
        etas_s = (
            meta["etas_rho"] / (np.pi * etas_dm[:, None])
            * np.power(
                1.0 + r_grid[None, :] ** 2 / etas_dm[:, None],
                -(1.0 + meta["etas_rho"]),
            )
        )
        etas_s_stats = curve_quantiles(etas_s)
        for statistic, values in etas_s_stats.items():
            result[f"etas_s_{statistic}"] = values
        del etas_s
        output.append(result)
    return output


def observed_pair_quantile_ranges(ctx, pair_ctx, groups, magnitude_ranges, quantiles=(0.01, 0.99)):
    """Observed source--target time and distance ranges used in the kernel summaries."""
    targets = np.asarray(pair_ctx["target_indices"], dtype=np.int64)
    time_days = np.asarray(pair_ctx["time_days"], dtype=float)
    x_km = np.asarray(pair_ctx["x_km"], dtype=float)
    y_km = np.asarray(pair_ctx["y_km"], dtype=float)
    seq_len = min(int(ctx["seq_len"]), int(np.asarray(ctx["params"]["c"]).shape[1]))
    samples = [{"t": [], "s": []} for _ in magnitude_ranges]

    for group in groups:
        for bin_index, (lo, hi, _) in enumerate(magnitude_ranges):
            rows, columns, _, _ = sample_history_group_pairs(ctx, pair_ctx, group, lo, hi)
            if len(rows) == 0:
                continue
            target_indices = targets[rows]
            source_indices = target_indices - seq_len + columns
            delta_t = time_days[target_indices] - time_days[source_indices]
            distance = np.hypot(
                x_km[target_indices] - x_km[source_indices],
                y_km[target_indices] - y_km[source_indices],
            )
            samples[bin_index]["t"].append(delta_t[np.isfinite(delta_t) & (delta_t > 0)])
            samples[bin_index]["s"].append(distance[np.isfinite(distance) & (distance > 0)])

    output = []
    for values_by_component in samples:
        ranges = {}
        for component, chunks in values_by_component.items():
            values = np.concatenate(chunks) if chunks else np.array([], dtype=float)
            ranges[component] = tuple(np.quantile(values, quantiles)) if values.size else None
        output.append(ranges)
    return output


def collect_effective_kernel_stats(
    ctx, pair_ctx, groups, dt_grid, r_grid, magnitude_ranges
):
    meta = ctx["meta"]
    m_ref = float(meta.get("m_ref", meta["mc"]))
    output = {}

    for group in groups:
        per_bin = []
        for lo, hi, bin_label in magnitude_ranges:
            rows, columns, magnitudes, total_count = sample_history_group_pairs(
                ctx, pair_ctx, group, lo, hi
            )
            result = {
                "label": bin_label,
                "n": total_count,
                "n_used": len(rows),
            }
            if len(rows) == 0:
                for name in ["deep_t", "etas_t", "deep_s", "etas_s"]:
                    result[name] = None
                per_bin.append(result)
                continue

            k = np.asarray(ctx["params"]["k"])[rows, columns]
            alpha = np.asarray(ctx["params"]["alpha"])[rows, columns]
            c = np.asarray(ctx["params"]["c"])[rows, columns]
            omega = np.asarray(ctx["params"]["omega"])[rows, columns]
            d = np.asarray(ctx["params"]["d"])[rows, columns]
            gamma = np.asarray(ctx["params"]["gamma"])[rows, columns]
            rho = np.asarray(ctx["params"]["rho"])[rows, columns]

            productivity = k * np.exp(alpha * (magnitudes - m_ref))
            deep_t = (
                productivity[:, None]
                * omega[:, None]
                * np.power(c[:, None], omega[:, None])
                * np.power(
                    dt_grid[None, :] + c[:, None],
                    -(1.0 + omega[:, None]),
                )
            )
            etas_t = (
                etas_productivity(meta, magnitudes)[:, None]
                * etas_temporal_kernel_normalized(
                    dt_grid, meta["etas_c"], meta["etas_omega"], meta["etas_tau"]
                )[None, :]
            )

            dm = d * np.exp(gamma * (magnitudes - m_ref))
            deep_s = (
                rho[:, None] / (np.pi * dm[:, None])
                * np.power(
                    1.0 + r_grid[None, :] ** 2 / dm[:, None],
                    -(1.0 + rho[:, None]),
                )
            )
            etas_dm = meta["etas_d"] * np.exp(
                meta["etas_gamma"] * (magnitudes - meta["mc"])
            )
            etas_s = (
                meta["etas_rho"] / (np.pi * etas_dm[:, None])
                * np.power(
                    1.0 + r_grid[None, :] ** 2 / etas_dm[:, None],
                    -(1.0 + meta["etas_rho"]),
                )
            )

            result["deep_t"] = curve_quantiles(deep_t)
            result["etas_t"] = curve_quantiles(etas_t)
            result["deep_s"] = curve_quantiles(deep_s)
            result["etas_s"] = curve_quantiles(etas_s)
            per_bin.append(result)
        output[group["label"]] = per_bin
    return output


def build_kernel_bundle(catalog_name, *, by_position):
    ctx = load_kernel_context(catalog_name)
    pair_ctx = ctx["pair_ctx"]
    ranges = representative_magnitude_ranges(ctx)
    groups = (history_groups(ctx["seq_len"]) if by_position else
              [{"label": "All positions", "start": 1, "end": ctx["seq_len"]}])
    stats = collect_effective_kernel_stats(ctx, pair_ctx, groups, DT_GRID, R_GRID, ranges)
    selected = [i for i in range(len(ranges)) if any(stats[group["label"]][i]["n"] > 0 for group in groups)]
    if len(selected) > 3:
        selected = [selected[i] for i in np.unique(np.linspace(0, len(selected) - 1, 3, dtype=int))]
    result = {
        "groups": groups, "ranges": ranges, "stats": stats, "selected": selected,
        "unique_source_counts": count_unique_history_sources(ctx, pair_ctx, groups, ranges),
    }
    if by_position:
        result["position_ranges"] = {
            group["label"]: observed_pair_quantile_ranges(ctx, pair_ctx, [group], ranges)
            for group in groups
        }
    else:
        result["observed_ranges"] = observed_pair_quantile_ranges(ctx, pair_ctx, groups, ranges)
    return result


def _format_axis(ax, component, show_xlabel=False, show_ylabel=False):
    ax.set_xscale("log")
    ax.set_yscale("log")
    if component == "t":
        ax.set_xlim(1e-4, 1e4)
        ax.set_ylim(1e-9, 1e5)
        xlabel = r"Elapsed time, $\Delta t$ (days)"
        ylabel = r"Temporal triggering rate, $h(\Delta t)$ (day$^{-1}$)"
    else:
        ax.set_xlim(1e-3, 1e4)
        ax.set_ylim(1e-25, 1e3)
        xlabel = r"Distance, $r$ (km)"
        ylabel = r"Spatial probability density, $\kappa_s(r)$ (km$^{-2}$)"
    if show_xlabel:
        ax.set_xlabel(xlabel)
    else:
        ax.tick_params(axis="x", labelbottom=False)
    if show_ylabel:
        ax.set_ylabel(ylabel, labelpad=1.5 if component == "s" else 2.5)
    ax.grid(which="major", color=GRID_COLOR, linewidth=0.8, alpha=0.75)
    ax.grid(which="minor", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.0)
    ax.tick_params(axis="both", which="major", length=2.8, width=0.8, pad=1.6)

def _draw_observed_range(ax, limits, color=OBSERVED_RANGE_COLOR):
    if limits is None:
        return
    lower, upper = limits
    x_min, x_max = ax.get_xlim()
    lower, upper = max(lower, x_min), min(upper, x_max)
    if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
        return
    transform = ax.get_xaxis_transform()
    y = 0.035
    ax.plot([lower, upper], [y, y], transform=transform, color=color, linewidth=0.75, alpha=0.78, solid_capstyle="butt", zorder=6)
    ax.plot([lower, lower], [y - 0.012, y + 0.012], transform=transform, color=color, linewidth=0.75, alpha=0.78, zorder=6)
    ax.plot([upper, upper], [y - 0.012, y + 0.012], transform=transform, color=color, linewidth=0.75, alpha=0.78, zorder=6)


def _draw_kernel_panel(ax, bundle, bin_index, component, show_xlabel=False, show_ylabel=False, magnitude_descriptor=None):
    x_grid = DT_GRID if component == "t" else R_GRID
    etas_medians = []
    for group in bundle["groups"]:
        stat = bundle["stats"][group["label"]][bin_index]
        deep, etas = stat[f"deep_{component}"], stat[f"etas_{component}"]
        if deep is None:
            continue
        valid = np.isfinite(deep["median"]) & np.isfinite(deep["q25"]) & np.isfinite(deep["q75"]) & (deep["median"] > 0) & (deep["q25"] > 0) & (deep["q75"] > 0)
        color = ALL_POSITION_COLOR
        ax.fill_between(x_grid[valid], deep["q25"][valid], deep["q75"][valid], color=color, alpha=0.25, linewidth=0, zorder=1)
        ax.plot(x_grid[valid], deep["median"][valid], color=color, linewidth=1.0, zorder=3)
        etas_medians.append(etas["median"])
    if etas_medians:
        ref = np.nanmedian(np.asarray(etas_medians), axis=0); valid = np.isfinite(ref) & (ref > 0)
        ax.plot(x_grid[valid], ref[valid], color=ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.1, zorder=4)
    _format_axis(ax, component, show_xlabel, show_ylabel)
    _draw_observed_range(ax, bundle["observed_ranges"][bin_index][component], color=ALL_POSITION_COLOR)
    if magnitude_descriptor is not None:
        sample_size = bundle["unique_source_counts"][bin_index]
        magnitude_text = rf"$M\in{bundle['ranges'][bin_index][2]}$" + "\n" + rf"$n={sample_size:,}$"
        ax.text(0.96, 0.94, magnitude_text, transform=ax.transAxes, ha="right", va="top", fontsize=7.0, linespacing=1.05, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.8})

def _draw_pooled_kernels(catalogs, figsize):
    if len(catalogs) == 0 or len(catalogs) % 2 != 0:
        raise ValueError("The publication template requires catalog pairs.")
    n_module_rows = int(np.ceil(len(catalogs) / 2))
    fig = plt.figure(figsize=figsize, constrained_layout=False)
    outer_hspace = 0.19 if n_module_rows > 1 else 0.0
    outer = fig.add_gridspec(n_module_rows, 2, width_ratios=[1, 1], wspace=0.24, hspace=outer_hspace)
    top_margin = 0.94 if n_module_rows == 1 else 0.97
    bottom_margin = 0.19 if n_module_rows == 1 else 0.10
    fig.subplots_adjust(left=0.075, right=0.985, top=top_margin, bottom=bottom_margin)
    for catalog_index, catalog_name in enumerate(catalogs):
        bundle = build_kernel_bundle(catalog_name, by_position=False)
        module_row, module_col = divmod(catalog_index, 2)
        module_grid = outer[module_row, module_col].subgridspec(3, 2, hspace=0.16, wspace=0.52)
        module_frame = fig.add_subplot(outer[module_row, module_col])
        module_frame.set_axis_off()
        for local_row, bin_index in enumerate(bundle["selected"]):
            for offset, component in enumerate(["t", "s"]):
                ax = fig.add_subplot(module_grid[local_row, offset])
                _draw_kernel_panel(ax, bundle, bin_index, component, show_xlabel=(local_row == len(bundle["selected"]) - 1), show_ylabel=(local_row == 1), magnitude_descriptor=("range" if offset == 0 else None))
                if local_row == 0 and offset == 0:
                    ax.text(-0.17, 1.10, chr(ord('a') + catalog_index), transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")
                    display_name = "Synthetic" if catalog_name == "Simulated" else catalog_name
                    ax.text(0.04, 0.09, display_name, transform=ax.transAxes, fontsize=7.4, fontweight="bold", color="#343434", ha="left", va="bottom", zorder=7, bbox=dict(boxstyle="square,pad=0.18", facecolor="#F7F5F2", edgecolor="#A8A29B", linewidth=0.45, alpha=0.94))
        del bundle; gc.collect()
    curve_handle = Line2D([0], [0], color=ALL_POSITION_COLOR, linewidth=1.5, label="Seis-DeepSTPP")
    range_handle = Line2D([0, 1], [0, 0], color=ALL_POSITION_COLOR, linewidth=0.75, marker="|", markersize=4.5, markeredgewidth=0.75, markevery=[0, 1], label="Observed range")
    handles = [curve_handle, range_handle]
    handles.append(Line2D([0], [0], color=ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.15, label="ETAS"))
    legend_y = 0.025 if n_module_rows == 1 else 0.018
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, legend_y), ncol=len(handles), frameon=False, handlelength=2.2, columnspacing=1.25, numpoints=2)
    if legend.get_title() is not None:
        legend.get_title().set_fontsize(7.3)
    return fig


def _draw_diagnostic_bar(ax, limits, y, color):
    if limits is None:
        return
    lower, upper = limits
    x_min, x_max = ax.get_xlim()
    lower, upper = max(lower, x_min), min(upper, x_max)
    if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
        return
    transform = ax.get_xaxis_transform()
    ax.plot([lower, upper], [y, y], transform=transform, color=color, linewidth=0.72, alpha=0.82, solid_capstyle="butt", zorder=6)
    ax.plot([lower, lower], [y - 0.009, y + 0.009], transform=transform, color=color, linewidth=0.72, alpha=0.82, zorder=6)
    ax.plot([upper, upper], [y - 0.009, y + 0.009], transform=transform, color=color, linewidth=0.72, alpha=0.82, zorder=6)

def _draw_support_diagnostic_panel(ax, bundle, bin_index, component, show_xlabel=False, show_ylabel=False, show_magnitude=False):
    x_grid = DT_GRID if component == "t" else R_GRID
    etas_medians = []
    for group_index, group in enumerate(bundle["groups"]):
        stat = bundle["stats"][group["label"]][bin_index]
        deep, etas = stat[f"deep_{component}"], stat[f"etas_{component}"]
        if deep is None:
            continue
        color = POSITION_COLORS[group_index]
        valid = np.isfinite(deep["median"]) & np.isfinite(deep["q25"]) & np.isfinite(deep["q75"]) & (deep["median"] > 0) & (deep["q25"] > 0) & (deep["q75"] > 0)
        ax.fill_between(x_grid[valid], deep["q25"][valid], deep["q75"][valid], color=color, alpha=0.08, linewidth=0, zorder=1)
        ax.plot(x_grid[valid], deep["median"][valid], color=color, linewidth=1.0, zorder=3)
        etas_medians.append(etas["median"])
    if etas_medians:
        reference = np.nanmedian(np.asarray(etas_medians), axis=0)
        valid = np.isfinite(reference) & (reference > 0)
        ax.plot(x_grid[valid], reference[valid], color=ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.1, zorder=4)
    _format_axis(ax, component, show_xlabel, show_ylabel)
    for group_index, group in enumerate(bundle["groups"]):
        limits = bundle["position_ranges"][group["label"]][bin_index][component]
        _draw_diagnostic_bar(ax, limits, DIAGNOSTIC_BAR_Y[group_index], POSITION_COLORS[group_index])
    if show_magnitude:
        sample_size = bundle["unique_source_counts"][bin_index]
        text = rf"$M\in{bundle['ranges'][bin_index][2]}$" + "\n" + rf"$n={sample_size:,}$"
        ax.text(0.96, 0.94, text, transform=ax.transAxes, ha="right", va="top", fontsize=7.0, linespacing=1.05, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.8})

def _draw_position_kernels(catalogs, figsize):
    if len(catalogs) == 0 or len(catalogs) % 2 != 0:
        raise ValueError("The diagnostic template requires catalog pairs.")
    n_module_rows = len(catalogs) // 2
    fig = plt.figure(figsize=figsize, constrained_layout=False)
    outer_hspace = 0.19 if n_module_rows > 1 else 0.0
    outer = fig.add_gridspec(n_module_rows, 2, width_ratios=[1, 1], wspace=0.24, hspace=outer_hspace)
    top_margin = 0.97 if n_module_rows > 1 else 0.94
    bottom_margin = 0.075 if n_module_rows > 1 else 0.19
    fig.subplots_adjust(left=0.075, right=0.985, top=top_margin, bottom=bottom_margin)
    for catalog_index, catalog_name in enumerate(catalogs):
        bundle = build_kernel_bundle(catalog_name, by_position=True)
        module_row, module_col = divmod(catalog_index, 2)
        module_grid = outer[module_row, module_col].subgridspec(3, 2, hspace=0.16, wspace=0.52)
        for local_row, bin_index in enumerate(bundle["selected"]):
            for offset, component in enumerate(["t", "s"]):
                ax = fig.add_subplot(module_grid[local_row, offset])
                _draw_support_diagnostic_panel(ax, bundle, bin_index, component, show_xlabel=(local_row == len(bundle["selected"]) - 1), show_ylabel=(local_row == 1), show_magnitude=(offset == 0))
                if local_row == 0 and offset == 0:
                    ax.text(-0.17, 1.10, chr(ord('a') + catalog_index), transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")
                    display_name = "Synthetic" if catalog_name == "Simulated" else catalog_name
                    ax.text(0.04, 0.13, display_name, transform=ax.transAxes, fontsize=7.4, fontweight="bold", color="#343434", ha="left", va="bottom", zorder=7, bbox=dict(boxstyle="square,pad=0.18", facecolor="#F7F5F2", edgecolor="#A8A29B", linewidth=0.45, alpha=0.94))
        del bundle
        gc.collect()
    handles = [Line2D([0], [0], color=POSITION_COLORS[i], linewidth=1.5, label=label) for i, label in enumerate(["Early position", "Intermediate position", "Recent position"])]
    handles.append(Line2D([0, 1], [0, 0], color=OBSERVED_RANGE_COLOR, linewidth=0.72, marker="|", markersize=4.5, markeredgewidth=0.72, markevery=[0, 1], label="Observed range"))
    handles.append(Line2D([0], [0], color=ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.15, label="ETAS"))
    legend_y = 0.012 if n_module_rows > 1 else 0.025
    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, legend_y), ncol=len(handles), frameon=False, handlelength=2.2, columnspacing=1.15, numpoints=2)
    return fig


COMPACT_CATALOGS = ["Simulated", "SCEDC", "ComCat", "Sanjac", "SaltonSea", "WHITE"]
COMPACT_ETAS_COLOR = "#2B2B2B"
COMPACT_GRID_COLOR = "#D8D4CE"


def _build_all_event_bundle(catalog_name):
    ctx_local = load_kernel_context(catalog_name)
    groups = history_groups(ctx_local["seq_len"])
    pair_ctx = ctx_local["pair_ctx"]
    finite_mag = pair_ctx["magnitude"][np.isfinite(pair_ctx["magnitude"])]
    all_magnitudes = [(float(ctx_local["meta"]["mc"]), float(np.nanmax(finite_mag)) + 1e-6, "All events")]
    stats = {
        group["label"]: collect_group_kernel_quantile_stats(
            ctx_local, pair_ctx, group, DT_GRID, R_GRID,
            all_magnitudes,
        )[0]
        for group in groups
    }
    return {"ctx": ctx_local, "pair_ctx": pair_ctx, "groups": groups, "stats": stats}


def _draw_all_event_kernel(ax, bundle, component):
    x_grid = DT_GRID if component == "t" else R_GRID
    etas_curves = []
    for group_index, group in enumerate(bundle["groups"]):
        stat = bundle["stats"][group["label"]]
        med = stat[f"deep_{component}_median"]
        q25 = stat[f"deep_{component}_q25"]
        q75 = stat[f"deep_{component}_q75"]
        if med is None:
            continue
        med = np.asarray(med, dtype=float)
        q25 = np.asarray(q25, dtype=float)
        q75 = np.asarray(q75, dtype=float)
        valid = np.isfinite(med) & np.isfinite(q25) & np.isfinite(q75) & (med > 0) & (q25 > 0) & (q75 > 0)
        color = POSITION_COLORS[group_index]
        ax.fill_between(x_grid[valid], q25[valid], q75[valid], color=color, alpha=0.08, linewidth=0, zorder=1)
        ax.plot(x_grid[valid], med[valid], color=color, linewidth=1.0, zorder=3)
        etas = stat[f"etas_{component}_median"]
        if etas is not None:
            etas_curves.append(np.asarray(etas, dtype=float))

    if etas_curves:
        etas_median = np.nanmedian(np.asarray(etas_curves), axis=0)
        valid = np.isfinite(etas_median) & (etas_median > 0)
        ax.plot(x_grid[valid], etas_median[valid], color=COMPACT_ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    if component == "t":
        ax.set_xlim(1e-4, 1e4)
        ax.set_ylim(1e-9, 1e4)
    else:
        ax.set_xlim(1e-3, 1e4)
        ax.set_ylim(1e-25, 1e3)
    ax.grid(which="major", color=COMPACT_GRID_COLOR, linewidth=0.4, alpha=0.75)
    ax.grid(which="minor", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.65)
    ax.tick_params(axis="both", which="major", length=2.6, width=0.65, pad=1.6)


def _productivity_stats(bundle):
    ctx_local = bundle["ctx"]
    meta = ctx_local["meta"]
    m_ref = float(meta.get("m_ref", meta["mc"]))
    source_mag = np.asarray(ctx_local["source_mag"], dtype=float)
    source_mag = source_mag[np.isfinite(source_mag)]
    min_mag = float(meta["mc"])
    max_mag = float(np.nanmax(source_mag))
    magnitude_values = np.arange(min_mag, max_mag + 1e-9, 0.5)
    if magnitude_values.size == 0:
        magnitude_values = np.asarray([min_mag])
    upper_edges = np.r_[magnitude_values[1:], max_mag + 1e-6]
    output, counts = {}, {}
    for group in bundle["groups"]:
        rows_out, count_rows = [], []
        for lo, hi in zip(magnitude_values, upper_edges):
            rows, columns, magnitudes, total_count = sample_history_group_pairs(
                ctx_local, bundle["pair_ctx"], group, lo, hi
            )
            values = (
                np.asarray(ctx_local["params"]["k"])[rows, columns]
                * np.exp(
                    np.asarray(ctx_local["params"]["alpha"])[rows, columns]
                    * (magnitudes - m_ref)
                )
            )
            values = values[np.isfinite(values) & (values > 0)]
            rows_out.append((
                np.nanmedian(values) if values.size else np.nan,
                np.nanquantile(values, 0.25) if values.size else np.nan,
                np.nanquantile(values, 0.75) if values.size else np.nan,
            ))
            count_rows.append(total_count)
        output[group["label"]] = np.asarray(rows_out, dtype=float)
        counts[group["label"]] = np.asarray(count_rows, dtype=int)
    return magnitude_values, upper_edges, min_mag, max_mag, output, counts


def _nice_log_upper(values, lower=1e-1, headroom=1.18):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return lower * 10
    target = float(np.nanmax(values)) * headroom
    exponent = np.floor(np.log10(target))
    mantissa = target / 10 ** exponent
    nice_mantissa = next(level for level in (1, 2, 5, 10) if mantissa <= level)
    return max(float(nice_mantissa * 10 ** exponent), lower * 10)


def _draw_kernel_productivity_summary():
    fig = plt.figure(figsize=(180 / 25.4, 225 / 25.4), constrained_layout=False)
    gs = fig.add_gridspec(
        6, 3,
        width_ratios=[0.94, 0.94, 0.94],
        left=0.11, right=0.985, bottom=0.075, top=0.96,
        wspace=0.22, hspace=0.28,
    )
    productivity_count_records = []
    column_axes = [[], [], []]

    for row, catalog_name in enumerate(COMPACT_CATALOGS):
        bundle = _build_all_event_bundle(catalog_name)

        for col, component in enumerate(["t", "s"]):
            ax = fig.add_subplot(gs[row, col])
            _draw_all_event_kernel(ax, bundle, component)
            ax.set_box_aspect(0.82)
            ax.set_anchor("E" if col == 0 else "C")
            column_axes[col].append(ax)
            if row == len(COMPACT_CATALOGS) - 1:
                ax.set_xlabel(
                    r"Elapsed time, $\Delta t$ (days)"
                    if component == "t"
                    else r"Distance, $r$ (km)"
                )
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if col == 0:
                display_name = "Synthetic" if catalog_name == "Simulated" else catalog_name
                axis_position = ax.get_position()
                row_label_y = axis_position.y1 + 0.004
                fig.text(axis_position.x0 - 0.035, row_label_y, chr(ord("a") + row), fontsize=9.0, fontweight="bold", ha="left", va="bottom")
                ax.text(0.04, 0.08, display_name, transform=ax.transAxes, fontsize=7.4, fontweight="normal", color="#343434", ha="left", va="bottom", zorder=5)

        ax_prod = fig.add_subplot(gs[row, 2])
        ax_prod.set_box_aspect(0.82)
        ax_prod.set_anchor("W")
        column_axes[2].append(ax_prod)
        x_mag, upper_edges, min_mag, max_mag, productivity, productivity_counts = _productivity_stats(bundle)
        productivity_y_values = []
        for group_index, group in enumerate(bundle["groups"]):
            values = productivity[group["label"]]
            valid = np.all(np.isfinite(values), axis=1) & (values[:, 0] > 0) & (values[:, 1] > 0) & (values[:, 2] > 0)
            color = POSITION_COLORS[group_index]
            ax_prod.fill_between(x_mag[valid], values[valid, 1], values[valid, 2], color=color, alpha=0.08, linewidth=0, zorder=1)
            ax_prod.plot(x_mag[valid], values[valid, 0], color=color, linewidth=1.0, marker=POSITION_MARKERS[group_index], markersize=2.2, markerfacecolor="white", markeredgecolor=color, markeredgewidth=0.6, zorder=2)
            productivity_y_values.extend(values[valid, 2].tolist())
            for magnitude_lo, magnitude_hi, count in zip(x_mag, upper_edges, productivity_counts[group["label"]]):
                productivity_count_records.append({"catalog": display_name, "history_position": group["label"], "magnitude_lower": magnitude_lo, "magnitude_upper": magnitude_hi, "n_source_event_instances": int(count)})

        magnitude_grid = np.linspace(min_mag, max_mag, 240)
        etas_productivity_curve = etas_productivity(bundle["ctx"]["meta"], magnitude_grid)
        ax_prod.plot(
            magnitude_grid,
            etas_productivity_curve,
            color=COMPACT_ETAS_COLOR,
            linestyle=(0, (4, 2)),
            linewidth=1.2,
            zorder=3,
        )
        productivity_y_values.extend(np.asarray(etas_productivity_curve, dtype=float).tolist())
        ax_prod.set_yscale("log")
        ax_prod.set_ylim(1e-1, _nice_log_upper(productivity_y_values))
        magnitude_pad = max(0.08, 0.025 * max(max_mag - min_mag, 1.0))
        ax_prod.set_xlim(min_mag - magnitude_pad, max_mag + magnitude_pad)
        magnitude_tick_step = 0.5 if max_mag - min_mag <= 3.0 else 1.0
        first_tick = np.ceil(min_mag / magnitude_tick_step) * magnitude_tick_step
        ax_prod.set_xticks(np.arange(first_tick, max_mag + 0.5 * magnitude_tick_step, magnitude_tick_step))
        if row == len(COMPACT_CATALOGS) - 1:
            ax_prod.set_xlabel(r"Magnitude, $M$")
        ax_prod.grid(which="major", axis="y", color=COMPACT_GRID_COLOR, linewidth=0.4, alpha=0.75)
        ax_prod.grid(which="minor", visible=False)
        ax_prod.spines[["top", "right"]].set_visible(False)
        ax_prod.spines[["left", "bottom"]].set_linewidth(0.65)
        ax_prod.tick_params(axis="both", which="major", length=2.6, width=0.65, pad=1.6)
        ax_prod.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax_prod.tick_params(axis="y", which="minor", left=False, labelleft=False)

        del bundle
        gc.collect()

    shared_ylabels = [
        r"Temporal probability density, $\kappa_t(\Delta t)$ (day$^{-1}$)",
        r"Spatial probability density, $\kappa_s(r)$ (km$^{-2}$)",
        r"Expected direct offspring, $g(M)$",
    ]
    shared_ylabel_offset = 0.062
    for axes_in_column, label in zip(column_axes, shared_ylabels):
        left = min(axis.get_position().x0 for axis in axes_in_column)
        bottom = min(axis.get_position().y0 for axis in axes_in_column)
        top = max(axis.get_position().y1 for axis in axes_in_column)
        fig.text(left - shared_ylabel_offset, 0.5 * (bottom + top), label, rotation=90, fontsize=8.0, fontweight="normal", ha="center", va="center")

    legend_labels = ["Early position", "Intermediate position", "Recent position"]
    legend_handles = [Line2D([0], [0], color=POSITION_COLORS[i], linewidth=1.42, label=legend_labels[i]) for i in range(3)]
    legend_handles.append(
        Line2D([0], [0], color=COMPACT_ETAS_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, label="ETAS (global)")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.012),
        ncol=4,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.15,
    )
    productivity_counts_df = pd.DataFrame(productivity_count_records)
    return fig, productivity_counts_df


def _save_and_show(figure, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    try:
        figure.savefig(path, bbox_inches="tight")
        plt.show()
    finally:
        plt.close(figure)
    return path


def plot_pooled_kernels(catalogs, filename, figsize):
    """Reproduce Figure 5 or S13 with source-target pairs pooled over all positions."""
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        return _save_and_show(_draw_pooled_kernels(catalogs, figsize), filename)


def plot_position_kernels(catalogs, filename, figsize):
    """Reproduce S14 or S15 with separate curves and observed ranges by position."""
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        return _save_and_show(_draw_position_kernels(catalogs, figsize), filename)


def plot_kernel_productivity_summary(filename):
    """Reproduce S12 and return the productivity bin counts without exporting a table."""
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        figure, counts = _draw_kernel_productivity_summary()
        return _save_and_show(figure, filename), counts
