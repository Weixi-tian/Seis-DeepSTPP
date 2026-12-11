"""Reproduce the Cahuilla and Brawley swarm comparison in Figure S19.

Use the test catalogs and archived model scores to compare observed and
predicted event rates in fixed time bins, and decompose temporal information
gain into event-rate and integrated-intensity terms.
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from .figure3 import OUTPUT_DIR, PROJECT_ROOT

S19_OUTPUT = OUTPUT_DIR / "Fig_S19_Cahuilla_Brawley_temporal_evolution.pdf"
S19_CASES = {
    "Cahuilla": {
        "catalog": PROJECT_ROOT / "Datasets/WHITE/WHITE_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/WHITE/06/augmented_catalog.csv",
        "seis": PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/loglikelihood/ghost_trigger_time_mag_new_reproduce/White_M06_deepstppmag2_ll_values_len1000_power_law_power_law_mu_kde_deep_1554_test.npz",
        "mc": 0.6,
        "test_start": "2017-01-01", "test_end": "2021-01-01",
        "view_start": "2018-07-01", "view_end": "2019-01-21",
        "sequence_start": "2018-08-11", "sequence_end": "2019-01-01",
        "active_start": "2018-08-11", "active_end": "2019-01-01",
        "decay_start": None, "decay_end": None,
        "bin_hours": 24 * 7,
        "title": "2018 Cahuilla swarm activation",
        "largest_label": r"$M$4.65", "label_offset_hours": 96,
        "magnitude_max_size": 36.0, "magnitude_alpha": 0.55,
    },
    "Brawley": {
        "catalog": PROJECT_ROOT / "Datasets/QTM/SaltonSea_catalog.csv",
        "etas": PROJECT_ROOT / "ETAS/results_for_reproduction/outputs/SaltonSea/10/augmented_catalog.csv",
        "seis": PROJECT_ROOT / "SeisDeepSTPP_next_event/results_for_reproduction/loglikelihood/ghost_trigger_time_mag_new_reproduce/SaltonSea_M10_deepstppmag2_ll_values_len500_power_law_power_law_mu_kde_deep_1554_test.npz",
        "mc": 1.0,
        "test_start": "2016-01-01", "test_end": "2018-01-01",
        "view_start": "2016-12-27", "view_end": "2017-01-15",
        "sequence_start": "2016-12-29", "sequence_end": "2017-01-14 12:00",
        "active_start": "2016-12-29", "active_end": "2017-01-01 03:00",
        "decay_start": "2017-01-01 03:00", "decay_end": "2017-01-14",
        "bin_hours": 12,
        "title": "2016--2017 Brawley swarm",
        "largest_label": r"$M$3.88", "label_offset_hours": 18,
        "magnitude_max_size": 46.0, "magnitude_alpha": 0.76,
    },
}
S19_COLORS = {
    "observed": "#8F8982", "seis": "#B65A4A", "etas": "#292929",
    "event": "#C06A5C", "penalty": "#5B87AF", "total": "#76866B",
    "active": "#F2D8A7", "decay": "#D8DEE5", "grid": "#E8E4DF",
    "zero": "#817B75", "positive": "#C06A5C", "negative": "#5B87AF",
}
S19_IG_CMAP_SOFT = LinearSegmentedColormap.from_list(
    "s19_ig_soft", ["#4E7FA8", "#F5F2ED", "#B85647"]
)
S19_IG_CMAP_CONTRAST = LinearSegmentedColormap.from_list(
    "s19_ig_contrast", [
        (0.00, "#2166AC"), (0.30, "#67A9CF"), (0.48, "#D1E5F0"),
        (0.50, "#F2F2F2"), (0.505, "#F1B9A8"), (0.56, "#D98470"),
        (1.00, "#B85A4A"),
    ]
)
S19_RC = {
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.labelsize": 8.0, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def s19_load_case(cfg):
    catalog = pd.read_csv(cfg["catalog"])
    catalog["time"] = pd.to_datetime(catalog["time"], format="mixed")
    catalog["magnitude"] = pd.to_numeric(catalog["magnitude"], errors="coerce")
    catalog = catalog[catalog["magnitude"] >= cfg["mc"]].sort_values("time")
    test_start, test_end = pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["test_end"])
    test = catalog[(catalog["time"] >= test_start) & (catalog["time"] < test_end)].copy().reset_index(drop=True)

    etas = pd.read_csv(cfg["etas"])
    etas["time"] = pd.to_datetime(etas["time"], format="mixed")
    etas = etas[(etas["time"] >= test_start) & (etas["time"] < test_end)].sort_values("time").reset_index(drop=True)
    seis = np.load(cfg["seis"])
    lengths = (len(test), len(etas), len(seis["tll_all_scaled"]), len(seis["int_lambda"]))
    if len(set(lengths)) != 1 or not np.array_equal(test["time"].to_numpy(), etas["time"].to_numpy()):
        raise ValueError(f"{cfg['title']}: catalog/ETAS/Seis inputs are not aligned: {lengths}")

    test["seis_tll"] = np.asarray(seis["tll_all_scaled"], float)
    test["seis_integral"] = np.asarray(seis["int_lambda"], float)
    test["etas_tll"] = etas["TLL"].to_numpy(float)
    test["etas_integral"] = etas["int_lambd"].to_numpy(float)
    test["event_term"] = (
        test["seis_tll"] + test["seis_integral"]
        - test["etas_tll"] - test["etas_integral"]
    )
    test["penalty_term"] = -(test["seis_integral"] - test["etas_integral"])
    test["temporal_ig"] = test["seis_tll"] - test["etas_tll"]
    error = np.nanmax(np.abs(test["temporal_ig"] - test["event_term"] - test["penalty_term"]))
    if error > 1e-5:
        raise ValueError(f"{cfg['title']}: temporal-likelihood decomposition error = {error:.3g}")
    return test


def s19_expected_counts_at_edges(times, interval_integrals, edges):
    # The cumulative integral is known at target-event times; interpolate it to fixed bin edges.
    time_ns = pd.DatetimeIndex(times).asi8.astype(float)
    edge_ns = pd.DatetimeIndex(edges).asi8.astype(float)
    cumulative = np.cumsum(np.asarray(interval_integrals, float))
    values = np.interp(edge_ns, time_ns, cumulative)
    return np.diff(values)


def s19_fixed_window_rates(test, cfg):
    start, end = pd.Timestamp(cfg["view_start"]), pd.Timestamp(cfg["view_end"])
    step = pd.Timedelta(hours=cfg["bin_hours"])
    edges = pd.date_range(start, end, freq=step)
    if edges[-1] < end:
        edges = edges.append(pd.DatetimeIndex([end]))
    centers = edges[:-1] + (edges[1:] - edges[:-1]) / 2
    durations = (edges[1:] - edges[:-1]).total_seconds() / 86400.0
    observed = np.histogram(test["time"].astype("int64"), bins=edges.astype("int64"))[0] / durations
    seis = s19_expected_counts_at_edges(test["time"], test["seis_integral"], edges) / durations
    etas = s19_expected_counts_at_edges(test["time"], test["etas_integral"], edges) / durations
    return centers, observed, seis, etas, step


def s19_style_axis(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=S19_COLORS["grid"], linewidth=0.55, alpha=0.85)
    ax.tick_params(axis="both", which="major", length=3.0, width=0.7, pad=2)
    ax.tick_params(axis="both", which="minor", length=1.7, width=0.55)


def s19_shade_phases(ax, cfg):
    ax.axvspan(pd.Timestamp(cfg["active_start"]), pd.Timestamp(cfg["active_end"]),
               color=S19_COLORS["active"], alpha=0.24, linewidth=0, zorder=0)
    if cfg["decay_start"] is not None:
        ax.axvspan(pd.Timestamp(cfg["decay_start"]), pd.Timestamp(cfg["decay_end"]),
                   color=S19_COLORS["decay"], alpha=0.24, linewidth=0, zorder=0)


def s19_cumulative_from_sequence(test, cfg, key):
    start = pd.Timestamp(cfg["sequence_start"])
    values = test[key].to_numpy(float)
    mask = test["time"].to_numpy() >= start.to_datetime64()
    result = np.full(len(test), np.nan)
    result[mask] = np.cumsum(values[mask])
    return result


def s19_summary(test, cfg):
    start, end = pd.Timestamp(cfg["sequence_start"]), pd.Timestamp(cfg["sequence_end"])
    selected = test[(test["time"] >= start) & (test["time"] <= end)]
    return {
        "n": len(selected),
        "event": selected["event_term"].sum(),
        "penalty": selected["penalty_term"].sum(),
        "total": selected["temporal_ig"].sum(),
    }


def s19_make_figure(cases):
    fig, axes = plt.subplots(
        3, 2, figsize=(180 / 25.4, 142 / 25.4), dpi=600, sharex="col",
        gridspec_kw={"height_ratios": [1.0, 0.95, 1.0], "hspace": 0.15, "wspace": 0.27},
    )
    panel_labels = (("a", "b"), ("c", "d"), ("e", "f"))
    cumulative_axes = []
    for column, (name, cfg) in enumerate(S19_CASES.items()):
        test = cases[name]
        ax_ig, ax_rate, ax_decomp = axes[0, column], axes[1, column], axes[2, column]
        for ax in (ax_ig, ax_rate, ax_decomp):
            s19_style_axis(ax)
            s19_shade_phases(ax, cfg)
            ax.set_xlim(pd.Timestamp(cfg["view_start"]), pd.Timestamp(cfg["view_end"]))

        # Top row: cumulative temporal IG (left axis) and event magnitude (right axis).
        view = ((test["time"] >= pd.Timestamp(cfg["view_start"])) &
                (test["time"] <= pd.Timestamp(cfg["view_end"])))
        temporal_ig = test["temporal_ig"].to_numpy(float)
        view_ig = temporal_ig[view]
        robust = max(float(np.nanquantile(np.abs(view_ig), 0.98)), 0.05)
        norm = TwoSlopeNorm(vmin=-robust, vcenter=0.0, vmax=robust)
        ig_cmap = S19_IG_CMAP_CONTRAST if name == "Brawley" else S19_IG_CMAP_SOFT
        cumulative_view_ig = np.cumsum(view_ig)
        cumulative_min, cumulative_max = float(np.nanmin(cumulative_view_ig)), float(np.nanmax(cumulative_view_ig))
        cumulative_span = max(cumulative_max - cumulative_min, 1.0)
        ax_ig.set_ylim(cumulative_min - 0.05 * cumulative_span, cumulative_max + 0.05 * cumulative_span)
        ax_ig.axhline(0, color=S19_COLORS["zero"], linestyle=(0, (3, 2)), linewidth=0.6)
        ax_ig.set_title(cfg["title"], pad=5)
        ax_ig.set_ylabel(r"Cumulative $\Delta$TLL" if column == 0 else "")
        ax_ig.tick_params(axis="x", labelbottom=False)

        magnitude_axis = ax_ig.twinx()
        all_magnitude = test["magnitude"].to_numpy(float)
        magnitude_min, magnitude_max = float(np.nanmin(all_magnitude)), float(np.nanmax(all_magnitude))
        if magnitude_max <= magnitude_min:
            all_magnitude_sizes = np.full_like(all_magnitude, 2.0)
        else:
            magnitude_scaled = (all_magnitude - magnitude_min) / (magnitude_max - magnitude_min)
            all_magnitude_sizes = 2.0 + (cfg["magnitude_max_size"] - 2.0) * magnitude_scaled ** 2.0
        view_magnitude = test.loc[view, "magnitude"].to_numpy(float)
        magnitude_sizes = all_magnitude_sizes[view.to_numpy()]
        order = np.argsort(view_magnitude)
        magnitude_axis.scatter(
            test.loc[view, "time"].to_numpy()[order], view_magnitude[order],
            c=view_ig[order], cmap=ig_cmap, norm=norm,
            s=magnitude_sizes[order], alpha=cfg["magnitude_alpha"], linewidths=0,
            rasterized=True, zorder=2,
        )
        magnitude_axis.plot(
            mdates.date2num(test.loc[view, "time"]), cumulative_view_ig,
            transform=ax_ig.transData, color=S19_COLORS["total"],
            linewidth=1.2, zorder=6, clip_on=True,
        )
        magnitude_axis.set_ylabel("Magnitude", labelpad=2)
        magnitude_axis.spines["top"].set_visible(False)
        magnitude_axis.tick_params(axis="y", length=3.0, width=0.7, pad=2)
        cumulative_axes.append(magnitude_axis)

        # Middle row: observed and model-implied rates in fixed physical-time bins.
        centers, observed, seis_rate, etas_rate, step = s19_fixed_window_rates(test, cfg)
        ax_rate.plot(
            centers, observed, color=S19_COLORS["observed"], linewidth=1.15,
            marker="o", markersize=1.8, alpha=0.78, label="Observed",
        )
        ax_rate.plot(
            centers, seis_rate, color=S19_COLORS["seis"], linewidth=1.25,
            marker="o", markersize=2.0, label="Seis-DeepSTPP",
        )
        ax_rate.plot(
            centers, etas_rate, color=S19_COLORS["etas"], linewidth=1.05,
            linestyle=(0, (4, 2)), label="ETAS",
        )
        if name == "Cahuilla":
            ax_rate.set_yscale("linear")
            ax_rate.set_ylim(0, 80)
            ax_rate.set_yticks([0, 20, 40, 60, 80])
        else:
            ax_rate.set_yscale("symlog", linthresh=1.0)
            rate_max = float(np.nanmax([observed.max(), seis_rate.max(), etas_rate.max()]))
            highest_power = max(0, int(np.ceil(np.log10(max(rate_max, 1.0)))))
            rate_ticks = [0.0] + [10.0 ** power for power in range(highest_power + 1)]
            ax_rate.set_yticks(rate_ticks)
            ax_rate.set_yticklabels(["0"] + [rf"$10^{{{power}}}$" for power in range(highest_power + 1)])
        ax_rate.set_ylabel("Events per day" if column == 0 else "")
        ax_rate.tick_params(axis="x", labelbottom=False)

        sequence = test[(test["time"] >= pd.Timestamp(cfg["sequence_start"])) &
                        (test["time"] <= pd.Timestamp(cfg["sequence_end"]))]
        largest_index = sequence["magnitude"].idxmax()
        largest_time = test.loc[largest_index, "time"]
        label_time = largest_time + pd.Timedelta(hours=cfg["label_offset_hours"])
        for ax in (ax_ig, ax_rate, ax_decomp):
            ax.axvline(largest_time, color="#56514D", linestyle=(0, (2, 2)), linewidth=0.65, zorder=5)
        magnitude_axis.axvline(
            largest_time, color="#56514D", linestyle=(0, (2, 2)),
            linewidth=0.65, zorder=7,
        )
        ax_rate.text(
            label_time, 0.98, cfg["largest_label"], transform=ax_rate.get_xaxis_transform(),
            ha="left", va="top", fontsize=6.7, color="#44413E",
        )

        # Bottom row: cumulative TLL decomposition from the selected sequence onset.
        event_cumulative = s19_cumulative_from_sequence(test, cfg, "event_term")
        penalty_cumulative = s19_cumulative_from_sequence(test, cfg, "penalty_term")
        total_cumulative = s19_cumulative_from_sequence(test, cfg, "temporal_ig")
        ax_decomp.plot(test["time"], event_cumulative, color=S19_COLORS["event"],
                       linewidth=1.05, label="Event-rate term")
        ax_decomp.plot(test["time"], penalty_cumulative, color=S19_COLORS["penalty"],
                       linewidth=1.05, label="Integral-penalty term")
        ax_decomp.plot(test["time"], total_cumulative, color=S19_COLORS["total"],
                       linewidth=1.35, label=r"Temporal IG ($\Delta$TLL)")
        ax_decomp.axhline(0, color=S19_COLORS["zero"], linestyle=(0, (3, 2)), linewidth=0.6)
        ax_decomp.set_ylabel("Cumulative difference\n(Seis-DeepSTPP $-$ ETAS; nats)" if column == 0 else "")
        ax_decomp.set_xlabel("Date")

        if name == "Brawley":
            ax_decomp.xaxis.set_major_locator(mdates.DayLocator(interval=3))
            date_formatter = mdates.DateFormatter("%d %b")
        else:
            ax_decomp.xaxis.set_major_locator(mdates.MonthLocator())
            date_formatter = mdates.DateFormatter("%b\n%Y")
        ax_decomp.xaxis.set_major_formatter(date_formatter)

        summary = s19_summary(test, cfg)
        ax_decomp.text(
            0.02, 0.04,
            f"Event term: {summary['event']:+.1f}\n"
            f"Penalty: {summary['penalty']:+.1f}\n"
            f"Net IG: {summary['total']:+.1f} nats",
            transform=ax_decomp.transAxes, ha="left", va="bottom", fontsize=6.4,
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="#B7B2AC", alpha=0.91),
            zorder=5,
        )

        for row, ax in enumerate((ax_ig, ax_rate, ax_decomp)):
            ax.text(-0.11, 1.08, panel_labels[row][column], transform=ax.transAxes,
                    fontsize=10, fontweight="bold", ha="left", va="top")

    phase_handles = [
        Patch(facecolor=S19_COLORS["active"], edgecolor="none", alpha=0.35, label="Active interval"),
        Patch(facecolor=S19_COLORS["decay"], edgecolor="none", alpha=0.35, label="Decay interval"),
    ]
    fig.legend(
        handles=phase_handles, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=2, frameon=True, facecolor="white", edgecolor="#B7B2AC",
        framealpha=0.94, handlelength=1.8, columnspacing=1.0, fontsize=6.0,
    )
    rate_handles = [
        Line2D([0], [0], color=S19_COLORS["observed"], linewidth=1.15,
               marker="o", markersize=2.3, label="Observed"),
        Line2D([0], [0], color=S19_COLORS["seis"], linewidth=1.25,
               marker="o", markersize=2.3, label="Seis-DeepSTPP"),
        Line2D([0], [0], color=S19_COLORS["etas"], linewidth=1.05,
               linestyle=(0, (4, 2)), label="ETAS"),
    ]
    axes[1, 0].legend(
        handles=rate_handles, loc="upper right", ncol=1,
        frameon=True, facecolor="white", edgecolor="#B7B2AC",
        framealpha=0.92, handlelength=1.9, borderaxespad=0.40, fontsize=6.0,
    )
    decomp_handles = [
        Line2D([0], [0], color=S19_COLORS["event"], linewidth=1.05, label="Event-rate term"),
        Line2D([0], [0], color=S19_COLORS["penalty"], linewidth=1.05, label="Integral-penalty term"),
        Line2D([0], [0], color=S19_COLORS["total"], linewidth=1.35, label=r"Temporal IG ($\Delta$TLL)"),
    ]
    axes[2, 0].legend(
        handles=decomp_handles, loc="upper left", ncol=1,
        frameon=True, facecolor="white", edgecolor="#B7B2AC",
        framealpha=0.92, handlelength=2.0, borderaxespad=0.40, fontsize=6.0,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.08, top=0.91)
    fig.savefig(S19_OUTPUT, dpi=600, bbox_inches="tight")
    preview = S19_OUTPUT.with_name(f"{S19_OUTPUT.stem}_preview.png")
    fig.savefig(preview, dpi=220, bbox_inches="tight")
    plt.close(fig)

    for name, cfg in S19_CASES.items():
        summary = s19_summary(cases[name], cfg)
        print(
            f"{cfg['title']}: n={summary['n']:,}, event-rate term={summary['event']:+.3f}, "
            f"integral-penalty term={summary['penalty']:+.3f}, temporal IG={summary['total']:+.3f} nats"
        )
    print(f"Saved Supplementary Figure S19 to {S19_OUTPUT}")
    return preview


def plot_figure_s19():
    """Compare the observed and predicted rates and temporal IG during the two swarms."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = {name: s19_load_case(cfg) for name, cfg in S19_CASES.items()}
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(S19_RC)
        return s19_make_figure(cases)
