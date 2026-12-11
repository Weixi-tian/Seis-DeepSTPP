"""Reproduce Figure 6: Poisson information gain of next-day forecasts.

Score the archived smoothed Seis-DeepSTPP forecast against the CSEP catalog
and read the archived daily Poisson scores for the competing models. Plot
each model's paired-date mean and the three common-date cumulative curves
relative to ETAS-SMOOTHING-V0. Days with no observed earthquakes are retained.
Only the paper's side-by-side layout is exported.
"""

import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPRODUCTION_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_day/results_for_reproduction"
BENCHMARK_DIR = REPRODUCTION_DIR / "CSEP_California_Experiments"
CATALOG_PATH = BENCHMARK_DIR / "data/catalogues/catalogue_2007_2018.obj"
SEIS_SMOOTH_NPZ = (
    REPRODUCTION_DIR / "forecast"
    / "ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_benchmark_simu10000_step10000_smooth_powerlaw2.75km.npz"
)
BENCHMARK_SCORE_DIR = REPRODUCTION_DIR / "Poisson_scores"
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
OUTPUT_STEM = "Fig_6_poisson_information_gain"


STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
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

BENCHMARK_POISSON_CSV = {
    'ETAS_1day': BENCHMARK_SCORE_DIR / 'ETAS_1day_poissonloglik.csv',
    'STEP_1day': BENCHMARK_SCORE_DIR / 'STEP_1day_poissonloglik.csv',
    'ETAS_HWMd2_1day': BENCHMARK_SCORE_DIR / 'ETAS_HWMd2_1day_poissonloglik.csv',
    'ETAS_HWMd3_1day': BENCHMARK_SCORE_DIR / 'ETAS_HWMd3_1day_poissonloglik.csv',
    'ETAS_HW_K3_AVERAGE_Md2_1day': BENCHMARK_SCORE_DIR / 'ETAS_HW_K3_AVERAGE_Md2_1day_poissonloglik.csv',
    'ETAS_HW_K3_AVERAGE_Md3_1day': BENCHMARK_SCORE_DIR / 'ETAS_HW_K3_AVERAGE_Md3_1day_poissonloglik.csv',
}
REFERENCE = 'ETAS_1day'
SEIS_MODEL = 'SeisDeepSTPP_smooth_1day'

# Each comparison is half-open; STEP has no complete coverage in the last two periods.
PERIODS = (
    ("2007-08-01", "2012-10-01", ()),
    ("2013-01-21", "2016-07-01", ("STEP_1day",)),
    ("2016-10-01", "2018-07-01", ("STEP_1day",)),
)

MODEL_COLORS = {
    'ETAS_1day': '#6086A5',
    SEIS_MODEL: '#B66A63',
    'STEP_1day': '#77736E',
    'ETAS_HWMd2_1day': '#3F7F5F',
    'ETAS_HWMd3_1day': '#AE8C43',
    'ETAS_HW_K3_AVERAGE_Md2_1day': '#527B78',
    'ETAS_HW_K3_AVERAGE_Md3_1day': '#6B5F73',
}

DISPLAY_NAMES = {
    'ETAS_1day': 'ETAS-SMOOTHING-V0',
    'STEP_1day': 'STEP',
    'ETAS_HWMd2_1day': 'ETAS-ADAPTIVE-M2',
    'ETAS_HWMd3_1day': 'ETAS-ADAPTIVE-M3',
    'ETAS_HW_K3_AVERAGE_Md2_1day': 'ETAS-HW-KERNEL-M2',
    'ETAS_HW_K3_AVERAGE_Md3_1day': 'ETAS-HW-KERNEL-M3',
    SEIS_MODEL: 'Seis-DeepSTPP',
}
MODEL_LINESTYLES = {
    name: '--' if name.startswith('ETAS_HW_K3') else '-'
    for name in MODEL_COLORS
}

# Keep the displayed Seis forecast first and the ETAS benchmark second.
LEGEND_PRIORITY = {
    DISPLAY_NAMES[SEIS_MODEL]: 0,
    DISPLAY_NAMES["ETAS_1day"]: 1,
}


RATE_FLOOR = 1e-20
POISSON_FLOOR_TERM = float(np.log(RATE_FLOOR))


def floor_log(x):
    # Substitute only nonpositive rates inside the event logarithm.
    x = np.asarray(x, dtype=float)
    return np.log(np.where(x > 0.0, x, RATE_FLOOR))


GR_B = 1.0
MC_CSEP = 3.95
MAGNITUDES = np.round(np.arange(3.95, 8.96, 0.1), 2)

def gr_bin_fractions(magnitudes):
    beta = GR_B * np.log(10.0)
    p_lower = np.exp(-beta * (magnitudes - MC_CSEP))
    p_upper = np.concatenate([np.exp(-beta * (magnitudes[1:] - MC_CSEP)), [0.0]])
    fracs = np.clip(p_lower - p_upper, 0.0, None)
    return fracs / fracs.sum()

MAG_FRACS = gr_bin_fractions(MAGNITUDES)


def validate_daily_scores(df, name):
    df = df.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    if df.index.hasnans:
        raise ValueError(f"{name}: missing or invalid forecast dates")
    if not df.index.is_unique:
        repeated = df.index[df.index.duplicated()].unique().strftime("%Y-%m-%d")
        raise ValueError(f"{name}: duplicate daily scores: {list(repeated[:5])}")
    values = df[["loglik", "n_events"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: non-finite daily scores or event counts")
    counts = values[:, 1]
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError(f"{name}: event counts must be nonnegative integers")
    return df.sort_index()


def load_external_poisson_csv(path):
    df = pd.read_csv(path, parse_dates=['date'])
    required = {'date', 'loglik', 'n_events'}
    if not required.issubset(df.columns):
        raise ValueError(f'{path} must contain {sorted(required)}')
    df = df[['date', 'loglik', 'n_events']].set_index('date')
    return validate_daily_scores(df, Path(path).stem)


def _load_catalogue():
    with CATALOG_PATH.open("rb") as stream:
        catalog = pickle.load(stream)
    times = pd.to_datetime(np.asarray(catalog.get_epoch_times()), unit="ms", utc=True).tz_localize(None)
    cells = np.asarray(catalog.get_spatial_idx(), dtype=int)
    magnitudes = np.asarray(catalog.get_magnitudes(), dtype=float)
    return times, cells, magnitudes


def _score_seis_forecast(catalog_times, catalog_cells, catalog_mags):
    """Compute daily joint Poisson scores from the space-magnitude rates."""
    npz_path = SEIS_SMOOTH_NPZ
    with np.load(npz_path) as z:
        spatial_rates = np.asarray(z['rates'], dtype=float)
        dates = pd.to_datetime(z['dates'].astype(str)).normalize()

    if spatial_rates.ndim != 2:
        raise ValueError(f'Expected (days, spatial cells), got {spatial_rates.shape}')
    if len(dates) != len(spatial_rates) or not dates.is_unique:
        raise ValueError("Seis-DeepSTPP NPZ must contain one rate row per unique date")

    rows = []
    for day, spatial_rate in zip(dates, spatial_rates):
        next_day = day + pd.Timedelta(days=1)
        mask = (catalog_times >= day) & (catalog_times < next_day)

        # Expected counts for each space-magnitude bin.
        lam = spatial_rate[:, None] * MAG_FRACS[None, :]
        ll = -float(lam.sum())
        n_events = 0

        for cidx, mag in zip(catalog_cells[mask], catalog_mags[mask]):
            if cidx < 0 or cidx >= lam.shape[0]:
                ll += POISSON_FLOOR_TERM
                n_events += 1
                continue
            midx = int(np.searchsorted(MAGNITUDES, mag, side='right')) - 1
            midx = max(0, min(midx, lam.shape[1] - 1))
            ll += float(floor_log(lam[cidx, midx]))
            n_events += 1

        if not np.isfinite(ll):
            raise RuntimeError(f'Non-finite Poisson log-likelihood on {day.date()}')
        rows.append((day, ll, n_events))


    daily = pd.DataFrame(rows, columns=["date", "loglik", "n_events"]).set_index("date")
    return validate_daily_scores(daily, SEIS_MODEL)


def _load_model_scores(times, cells, magnitudes):
    scores = {SEIS_MODEL: _score_seis_forecast(times, cells, magnitudes)}
    for name, path in BENCHMARK_POISSON_CSV.items():
        scores[name] = load_external_poisson_csv(path)
    return scores


def align_panel_models(model_data, reference, start, end, excluded=()):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    selected = {}
    for name, df in model_data.items():
        if name in excluded:
            continue
        df = validate_daily_scores(df, name)
        sub = df.loc[(df.index >= start) & (df.index < end)]
        if len(sub):
            selected[name] = sub
    if not selected:
        return {}
    if reference not in selected:
        raise ValueError(f"Reference {reference} has no dates in this panel")

    common_dates = selected[reference].index
    for df in selected.values():
        common_dates = common_dates.intersection(df.index)
    common_dates = common_dates.sort_values()
    if len(common_dates) == 0:
        raise ValueError(f"No common forecast dates between {start.date()} and {end.date()}")

    reference_scores = selected[reference].loc[common_dates]
    aligned = {}
    for name, df in selected.items():
        sub = df.loc[common_dates]
        if not np.array_equal(sub["n_events"].to_numpy(),
                              reference_scores["n_events"].to_numpy()):
            raise ValueError(f"{name}: observed event counts differ from {reference}")
        aligned[name] = pd.DataFrame({
            "model": sub["loglik"],
            "ref": reference_scores["loglik"],
            "n_events": reference_scores["n_events"],
        }, index=common_dates)
    return aligned


def _mean_daily_gains(model_data):
    """Compare each model on the dates it shares with ETAS."""
    ref_df = model_data[REFERENCE]
    mean_rows = []
    for name, scores in model_data.items():
        dates = scores.index.intersection(ref_df.index).sort_values()
        scored, reference = scores.loc[dates], ref_df.loc[dates]
        if not np.array_equal(scored["n_events"], reference["n_events"]):
            raise ValueError(f"{name}: observed event counts differ from {REFERENCE}")
        daily_gain = scored["loglik"] - reference["loglik"]
        mean_rows.append({
            "model": name,
            "start": dates.min(),
            "last_scored_day": dates.max(),
            "n_days": len(dates),
            "cumulative_ig": float(daily_gain.sum()),
            "mean_daily_ig": float(daily_gain.mean()),
        })

    mean_ig = pd.DataFrame(mean_rows).set_index("model")
    model_order = sorted(mean_ig.index, key=lambda name: LEGEND_PRIORITY.get(DISPLAY_NAMES.get(name, name), 2))
    mean_ig = mean_ig.loc[model_order]
    return mean_ig, model_order


def _period_curves(model_data):
    """Normalize cumulative gains by the shared number of scored days."""
    curves = []
    for start, end, excluded in PERIODS:
        aligned = align_panel_models(model_data, REFERENCE, start, end, excluded)
        curves.append({
            name: (joined["model"] - joined["ref"]).cumsum() / len(joined)
            for name, joined in aligned.items()
        })
    return curves


def _sidebar_frame(ax, direction):
    for side, spine in ax.spines.items():
        spine.set_visible(side in {"left", "bottom"})
        spine.set_color("#ABA8A4")
        spine.set_linewidth(0.55)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color="#E2DFDC", linewidth=0.45)
    ax.tick_params(length=2.5, width=0.55, pad=3)


def _sidebar_mean(ax, label_ax, mean_ig):
    gains = mean_ig["mean_daily_ig"]
    short_names = {
        REFERENCE: "ETAS-V0",
        "ETAS_HWMd2_1day": "Adaptive-M2",
        "ETAS_HWMd3_1day": "Adaptive-M3",
        "ETAS_HW_K3_AVERAGE_Md2_1day": "HW-Kernel-M2",
        "ETAS_HW_K3_AVERAGE_Md3_1day": "HW-Kernel-M3",
    }
    lo, hi = min(0.0, gains.min()), max(0.0, gains.max())
    span = max(hi - lo, 0.01)
    _sidebar_frame(ax, "x")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D1CDCA")
        spine.set_linewidth(0.55)
    label_ax.set_axis_off()
    label_ax.set_title("a", loc="left", fontsize=8.5, fontweight="bold", pad=5)

    for i, (name, gain) in enumerate(gains.items()):
        is_seis = name == SEIS_MODEL
        color = MODEL_COLORS[name]
        ax.scatter(gain, i, color=color, s=68 if is_seis else 32,
                   edgecolor="white", linewidth=0.75, zorder=3)
        label_pad = 8 if is_seis else 6
        ax.annotate(f"{gain:.3f}", (gain, i),
                    xytext=(label_pad if gain >= 0 else -label_pad, 0),
                    textcoords="offset points", ha="left" if gain >= 0 else "right",
                    va="center", fontsize=8 if is_seis else 7.3,
                    fontweight="bold" if is_seis else "normal",
                    color="#302E2C" if is_seis else "#565452")
        label_style = dict(xy=(0.02, i), xycoords=label_ax.get_yaxis_transform(),
                           textcoords="offset points", ha="left")
        label_ax.annotate(short_names.get(name, DISPLAY_NAMES[name]),
                          xytext=(0, 1.5), va="bottom",
                          fontsize=7.5, fontweight="bold" if is_seis else "normal",
                          **label_style)
        days = int(mean_ig.loc[name, "n_days"])
        label_ax.annotate(f"{days:,} days", xytext=(0, -1.5), va="top",
                          fontsize=6.7, color="#565452", **label_style)

    ax.axvline(0, linestyle="--", color="#96908B", linewidth=0.65, zorder=2)
    ax.set(xlim=(lo - (0.25 if lo < 0 else 0.09) * span, hi + 0.25 * span),
           ylim=(len(gains) - 0.5, -0.5),
           xlabel=r"Mean daily Poisson IG (nats day$^{-1}$)")
    # Separate rows without drawing horizontal lines through the data points.
    row_edges = np.arange(len(gains) - 1) + 0.5
    ax.set_yticks(row_edges)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.grid(axis="y", color="#EAE8E6", linewidth=0.45)
    label_ax.hlines(row_edges, 0.02, 1.0, transform=label_ax.get_yaxis_transform(),
                    color="#EAE8E6", linewidth=0.45)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def _sidebar_period(ax, period_index, curves, model_order, catalog_times, catalog_mags):
    start, end, _ = PERIODS[period_index]
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    ax.set_title("bcd"[period_index], loc="left", fontsize=8.5, fontweight="bold", pad=5)
    ax.set_title(f"{len(curves[REFERENCE]):,} days", loc="right", fontsize=7,
                 color="#565452", pad=5)
    _sidebar_frame(ax, "y")

    event_mask = ((catalog_times >= t0) & (catalog_times < t1) & (catalog_mags >= 5.0))
    for event_time in catalog_times[event_mask]:
        ax.axvline(event_time, color="#B5AFAB", linewidth=0.4, alpha=0.55, zorder=0)

    handles = []
    for name in model_order:
        if name not in curves:
            continue
        curve = curves[name]
        is_seis = name == SEIS_MODEL
        line, = ax.step(curve.index, curve, where="mid", color=MODEL_COLORS[name],
                        linestyle=MODEL_LINESTYLES[name], linewidth=1.35 if is_seis else 1.0,
                        label=DISPLAY_NAMES[name], zorder=3 if is_seis else 2)
        handles.append(line)

    lo = min(0, min(c.min() for c in curves.values()))
    hi = max(0, max(c.max() for c in curves.values()))
    span = max(hi - lo, 0.01)
    ax.set_ylim(lo - 0.08 * span, hi + 0.14 * span)
    ax.set_xlim(t0, t1)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    tick_months = (1,) if period_index < 2 else (1, 5, 9)
    months = pd.date_range(t0, t1, freq="MS", inclusive="left")
    ax.set_xticks(months[months.month.isin(tick_months)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(handles=handles, loc="upper left", ncols=1, fontsize=7,
              frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
              handlelength=1.75, handletextpad=0.5, borderpad=0.3, labelspacing=0.35)


def _draw_figure(mean_ig, model_order, curves, catalog_times, catalog_mags):
    fig_sidebar = plt.figure(figsize=np.array([216, 162]) / 25.4, layout="constrained", dpi=170)
    sidebar_grid = fig_sidebar.add_gridspec(3, 2, width_ratios=(2.2, 2.65), wspace=0.08, hspace=0.05)
    mean_grid = sidebar_grid[:, 0].subgridspec(1, 2, width_ratios=(0.85, 2.20), wspace=0.02)
    mean_label_ax = fig_sidebar.add_subplot(mean_grid[0, 0])
    mean_dot_ax = fig_sidebar.add_subplot(mean_grid[0, 1], sharey=mean_label_ax)
    _sidebar_mean(mean_dot_ax, mean_label_ax, mean_ig)
    sidebar_axes = [fig_sidebar.add_subplot(sidebar_grid[i, 1]) for i in range(3)]
    for i, ax in enumerate(sidebar_axes):
        _sidebar_period(ax, i, curves[i], model_order, catalog_times, catalog_mags)
    sidebar_axes[1].set_ylabel("Cumulative Poisson IG / scored days\n" r"(nats day$^{-1}$)")
    sidebar_axes[-1].set_xlabel("Date")
    return fig_sidebar


def plot_poisson_information_gain():
    """Write just the final Figure 6 layout as PNG and PDF."""
    times, cells, magnitudes = _load_catalogue()
    models = _load_model_scores(times, cells, magnitudes)
    mean_ig, model_order = _mean_daily_gains(models)
    curves = _period_curves(models)

    # Arial may be available on the Windows host but not registered by WSL.
    # On other systems Matplotlib uses its installed fonts and the listed fallbacks.
    for filename in ("arial.ttf", "arialbd.ttf"):
        path = Path("/mnt/c/Windows/Fonts") / filename
        if path.is_file():
            font_manager.fontManager.addfont(str(path))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUTPUT_DIR / f"{OUTPUT_STEM}.png"
    pdf = png.with_suffix(".pdf")
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(STYLE)
        fig = _draw_figure(mean_ig, model_order, curves, times, magnitudes)
        try:
            fig.savefig(png, dpi=600)
            fig.savefig(pdf)
        finally:
            plt.close(fig)
    print("Saved:", png)
    print("Vector PDF:", pdf)
    return png
