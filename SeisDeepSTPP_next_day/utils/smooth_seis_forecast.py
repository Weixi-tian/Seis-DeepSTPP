"""Smooth SeisDeepSTPP daily gridded forecast rates.

Differences from Sam's production ``smooth_rates.py``
-----------------------------------------------------
1. The SeisDeepSTPP grid is rebuilt with this repository's ``load_catalog``,
   ``catalog_centroid``, and ``model.grid.build_grid`` functions. Sam's missing
   ``scripts.average_replicates._build_grid_and_b`` helper is not used.
2. The input is this repository's spatial NPZ format: ``rates`` has shape
   ``(n_days, n_cells)`` and follows the exact cell order returned by
   ``model.grid.build_grid``.
3. The default is a power-law smoother with bandwidth ``d = 2.75 km``.
   This is post-processing and is separate from the
   trained model's power-law triggering kernel.
4. NPZ smoothing does not require ``b_target``. Magnitude-bin construction is
   left to this repository's forecast/evaluation code.
5. The final ``rates @ S`` multiplication is evaluated in blocks of forecast
   days to reduce peak memory. This does not change the smoothing formula.
6. Sam's future bandwidth-tuning method is exposed through
   ``--replicate-glob`` instead of a separate project-specific tuning script.

The smoothing mathematics in ``kernel_smoothing.py`` is kept the same as
Sam's implementation. Each source-cell row of the smoothing matrix sums to
one, so ``smoothed = rates @ S`` redistributes each day's spatial rate without
changing its total, apart from floating-point round-off.

Current use (run from ``SeisDeepSTPP_next_day``)::

    python utils/smooth_seis_forecast.py

Equivalent explicit command::

    python utils/smooth_seis_forecast.py \
        --in-npz outputs/forecast/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_benchmark_simu10000_step10000.npz \
        --kernel powerlaw --bandwidth-km 2.75

The output path is generated automatically by default and ends in
``_smooth_powerlaw2.75km.npz``. The raw forecast is never overwritten.

Future bandwidth tuning with independent seed replicates::

    python utils/smooth_seis_forecast.py \
        --in-npz outputs/forecast/forecast_average.npz \
        --replicate-glob 'outputs/forecast/replicates/*_seed*.npz' \
        --bandwidths 1,1.5,2,3,4,5,7,10

At least three replicate files with identical dates and grids are required.
No observed earthquake catalogue is used by this tuning criterion.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from model.catalog import catalog_centroid, load_catalog
from model.grid import build_grid
from utils.kernel_smoothing import build_smoother, cv_score, pairwise_sq_dist


DEFAULT_INPUT = (
    SIMULATION_DIR
    / "outputs"
    / "forecast"
    / (
        "ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971_"
        "benchmark_simu10000_step10000.npz"
    )
)


def build_forecast_grid() -> dict:
    """Rebuild the exact grid/projection used by ``run_forecast.py``."""
    catalog = load_catalog()
    center_lat, center_lon = catalog_centroid(catalog)
    grid = build_grid(center_lat, center_lon)
    print(
        f"Grid: {len(grid['x_km'])} cells; projection centre "
        f"lat={center_lat:.6f}, lon={center_lon:.6f}"
    )
    return grid


def default_output_path(input_path: Path, kernel: str, bandwidth_km: float) -> Path:
    """Return a descriptive output path next to the raw input NPZ."""
    bandwidth_label = f"{bandwidth_km:g}"
    suffix = f"_smooth_{kernel}{bandwidth_label}km"
    return input_path.with_name(f"{input_path.stem}{suffix}.npz")


def load_rates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate a SeisDeepSTPP spatial forecast NPZ."""
    with np.load(path, allow_pickle=False) as data:
        if "rates" not in data or "dates" not in data:
            raise ValueError(f"{path} must contain 'rates' and 'dates'")
        rates = data["rates"].astype(np.float32)
        dates = data["dates"].astype("U10")

    if rates.ndim != 2:
        raise ValueError(f"Expected rates with shape (days, cells), got {rates.shape}")
    if rates.shape[0] != len(dates):
        raise ValueError(
            f"rates/dates length mismatch: {rates.shape[0]} != {len(dates)}"
        )
    if np.any(rates < 0) or not np.all(np.isfinite(rates)):
        raise ValueError("Forecast rates must be finite and non-negative")
    return rates, dates


def tune_bandwidth(
    pattern: str,
    d2: np.ndarray,
    n_cells: int,
    kernel: str,
    bandwidths: list[float],
    day_stride: int,
) -> float:
    """Use Sam's leave-one-seed-replicate-out criterion to select bandwidth."""
    files = [Path(path) for path in sorted(glob.glob(pattern))]
    if len(files) < 3:
        raise ValueError(
            f"Bandwidth tuning needs at least 3 seed replicates; found "
            f"{len(files)} matching {pattern!r}"
        )

    reference_dates = None
    replicates = []
    for path in files:
        rates, dates = load_rates(path)
        if rates.shape[1] != n_cells:
            raise ValueError(
                f"{path} has {rates.shape[1]} cells, expected {n_cells}"
            )
        if reference_dates is None:
            reference_dates = dates
        elif not np.array_equal(dates, reference_dates):
            raise ValueError(
                f"{path} dates differ from {files[0]}; replicates must cover "
                "identical forecast days"
            )
        replicates.append(rates[::day_stride])

    reps = np.stack(replicates).astype(np.float32)
    print(
        f"Tuning: {len(files)} replicates x {reps.shape[1]} days x "
        f"{reps.shape[2]} cells (day stride {day_stride})"
    )

    results = []
    for bandwidth in bandwidths:
        smoother = build_smoother(d2, kernel, bandwidth)
        score = cv_score(reps, smoother)
        results.append((bandwidth, score))
        score_label = "-inf" if not np.isfinite(score) else f"{score:.6e}"
        print(f"  {kernel} bandwidth={bandwidth:g} km: cv-score={score_label}")

    finite = [(bandwidth, score) for bandwidth, score in results if np.isfinite(score)]
    if not finite:
        raise RuntimeError("No candidate bandwidth produced a finite CV score")

    best_bandwidth, best_score = max(finite, key=lambda result: result[1])
    print(
        f"Selected {kernel} bandwidth={best_bandwidth:g} km "
        f"(cv-score={best_score:.6e})"
    )
    return best_bandwidth


def smooth_rates(
    rates: np.ndarray,
    smoother: np.ndarray,
    day_block: int,
) -> np.ndarray:
    """Apply Sam's ``rates @ S`` operation in day blocks to limit peak memory."""
    smoothed = np.empty_like(rates, dtype=np.float32)
    for start in range(0, len(rates), day_block):
        end = min(start + day_block, len(rates))
        smoothed[start:end] = rates[start:end] @ smoother
        print(f"Smoothed days {start + 1}-{end} of {len(rates)}", flush=True)
    return smoothed


def parse_bandwidths(value: str) -> list[float]:
    """Parse a comma-separated list of positive bandwidths in kilometres."""
    bandwidths = [float(item) for item in value.split(",")]
    if not bandwidths or any(bandwidth <= 0 for bandwidth in bandwidths):
        raise argparse.ArgumentTypeError("bandwidths must be positive numbers")
    return bandwidths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smooth SeisDeepSTPP forecast rates using Sam's kernel method"
    )
    parser.add_argument("--in-npz", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=None,
        help="Default: input filename plus _smooth_<kernel><bandwidth>km",
    )
    parser.add_argument(
        "--kernel", choices=["gaussian", "powerlaw"], default="powerlaw"
    )
    parser.add_argument(
        "--bandwidth-km",
        type=float,
        default=2.75,
        help="Fixed bandwidth in km (default: %(default)s)",
    )
    parser.add_argument(
        "--replicate-glob",
        default=None,
        help="Optional quoted glob of independent seed-replicate NPZ files",
    )
    parser.add_argument(
        "--bandwidths",
        type=parse_bandwidths,
        default=parse_bandwidths("1,1.5,2,3,4,5,7,10"),
        help="Candidate bandwidths used with --replicate-glob",
    )
    parser.add_argument(
        "--day-stride",
        type=int,
        default=1,
        help="Use every Nth day while tuning (default: every day)",
    )
    parser.add_argument(
        "--day-block",
        type=int,
        default=64,
        help="Number of forecast days per matrix-multiplication block",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the input and grid without constructing the dense smoother",
    )
    args = parser.parse_args()

    if args.bandwidth_km <= 0:
        parser.error("--bandwidth-km must be positive")
    if args.day_stride <= 0:
        parser.error("--day-stride must be positive")
    if args.day_block <= 0:
        parser.error("--day-block must be positive")

    input_path = args.in_npz.resolve()
    rates, dates = load_rates(input_path)
    grid = build_forecast_grid()
    n_cells = len(grid["x_km"])
    if rates.shape[1] != n_cells:
        raise ValueError(
            f"NPZ has {rates.shape[1]} cells but the SeisDeepSTPP grid has "
            f"{n_cells}; the NPZ and reconstructed grid are incompatible"
        )

    print(
        f"Input: {input_path}\n"
        f"Rates: {rates.shape[0]} days x {rates.shape[1]} cells; "
        f"dates {dates[0]} to {dates[-1]}"
    )
    if args.check_only:
        print("Input/grid validation passed; no smoothing output was written.")
        return

    print("Building pairwise squared-distance matrix...")
    d2 = pairwise_sq_dist(grid["x_km"], grid["y_km"])

    bandwidth_km = args.bandwidth_km
    if args.replicate_glob:
        bandwidth_km = tune_bandwidth(
            args.replicate_glob,
            d2,
            n_cells,
            args.kernel,
            args.bandwidths,
            args.day_stride,
        )

    print(
        f"Building {args.kernel} smoother with bandwidth={bandwidth_km:g} km..."
    )
    smoother = build_smoother(d2, args.kernel, bandwidth_km)
    del d2

    raw_daily_totals = rates.sum(axis=1, dtype=np.float64)
    zero_fraction_before = float(np.mean(rates == 0))
    smoothed = smooth_rates(rates, smoother, args.day_block)
    smoothed_daily_totals = smoothed.sum(axis=1, dtype=np.float64)
    zero_fraction_after = float(np.mean(smoothed == 0))
    relative_total_drift = float(
        np.max(
            np.abs(smoothed_daily_totals - raw_daily_totals)
            / np.maximum(raw_daily_totals, 1e-30)
        )
    )

    output_path = args.out_npz
    if output_path is None:
        output_path = default_output_path(input_path, args.kernel, bandwidth_km)
    output_path = output_path.resolve()
    if output_path == input_path:
        raise ValueError("Refusing to overwrite the raw forecast NPZ")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        rates=smoothed,
        dates=dates,
        smoothing_kernel=np.asarray(args.kernel),
        smoothing_bandwidth_km=np.asarray(bandwidth_km, dtype=np.float32),
    )

    print(f"Zero entries before: {100.0 * zero_fraction_before:.4f}%")
    print(f"Zero entries after:  {100.0 * zero_fraction_after:.4f}%")
    print(f"Maximum per-day total-rate drift: {relative_total_drift:.3e}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
