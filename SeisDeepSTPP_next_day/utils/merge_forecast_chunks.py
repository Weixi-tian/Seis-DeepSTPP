"""Merge calendar-year forecast chunk NPZ files into one forecast NPZ.

Run from the SeisDeepSTPP_next_day directory, for example:

    python utils/merge_forecast_chunks.py \
        --config configs/ComCat_M25_1000_1554_power_power_kdedeep_mag2_forecast_1971.yaml \
        --period benchmark
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from run_forecast import load_config, split_period


def merge_forecast_chunks(
    config_path: Path,
    period_name: str,
    n_simulations: int | None = None,
    n_steps: int | None = None,
) -> Path:
    """Merge all expected chunks and return the merged NPZ path."""
    cfg = load_config(config_path)
    period = cfg["periods"][period_name]

    from datetime import datetime, timezone

    period_start = datetime.fromisoformat(period["start"]).replace(tzinfo=timezone.utc)
    period_end = datetime.fromisoformat(period["end"]).replace(tzinfo=timezone.utc)
    chunks = split_period(period_start, period_end)

    if n_simulations is None:
        n_simulations = cfg["model"].get("n_simulations", 1000)
    if n_steps is None:
        n_steps = cfg["model"].get("n_steps", 200)

    output_dir = Path(cfg["paths"].get("output_dir", "outputs/forecast"))
    config_stem = config_path.stem
    suffix = f"simu{n_simulations}_step{n_steps}"

    expected_files = [
        output_dir
        / (
            f"{config_stem}_{period_name}_{start:%Y%m%d}_{end:%Y%m%d}_"
            f"{suffix}.npz"
        )
        for start, end in chunks
    ]

    missing = [path for path in expected_files if not path.is_file()]
    if missing:
        missing_list = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(
            f"Missing {len(missing)} of {len(expected_files)} forecast chunks:\n"
            f"{missing_list}"
        )

    rates_parts = []
    dates_parts = []
    n_cells = None

    for path in expected_files:
        with np.load(path, allow_pickle=False) as data:
            rates = data["rates"]
            dates = data["dates"].astype("U10")

        if rates.ndim != 2 or rates.shape[0] != len(dates):
            raise ValueError(
                f"Invalid rates/dates shapes in {path}: "
                f"rates={rates.shape}, dates={dates.shape}"
            )
        if n_cells is None:
            n_cells = rates.shape[1]
        elif rates.shape[1] != n_cells:
            raise ValueError(
                f"Grid size mismatch in {path}: {rates.shape[1]} != {n_cells}"
            )

        rates_parts.append(rates)
        dates_parts.append(dates)

    rates = np.concatenate(rates_parts, axis=0)
    dates = np.concatenate(dates_parts, axis=0)

    order = np.argsort(dates)
    rates = rates[order]
    dates = dates[order]
    dates_day = dates.astype("datetime64[D]")

    if len(np.unique(dates_day)) != len(dates_day):
        raise ValueError("Duplicate forecast dates found across chunk files")

    expected_dates = np.arange(
        np.datetime64(period_start.date()),
        np.datetime64(period_end.date()),
        dtype="datetime64[D]",
    )
    if not np.array_equal(dates_day, expected_dates):
        missing_dates = np.setdiff1d(expected_dates, dates_day)
        extra_dates = np.setdiff1d(dates_day, expected_dates)
        raise ValueError(
            "Forecast dates do not exactly cover the configured period. "
            f"Missing={missing_dates}, extra={extra_dates}"
        )

    merged_path = output_dir / (
        f"{config_stem}_{period_name}_{suffix}.npz"
    )
    np.savez_compressed(merged_path, rates=rates, dates=dates)

    print(f"Merged chunks: {len(expected_files)}")
    print(f"Rates shape: {rates.shape}")
    print(f"Period: {dates[0]} -> {dates[-1]}")
    print(f"Saved: {merged_path}")
    return merged_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge SeisDeepSTPP forecast chunk NPZ files"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--period", required=True)
    parser.add_argument("--n-simulations", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    args = parser.parse_args()

    merge_forecast_chunks(
        config_path=args.config,
        period_name=args.period,
        n_simulations=args.n_simulations,
        n_steps=args.n_steps,
    )


if __name__ == "__main__":
    main()
