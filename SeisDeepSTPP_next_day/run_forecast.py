"""
Generate pyCSEP daily GriddedForecast objects using SeisDeepSTPP simulation.

Usage
-----
python run_forecast.py forecast --period test --config configs/TEST.yaml
"""

from __future__ import annotations

import logging 
import pickle
import argparse
from pathlib import Path
from datetime import datetime, timezone

import yaml

logging.basicConfig(
    format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def split_period(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """Split [start, end) at calendar-year boundaries."""
    boundaries = [start]

    year = start.year +1
    boundary = datetime(year, 1, 1, tzinfo=start.tzinfo)
    while boundary < end:
        boundaries.append(boundary)
        year +=1
        boundary = datetime(year, 1, 1, tzinfo=start.tzinfo)
    boundaries.append(end)
    return list(zip(boundaries[:-1], boundaries[1:]))



def cmd_forecast(args):
    import numpy as np

     # ---- lazy imports so top-level is fast ---------------------------------
    from model.model_loader import SeisDeepSTPPLoader
    from model.catalog import load_catalog, catalog_centroid
    from model.grid import build_grid
    from model.forecast import build_rates_array, rates_to_forecast_series

    # construct the ouput path same with the config file
    config_path = Path(args.config)
    config_stem = config_path.stem

    # load parameters
    cfg = load_config(config_path)
    period = cfg["periods"][args.period]
    period_start = datetime.fromisoformat(period["start"]).replace(tzinfo = timezone.utc)
    period_end = datetime.fromisoformat(period["end"]).replace(tzinfo = timezone.utc)

    if args.chunk_index is None:
        start = period_start
        end = period_end
    else:
        chunks = split_period(period_start,period_end)
        start,end = chunks[args.chunk_index]
        logger.info("Selected chunk %d/%d: %s -> %s",
        args.chunk_index + 1, len(chunks), start.date(),end.date())

    n_history = cfg["model"].get("n_history") or None 
    n_simulations = args.n_simulations or cfg["model"].get("n_simulations", 1000) # default 1000
    n_steps = args.n_steps or cfg["model"].get("n_steps", 200) #default 200
    seed = cfg["model"].get("seed",42)
    n_jobs = args.n_jobs

    paths = cfg["paths"]
    checkpoints_path = Path(paths.get("checkpoint") or paths.get("checkpoints"))
    output_dir = Path(args.output_dir or paths.get("output_dir", "outputs/forecast"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.chunk_index is None:
        run_stem = f"{config_stem}_{args.period}_simu{n_simulations}_step{n_steps}"
    else:
        run_stem = f"{config_stem}_{args.period}_{start:%Y%m%d}_{end:%Y%m%d}_simu{n_simulations}_step{n_steps}"
    npz_path = output_dir / f"{run_stem}.npz"
    pkl_path = output_dir / f"{run_stem}.pkl"

    # ---- catalog -----------------------------------------------------------
    logger.info("Using ComCat")
    catalog = load_catalog()

    center_lat, center_lon = catalog_centroid(catalog)
    logger.info("Catalog centroid: lat=%.4f lon=%.4f", center_lat, center_lon)

    # ---- grid --------------------------------------------------------------
    grid = build_grid(center_lat, center_lon)
    logger.info("Grid: %d cells", len(grid["x_km"]))

    # ---- model -------------------------------------------------------------
    loader = SeisDeepSTPPLoader.from_checkpoint(checkpoints_path, device="cpu")
    if n_history is None:
        n_history = loader.seq_len
        logger.info("n_history defaulted to seq_len=%d", n_history)
 
    # ---- forecast ----------------------------------------------------------
    logger.info(
        "Forecasting %s -> %s  sims=%d  steps=%d  jobs=%d",
        start.date(), end.date(), n_simulations, n_steps, n_jobs,
    )
    rates, days = build_rates_array(
        loader=loader,
        catalog=catalog,
        start_date=start,
        end_date=end,
        n_history=n_history,
        grid=grid,
        name=cfg["model"]["name"],
        n_simulations=n_simulations,
        n_steps=n_steps,
        verbose=True,
        n_jobs=n_jobs,
        seed=seed,
    )

    # ---- save NPZ (rates + dates) — always written, memory-safe -----------
    date_strs = np.array([d.strftime("%Y-%m-%d") for d in days])
    np.savez_compressed(npz_path, rates=rates, dates=date_strs)
    logger.info("Saved rates NPZ (%d days) -> %s", len(days), npz_path)

    # ---- save GriddedForecast pkl ----------------------------------------
    if not args.npz_only:
        logger.info("Building GriddedForecast series")
        series = rates_to_forecast_series(rates, days, grid, cfg["model"]["name"])
        with open(pkl_path, "wb") as f:
            pickle.dump(series, f, protocol=4)
        logger.info("Saved %d forecasts -> %s", len(series), pkl_path)
    else:
        logger.info("--npz-only: skipping GriddedForecast pkl")


def main():
    parser = argparse.ArgumentParser(description="SeisDeepSTPP -> CSEP daily forecasts")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("forecast", help="Generate a forecast series")
    p.add_argument("--period", required=True, help="Period key from config")
    p.add_argument("--config", default="configs/TEST.yaml")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--n-simulations", type=int, default=None)
    p.add_argument("--n-steps", type=int, default=None)
    p.add_argument("--npz-only", action="store_true")
    p.add_argument("--output-dir", type=Path, help="Override the configured forecast output directory")
    p.add_argument("--chunk-index", type= int, default=None,help="Calendar-year chunk index within the selected period")

    args = parser.parse_args()
    if args.command == "forecast":
        cmd_forecast(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
