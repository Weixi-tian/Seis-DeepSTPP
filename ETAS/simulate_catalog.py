import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from etas import set_up_logger
from etas.inversion import round_half_up
from etas.simulation import generate_catalog

set_up_logger(level=logging.INFO)
if __name__ == '__main__':
    # Generate a new realization without replacing the catalog used in the paper.
    etas_dir = Path(__file__).resolve().parent
    config_path = etas_dir / "configs/Synthetic/simulate_catalog_config.json"
    with config_path.open() as f:
        simulation_config = json.load(f)

    region = Polygon(np.load(etas_dir / simulation_config["shape_coords"]))
    np.random.seed(simulation_config["seed_for_simulation"])

    synthetic = generate_catalog(
        polygon=region,
        timewindow_start=pd.to_datetime(simulation_config["burn_start"]),
        timewindow_end=pd.to_datetime(simulation_config["end"]),
        parameters=simulation_config["parameters"],
        mc=simulation_config["mc"],
        beta_main=simulation_config["beta"],
        delta_m=simulation_config["delta_m"]
    )

    synthetic.magnitude = round_half_up(synthetic.magnitude, 2) #  round to 0.01
    synthetic.index.name = 'id'
    print("store catalog..")
    primary_start = simulation_config['primary_start']
    fn_store = etas_dir / simulation_config['fn_store']
    fn_store.parent.mkdir(parents=True, exist_ok=True)
    synthetic[["latitude", "longitude", "time", "magnitude"]].query(
        "time>=@primary_start").to_csv(fn_store)
    print("\nDONE!")
