#!/usr/bin/env python3
# -*- coding: utf-8 -*-

###############################################################################
# simulation of catalog continuation (for forecasting)
#
# as described by Mizrahi et al., 2021
# Leila Mizrahi, Shyam Nandan, Stefan Wiemer;
# Embracing Data Incompleteness for Better Earthquake Forecasting.
# Journal of Geophysical Research: Solid Earth.
# doi: https://doi.org/10.1029/2021JB022379
###############################################################################


import json
import logging, sys
from pathlib import Path

from etas import set_up_logger
sys.path.append('etas/')
from etas.inversion import ETASParameterCalculation
from etas.simulation import ETASSimulation
from datetime import datetime, timedelta

set_up_logger(level=logging.INFO)

if __name__ == '__main__':
    # Run from ETAS/ with a config name such as WHITE/WHITE06 and a day offset.
    config_name = sys.argv[1]
    with open(f'configs/{config_name}.json', 'r') as f:
        config = json.load(f)

    days_from_start = int(sys.argv[2])
    

    output_dir = Path(config['data_path'])
    fn_inversion_output = output_dir / 'parameters_0.json'
    fn_store_simulation = str(output_dir / f'day_{Path(config_name).name}.csv')
    forecast_duration = 1

    # load output from inversion
    with open(fn_inversion_output, 'r') as f:
        inversion_output = json.load(f)
    
    inversion_output['three_dim']=False
    inversion_output['space_unit_in_meters']=False 

    # Set day of forecast
    inversion_output['timewindow_end'] = (datetime.strptime(inversion_output['timewindow_end'], '%Y-%m-%d %H:%M:%S')+timedelta(days=days_from_start)).strftime('%Y-%m-%d %H:%M:%S')
    

    etas_inversion_reload = ETASParameterCalculation.load_calculation(
        inversion_output) 

    # initialize simulation
    simulation = ETASSimulation(etas_inversion_reload) 
    simulation.prepare() 

    # simulate and store one catalog
    simulation.simulate_to_csv(fn_store_simulation, forecast_duration, n_simulations = 10000,i_start=0)
