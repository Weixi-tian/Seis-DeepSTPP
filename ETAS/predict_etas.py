import json
import logging
import sys
from pathlib import Path

from etas.evaluation import ETASLikelihoodCalculation
from etas import set_up_logger

set_up_logger(level=logging.DEBUG)

config = sys.argv[1]

if __name__ == '__main__':
    # Run from ETAS/ with a config name such as WHITE/WHITE06.
    with open(f"configs/{config}.json", 'r') as f:
        inversion_config = json.load(f)

    with (Path(inversion_config["data_path"]) / "parameters_0.json").open() as f:
        inversion_output = json.load(f)

    calculation = ETASLikelihoodCalculation(inversion_output)

    calculation.prepare(n=1000000)  

    calculation.evaluate_baseline_poisson_model() 
    nll, sll, tll = calculation.evaluate() 
    calculation.store_results(inversion_config['data_path']) 
