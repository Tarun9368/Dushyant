import argparse
import os
import importlib
import time

from src.utils.config_loader import load_config

import warnings
warnings.filterwarnings("ignore")


def run_pipeline(property_name: str = None):

    config_path = os.path.join("properties", property_name, "config.yaml")
    cfg = load_config(config_path)
    data = None
    # Use property name from CLI if provided, otherwise from config
    total_start = time.time()
    for step_name in cfg["pipeline"]:

        print(f"Running step: {step_name}")
        step_start = time.time()
        # Dynamically import module based on step name
        module = importlib.import_module(f"src.{step_name}")
        func = getattr(module, "run")

        step_cfg = cfg.get(step_name, {})
        data = func(data, step_cfg, property_name)
        step_end = time.time()
        print(f"Completed step: {step_name} | Time taken: {step_end - step_start:.2f} seconds")

    total_end = time.time()
    print(f"Total pipeline time: {total_end - total_start:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the pipeline with specified config and property")
    parser.add_argument("--property-name", "-p", help="Override property name from config file")

    args = parser.parse_args()
    run_pipeline(args.property_name)

