import os
import yaml

def load_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    # minimal validation
    if "pipeline" not in cfg or not isinstance(cfg["pipeline"], list):
        raise ValueError("Config must include 'pipeline' as a list of steps.")
    return cfg
