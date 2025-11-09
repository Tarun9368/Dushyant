# src/outputs.py
import pandas as pd

def run(data, cfg: dict, context: dict):
    """
    cfg (examples):
      - { format: parquet, path: "outputs/property_A/result.parquet" }
      - { format: csv, path: "outputs/property_A/result.csv" }
      - { format: postgres, conn_str: "...", table: "predictions", if_exists: "append" }
    """
    df = data
    # Support single sink dict or list of sinks
    sinks = cfg if isinstance(cfg, list) else [cfg]

    for out in sinks:
        fmt = out.get("format", "parquet")
        if fmt == "parquet":
            df.to_parquet(out["path"], index=False)
        elif fmt == "csv":
            df.to_csv(out["path"], index=False)
        elif fmt == "postgres":
            try:
                from sqlalchemy import create_engine
            except Exception as e:
                raise RuntimeError("SQLAlchemy is required for postgres output") from e
            engine = create_engine(out["conn_str"])()
