import pandas as pd

def run(data, cfg,property_name) -> pd.DataFrame:
    source_type = cfg.get("source_type")

    if source_type == "csv":
        path = cfg["path"]
        df = pd.read_csv(path)
        return df
    
    elif source_type == "s3":
        path = cfg["path"]
        df = pd.read_csv(path)
        return df

    raise ValueError(f"Unsupported source_type: {source_type}")
