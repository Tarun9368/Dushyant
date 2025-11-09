import pandas as pd

def run(data,cfg,property_name) -> pd.DataFrame:
    data = data.copy()
    aliases = cfg.get("aliases", {})
    if aliases:
        data = data.rename(columns=aliases)
    
    required_cols = cfg.get("required_columns", [])
    missing = [col for col in required_cols if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns after preparation: {missing}")
    
    
    data['gamingdate'] = pd.to_datetime(data['gamingdate'])
    data['player_id'] = data['player_id'].astype(int)
    data['month'] = data['gamingdate'].dt.month

    # Sort data by player_id and date
    data.sort_values(by=['player_id', 'gamingdate'],inplace=True)
    
    data = data[required_cols]
    return data