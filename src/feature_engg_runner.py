import argparse
import pandas as pd
import os
import yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--property-name", type=str, required=True)
    parser.add_argument("--config-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load static config
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"🔹 Loaded config for property: {args.property_name}")

    # Simulated feature engineering
    data = pd.DataFrame({
        "player_id": [1, 2, 3],
        "coin_in": [100, 200, 150],
        "theo_win": [50, 80, 60],
    })
    data["feature_ratio"] = data["theo_win"] / data["coin_in"]

    output_file = os.path.join(args.output_dir, "features.csv")
    data.to_csv(output_file, index=False)
    print(f"✅ Feature engineering complete. Output: {output_file}")

if __name__ == "__main__":
    main()
