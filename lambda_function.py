import boto3
import json
import os

from src.db import init_db
from src.models import Base
from src import ingestion,preparation,schemas,models
from src.utils.config_loader import load_config

s3 = boto3.client("s3")

def lambda_handler(event, context):

    property_name = os.environ['property']

    config_path = f"properties/{property_name}/config.yaml"
    print("Received event:", json.dumps(event))
    bucket_name = event['Records'][0]['s3']['bucket']['name']
    file_key = event['Records'][0]['s3']['object']['key']

    cfg = load_config(config_path)
    cfg['ingestion']['path'] += bucket_name + "/" + file_key
    
    data = None

    ingested_df = ingestion.run(data, cfg['ingestion'], property_name)
    prepared_df = preparation.run(ingested_df, cfg['preparation'], property_name)
    # prepared_df = prepared_df.head(1)

    # Validate and write prepared_df using schemas and models
    db = init_db()
    valid_records = []
    invalid_count = 0
    Player = models.create_player_model(f"player_data_{property_name}")

    for row in prepared_df.to_dict(orient="records"):
        try:
            # Ensure all keys are strings for Pydantic
            row_str_keys = {str(k): v for k, v in row.items()}
            player = schemas.PlayerSchema(**row_str_keys)
            valid_records.append(Player(**player.dict()))
        except Exception as e:
            invalid_count += 1
            print(f"Invalid row: {row}, Error: {e}")

    if valid_records:
        db.bulk_save_objects(valid_records)
        db.commit()
    db.close()

    return {"statusCode": 200,
            "body": f"Inserted {len(valid_records)} records. Skipped {invalid_count} invalid rows."
            }

# lambda_handler(None, None)