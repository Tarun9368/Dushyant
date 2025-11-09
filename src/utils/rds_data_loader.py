import pandas as pd
from sqlalchemy import text
from src.db import create_engine, DB_URL

def read_rds_table(table: str) -> pd.DataFrame:
	"""
	Reads data from an AWS RDS PostgreSQL table using SQLAlchemy and returns a pandas DataFrame.
	If query is None, selects all rows from the table.
	Uses the engine and DB_URL from db.py.
	"""
	engine = create_engine(DB_URL)
	query = f"SELECT * FROM {table}" 
	
	with engine.connect() as conn:
		df = pd.read_sql_query(text(query), conn)
	return df
