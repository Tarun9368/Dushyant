import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.models import Base

DB_HOST = "black-oak.cza8oi4giig5.eu-north-1.rds.amazonaws.com"
DB_NAME = "postgres"
DB_USER = "postgres"
DB_PASS = "RhxTI7+8"

DB_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}/{DB_NAME}"

# Connection pool reused across Lambda invocations

def init_db():
    engine = create_engine(DB_URL)
    SessionLocal = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    return SessionLocal()