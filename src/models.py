from sqlalchemy import Column, String, Integer, Float, DateTime, Date
from sqlalchemy.ext.declarative import declarative_base


Base = declarative_base()

def create_player_model(table_name):
    class Player(Base):
        __tablename__ = table_name
        __table_args__ = {'extend_existing': True}

        player_id = Column(Integer, primary_key=True)
        starttime = Column(DateTime, primary_key=True)
        time_played = Column(Float)
        coin_in = Column(Float)
        coin_out = Column(Float)
        jackpot = Column(Float)
        win = Column(Float)
        theo_win = Column(Float)
        points_earned = Column(Float)
        credits_used = Column(Float)
        stat_type = Column(String(50))
        gamingdate = Column(Date)
        country = Column(String(50))
        state = Column(String(50))
        city = Column(String(50))
        zip = Column(String(20))
        label = Column(String(50))
        gender = Column(String(10))

    return Player