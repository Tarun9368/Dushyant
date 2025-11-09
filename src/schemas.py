from typing import Optional
from datetime import datetime, date
from pydantic import BaseModel, Field, validator

class PlayerSchema(BaseModel):
    
    player_id: int
    starttime: datetime
    time_played: float
    coin_in: float
    coin_out: float
    jackpot: float
    win: float
    theo_win: float
    points_earned: float
    credits_used: float
    stat_type: Optional[str]
    gamingdate: date 
    country: Optional[str]
    state: Optional[str]
    city: Optional[str]
    zip: Optional[str]
    label: Optional[str]
    gender: Optional[str]
