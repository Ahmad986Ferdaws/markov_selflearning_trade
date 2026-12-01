from datetime import datetime

from pydantic import BaseModel, Field


class NormalizedSnapshot(BaseModel):
    symbol: str
    # a NaN/inf quote (halted or delisted ticker) is refused, not stored; 0.0 stays valid
    price: float = Field(allow_inf_nan=False)
    volume: float | None = Field(default=None, allow_inf_nan=False)
    timestamp: datetime
    source: str = "yfinance"

    def truncated_metrics(self) -> dict:
        return {
            "symbol": self.symbol,
            "price": self.price,
            "volume": self.volume,
            "timestamp": self.timestamp.isoformat(),
        }
