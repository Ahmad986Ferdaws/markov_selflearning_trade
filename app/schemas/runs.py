from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CreateRunRequest(BaseModel):
    # extra="forbid": a typo such as "stratgy" used to be ignored and quietly
    # created a baseline run instead of the one asked for.
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["baseline", "agent"] = "baseline"
    ingestion_provider: Literal["yfinance", "dexscreener"] = "yfinance"
    watchlist: list[str] = Field(default_factory=lambda: ["BTC-USD"], min_length=1)
    trade_symbol: str | None = None

    @field_validator("watchlist")
    @classmethod
    def _strip_and_reject_blank_or_duplicate_symbols(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for entry in value:
            symbol = entry.strip()
            if not symbol:
                raise ValueError("watchlist entries must not be blank")
            if not symbol.isprintable():
                # a NUL polled forever and a lone surrogate was a 500 at the insert
                raise ValueError(f"watchlist entry {symbol!a} must contain only printable characters")
            if "," in symbol:
                # the watchlist is stored comma-joined and split on read
                raise ValueError(f"watchlist entry {symbol!r} must not contain a comma")
            if symbol in cleaned:
                raise ValueError(f"watchlist entry {symbol!r} is duplicated")
            cleaned.append(symbol)
        return cleaned

    @field_validator("trade_symbol")
    @classmethod
    def _strip_trade_symbol(cls, value: str | None) -> str | None:
        if value is None:
            return None
        symbol = value.strip()
        if not symbol:
            raise ValueError("trade_symbol must not be blank")
        if not symbol.isprintable():
            raise ValueError(f"trade_symbol {symbol!a} must contain only printable characters")
        if "," in symbol:
            raise ValueError(f"trade_symbol {symbol!r} must not contain a comma")
        return symbol

    # On the model, not in the route: a ValueError here is answered with the
    # HTTPValidationError body the OpenAPI schema documents for a 422 (the
    # route's ApiError answered {"detail": "<string>"} instead).
    @model_validator(mode="after")
    def _trade_symbol_must_be_in_the_watchlist(self) -> "CreateRunRequest":
        if self.trade_symbol is not None and self.trade_symbol not in self.watchlist:
            raise ValueError(
                f"trade_symbol {self.trade_symbol!r} is not in the watchlist — the run "
                "would trade a symbol it never polls (and previously fell back to "
                "MIXING symbols into one equity curve)."
            )
        return self


class RunStatusResponse(BaseModel):
    id: int
    strategy: str
    ingestion_provider: str
    status: str
    watchlist: list[str]
    trade_symbol: str
    cash: float
    position_qty: float
    unrealized_pnl: float
    realized_pnl: float


class TradeRecordResponse(BaseModel):
    id: int
    symbol: str
    intent_action: str
    intent_percentage: float
    enforced_action: str
    enforced_percentage: float
    quantity: float
    execution_price: float
    fees_paid: float
    guard_note: str | None
    created_at: str


class StrategyMetricsResponse(BaseModel):
    """One leg of the legacy comparison replay (mirrors comparison.StrategyMetrics)."""

    name: str
    total_return: float
    annual_sharpe: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    total_costs: float
    guard_interventions: int
    num_closes: int
    regimes_seen: int


class ComparisonResponse(BaseModel):
    """GET /runs/{id}/comparison: baseline vs agent on identical snapshots."""

    report_text: str
    headline_agent_minus_baseline: float
    baseline: StrategyMetricsResponse
    agent: StrategyMetricsResponse
    snapshot_count: int
    sharpe_periods_per_year: float
    warnings: list[str]


class ErrorResponse(BaseModel):
    """The JSON body the web surface returns for an ApiError."""

    detail: str
