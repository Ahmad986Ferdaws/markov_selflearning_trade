from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: a blank value (`ANTHROPIC_MODEL=`, `POLL_INTERVAL_SECONDS=`)
    # means "not set" and keeps the code default. Without it the documented
    # `cp .env.example .env` quick start set anthropic_model to "" and the
    # Anthropic agent was reported "unreachable" after a call with model="".
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True,
    )

    database_url: str = "sqlite:///./paper_trading.db"
    poll_interval_seconds: int = 15

    regime_symbol: str = "BTC-USD"
    # the bounds the regime code enforces, checked at load so a bad .env fails at
    # startup instead of on every poll of a run
    regime_window: int = Field(default=20, ge=2)
    regime_k: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    # validated: define_states treats anything but "zscore" as absolute mode,
    # so a typo here must fail at startup rather than silently relabel
    regime_mode: Literal["zscore", "absolute"] = "zscore"

    @field_validator("regime_mode", mode="before")
    @classmethod
    def _normalise_regime_mode(cls, value):
        # REGIME_MODE=Absolute / " zscore " are the same knob; typos still fail
        return value.strip().lower() if isinstance(value, str) else value
    regime_bull_thresh: float = Field(default=0.02, allow_inf_nan=False)
    regime_bear_thresh: float = Field(default=-0.02, allow_inf_nan=False, validate_default=True)

    # Only absolute mode reads the thresholds. A field validator on purpose: a
    # model-level error prints the whole input dict, API key included.
    @field_validator("regime_bear_thresh")
    @classmethod
    def _bear_below_bull_in_absolute_mode(cls, value, info):
        bull = info.data.get("regime_bull_thresh")  # absent when it was itself refused
        if info.data.get("regime_mode") == "absolute" and bull is not None and value >= bull:
            raise ValueError("REGIME_BEAR_THRESH must be below REGIME_BULL_THRESH in absolute mode")
        return value

    benchmark_symbol: str = "BTC-USD"

    # Phase A evaluation
    eval_train_frac: float = 0.7
    eval_grid_windows: str = "10,20,30"
    eval_grid_k: str = "0.2,0.35,0.5,0.75"

    # NaN compares False against every intent, so the guard would never fire
    starting_cash: float = Field(default=1000.0, gt=0, allow_inf_nan=False)
    max_allocation_pct: float = Field(default=20.0, gt=0, le=100, allow_inf_nan=False)
    liquidity_floor_usd: float = Field(default=50_000.0, ge=0, allow_inf_nan=False)
    # percent per fill, bounded like the daily engine's own check: a negative
    # rate would make every simulated fill create money
    fee_pct: float = Field(default=0.3, ge=0, lt=100, allow_inf_nan=False)
    slippage_pct: float = Field(default=0.5, ge=0, lt=100, allow_inf_nan=False, validate_default=True)

    # The daily engine also bounds the sum: at 100% or more a sell fills at or
    # below zero and drives cash negative. A field validator on purpose: a
    # model-level error prints the whole input dict, API key included.
    @field_validator("slippage_pct")
    @classmethod
    def _combined_cost_below_100(cls, value, info):
        fee_pct = info.data.get("fee_pct")  # absent when FEE_PCT itself was refused
        if fee_pct is not None and fee_pct + value >= 100:
            raise ValueError("FEE_PCT + SLIPPAGE_PCT must be below 100 percent")
        return value

    anthropic_api_key: str = Field(default="", repr=False)
    anthropic_model: str = "claude-sonnet-4-20250514"

    # Phase C — LLM agent policy (provider switch). Default "none" so evaluate-cli
    # is unchanged unless explicitly enabled. Keys come from the environment only.
    # validated: make_provider treats any other name as "agent disabled", so a
    # typo ran a whole evaluation without the agent that was asked for
    llm_provider: Literal["none", "anthropic", "ollama"] = "none"

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalise_llm_provider(cls, value):
        # LLM_PROVIDER=Ollama / " none " are the same knob; typos still fail
        return value.strip().lower() if isinstance(value, str) else value
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    agent_temperature: float = 0.0
    # Hard ceiling on unique (billed) LLM calls per evaluation run. Bucketing
    # normally collapses a full window to a few unique calls (measured: about
    # 4 to 17 per run on the 28 pinned snapshots with stub providers, more when
    # the positions vary more); if an asset's
    # distribution defeats the bucketing, we fail CLOSED (hold) rather than fan
    # out unbounded network calls on the user's key.
    # ge=0: a negative ceiling used to load and silently mean zero.
    agent_max_calls: int = Field(default=64, ge=0)
    # Replay-only mode: serve ONLY the persisted response cache, never call a
    # live provider. This is what any public-facing surface must use.
    agent_cache_only: bool = False
    # FAIL-CLOSED guard on the LEGACY web surface. Review found that
    # POST /runs {"strategy":"agent"} and GET /runs/{id}/comparison could reach
    # the live Anthropic client (app/services/agent.py) with NO budget ceiling
    # and NO cache — i.e. the agent WAS publicly triggerable on the user's key,
    # violating the project's hard rule. With this False (the default), those
    # paths refuse/skip live agent calls; only a deliberate local opt-in
    # (ALLOW_LEGACY_AGENT_API=true in .env) re-enables them. Opted in, the
    # comparison replay now HAS a ceiling: at most agent_max_calls provider
    # requests per replay (JSON-repair requests included), HOLD past it. It
    # still has no cache and the ceiling is per replay (each GET starts a new
    # one). The POST /runs agent loop is capped per run the same way: at most
    # agent_max_calls provider requests per run, HOLD past it.
    allow_legacy_agent_api: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()


def settings_error_text(error: ValidationError) -> str:
    """One line naming each refused variable and why, for a CLI's error message.

    Never the input value: a variable can hold a key."""
    return "; ".join(f"{'.'.join(map(str, entry['loc'])).upper()}: {entry['msg']}"
                     for entry in error.errors(include_url=False, include_context=False,
                                               include_input=False))
