"""Phase C — the LLM agent as a pluggable trading policy.

The agent plugs into the SAME walk-forward engine as every other policy
(`app/services/evaluation.py`). It is just a `callable[[PolicyContext], float]`
that returns a target long/flat exposure in [0, 1]. It only ever sees a
`PolicyContext` (today's regime, the model's forecast of tomorrow, and its own
previous position) — the engine forbids lookahead, so the agent cannot cheat.

Two practical guarantees:

  * **Reproducible & cheap.** Responses are cached by a hash of the exact prompt.
    The forecast is bucketed coarsely (0.05) before it reaches the model, so over
    a whole test window the agent faces only a few UNIQUE contexts (measured:
    about 4 to 17 unique calls per run on the 28 pinned snapshots with stub
    providers, more when the positions vary more) — not one
    call per day. The cache persists to disk: a re-run is free and byte-identical.

  * **Provider-agnostic.** Anthropic (hosted) or Ollama (local), selected by
    config. API keys come from the environment only; nothing is written in code.

SIMULATION ONLY. The agent decides a *paper* exposure — no order ever leaves the
process, no wallet, no key, no real funds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.services.data_cache import atomic_write_text
from app.services.regime import STATE_ORDER

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/agent_cache")

SYSTEM_PROMPT = (
    "You are a disciplined paper-trading decision engine managing ONE long/flat "
    "position on a single asset. Given today's market regime and a model's forecast "
    "of tomorrow's regime, decide today's target exposure.\n"
    'Reply with raw JSON ONLY — no markdown, no prose: '
    '{"position": <number 0.0-1.0>, "reasoning": "<short note>"}\n'
    "position is the fraction of capital held long (1.0 = fully long, 0.0 = flat). "
    "Be cautious in bear or uncertain regimes. Every change in position pays a "
    "trading cost, so avoid needless churn."
)


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #
class LLMProvider:
    """Minimal sync text-completion interface."""

    id = "base"
    model = ""

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def health(self) -> bool:
        """Reachability probe: one real completion request (billed on a hosted
        provider, not counted against max_unique_calls); returns False instead of raising."""
        try:
            self.complete("Reply with the single JSON object {\"ok\": 1}.", "{}")
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("%s provider health check failed: %s", self.id, e)
            return False


class AnthropicProvider(LLMProvider):
    id = "anthropic"

    def __init__(self, model: str, api_key: str, temperature: float = 0.0) -> None:
        self.model = model
        self._api_key = api_key
        self.temperature = temperature
        self._client: Any = None

    def complete(self, system: str, user: str) -> str:
        import anthropic

        if self._client is None:
            # one attempt: the budget is charged once per messages.create, so the SDK must not multiply it
            self._client = anthropic.Anthropic(api_key=self._api_key, max_retries=0)
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=200,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text


class OllamaProvider(LLMProvider):
    id = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.0) -> None:
        self.model = model
        host = host.strip().rstrip("/")
        if "://" not in host:
            # OLLAMA_HOST as the Ollama daemon and CLI write it: host[:port], no scheme
            if ":" not in host:
                host += ":11434"
            host = "http://" + host
        self.host = host
        self.temperature = temperature

    def complete(self, system: str, user: str) -> str:
        import httpx

        resp = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.temperature},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def make_provider(settings: Any) -> LLMProvider | None:
    """Build the configured provider, or None if disabled/unconfigured."""
    name = (getattr(settings, "llm_provider", "none") or "none").strip().lower()
    temp = float(getattr(settings, "agent_temperature", 0.0))
    if name == "anthropic":
        key = getattr(settings, "anthropic_api_key", "") or ""
        if not key:
            logger.warning("llm_provider=anthropic but ANTHROPIC_API_KEY is empty; agent disabled")
            return None
        return AnthropicProvider(getattr(settings, "anthropic_model", "claude-sonnet-4-20250514"), key, temp)
    if name == "ollama":
        return OllamaProvider(
            getattr(settings, "ollama_model", "qwen2.5:7b"),
            getattr(settings, "ollama_host", "http://localhost:11434"),
            temp,
        )
    if name not in ("none", ""):
        logger.warning("unknown llm_provider=%r; agent disabled", name)
    return None


# --------------------------------------------------------------------------- #
# Reproducible response cache
# --------------------------------------------------------------------------- #
class ResponseCache:
    """Prompt-keyed cache. Optionally persisted to a JSON file on disk.

    The key covers the provider id, the model, the system prompt, a non-default
    temperature and the prompt.

    Contamination invariant: this is a PURE map from a hash of the prompt to the
    reply, and nothing else. The key depends only on prompt *content*
    (`_format_context` — today's regime + bucketed forecast + bucketed position),
    never on `day_index`, a timestamp, or anything derived from other days. That
    is what makes it the only sound form of "agentic memory" in a no-lookahead
    evaluation: it can never let day t see anything from day t±k. Do not turn it
    into an accumulating / similarity-retrieval store — `test_agent_invariants`
    guards the day_index half of this.
    """

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self._d: dict[str, str] = {}
        self.hits = 0
        self.misses = 0
        self._unreadable = False    # the file exists but could not be loaded
        self._dirty = False         # a reply was stored since the load or the last save
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                if not isinstance(loaded, dict) or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in loaded.items()
                ):
                    raise ValueError("response cache must map strings to strings")
                self._d = loaded
            except Exception as error:  # noqa: BLE001 - corrupt cache shouldn't kill a run
                logger.warning("response cache %s unreadable (%s); starting empty", self.path, error)
                self._d = {}
                self._unreadable = True

    def contains(self, key: str) -> bool:
        return key in self._d

    def get_or_call(self, key: str, fn: Callable[[], str]) -> str:
        if key in self._d:
            self.hits += 1
            return self._d[key]
        self.misses += 1
        val = fn()
        if not isinstance(val, str):
            raise ValueError("provider response must be text")
        self._d[key] = val
        self._dirty = True
        return val

    def save(self) -> None:
        if not self.path or not (self._dirty or self._unreadable):
            # nothing to write: a replay that stored no reply leaves the disk alone
            return
        if self._unreadable:
            # The file on disk was never loaded: writing over it would destroy
            # replies that may still be recoverable by hand. Keep it aside, once.
            self._unreadable = False
            if self.path.exists():
                kept = self.path.with_name(self.path.name + ".unreadable")
                self.path.replace(kept)
                logger.warning("unreadable response cache kept as %s; saving a new %s",
                               kept, self.path)
        # atomic rename, umask-respecting mode (not tempfile's 0o600)
        atomic_write_text(self.path, json.dumps(self._d, indent=2, sort_keys=True))
        self._dirty = False


# --------------------------------------------------------------------------- #
# Prompt building + parsing
# --------------------------------------------------------------------------- #
def _bucket(x: float, step: float) -> float:
    return round(round(x / step) * step, 4)


def _format_context(ctx: Any) -> dict[str, Any]:
    """Compact, decision-relevant view of the context — coarsely bucketed so that
    near-identical days collapse to the same cached call."""
    p = np.asarray(ctx.p_next, dtype=float).ravel()
    m = min(len(STATE_ORDER), len(p))
    forecast = {STATE_ORDER[i]: _bucket(float(p[i]), 0.05) for i in range(m)}
    nxt = STATE_ORDER[int(np.argmax(p[:m]))] if m else "unknown"
    return {
        "today_regime": ctx.state,
        "forecast_next_regime": forecast,
        "most_likely_next": nxt,
        "current_position": _bucket(float(ctx.prev_pos), 0.1),
    }


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUM = re.compile(_NUMBER)
_POS_KEYS = ("position", "exposure", "target", "target_position", "weight", "allocation")
_LABELED = re.compile(
    r"\b(?:position|exposure|target_position|target|weight|allocation)\s*"
    # after the number: no word char, no ".digit" (0.5.3), no ".." (0..5 — the
    # engine would otherwise backtrack to "0"), no "%" — but a single sentence
    # period ("exposure to 0.8.") is prose, not part of the number
    # (the lookbehind keeps a trailing "." out of the number itself, so "1.."
    # cannot be read as "1." followed by a harmless period)
    r"(?:to|of|at|[:=])?\s*(" + _NUMBER + r")(?<!\.)(?!\w|\.[\d.]|%)(?!\s*[-+/*^=])", re.I,
)


def _parse_position(raw: str, fallback: float) -> tuple[float, str]:
    """Extract a target position in [0, 1] from a model reply, conservatively.

    Returns `(position, tier)` where `tier` is a STABLE tag recording HOW the
    number was recovered — `strict_json`, `salvaged_labeled`,
    `salvaged_single_number`, or `unparseable_hold`. The tier is the honest
    confidence signal: a run dominated by `strict_json` trusted the model
    cleanly; one full of salvage/hold did not. Callers count it (see AgentStats).

    Order of attempts: (1) strict JSON with a recognized key; (2) a labeled value
    in prose ("position: 0.7", "exposure to 0.8"); (3) salvage a bare number ONLY
    when the entire reply is one in-range numeric token — so a stray number that
    precedes the real one (a z-score, a year, a window length) can't be mistaken
    for the position. Anything ambiguous holds the previous position.
    """
    hold = (float(fallback), "unparseable_hold")
    if not isinstance(raw, str):
        return hold
    text = raw.strip()
    # A recognized JSON field with an invalid value is a failed decision;
    # never salvage a number from its reasoning instead.
    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group(0) if m else text)
    except RecursionError:
        return hold
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        # Every recognized key that is present must be valid and, after the
        # clamp, agree: {"position": 0.2, "weight": 0.9} names two candidates,
        # and first-key-wins would pick one by the order of _POS_KEYS.
        found: set[float] = set()
        for key in _POS_KEYS:
            if key in data:
                value = data[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return hold
                try:
                    pos = float(value)
                except OverflowError:
                    return hold
                if not math.isfinite(pos):
                    return hold
                found.add(max(0.0, min(1.0, pos)))
        if len(found) == 1:
            return found.pop(), "strict_json"
        return hold
    # Every labeled value in the reply must agree. "weight 0.6. Position: 0.4."
    # names two candidates, and first-match-wins would take the wrong one now
    # that a sentence period no longer stops the match — ambiguous, so hold.
    labeled = {float(m.group(1)) for m in _LABELED.finditer(text)}
    if labeled:
        if len(labeled) != 1:
            return hold
        pos = labeled.pop()
        if math.isfinite(pos):
            return max(0.0, min(1.0, pos)), "salvaged_labeled"
        return hold
    # Unlabeled salvage is restricted to the entire reply, not one plausible
    # number among dates, risk estimates, or other contextual numbers.
    if _NUM.fullmatch(text):
        pos = float(text)
        if math.isfinite(pos) and 0.0 <= pos <= 1.0:
            return pos, "salvaged_single_number"
    return hold


# --------------------------------------------------------------------------- #
# Policy factory
# --------------------------------------------------------------------------- #
@dataclass
class AgentStats:
    """Per-decision provenance — how each agent position was obtained.

    This is the project's honesty idiom applied to the agent itself: instead of
    a self-asserted accuracy number, we report a MEASURED histogram of where the
    decisions came from. `strict_json` = the model answered cleanly;
    `salvaged_*` = we had to recover the number from messy prose. Four counters
    are holds of the prior position: `unparseable_hold` and `errors` = a reply
    was asked for and nothing usable came back; `budget_holds` and
    `cache_only_holds` = no reply was asked for. A run that is
    mostly salvage/hold is one whose agent row should be read with suspicion.
    """

    errors: int = 0                  # provider call raised -> held prev position
    strict_json: int = 0             # clean JSON with a recognized key
    salvaged_labeled: int = 0        # labeled value recovered from prose
    salvaged_single_number: int = 0  # lone in-range number recovered
    unparseable_hold: int = 0        # nothing usable -> held prev position
    budget_holds: int = 0            # call-budget ceiling reached -> held (fail closed)
    cache_only_holds: int = 0        # cache-only mode, key absent -> held (no live call)

    def tally(self, tier: str) -> None:
        if tier in self.__dataclass_fields__:
            setattr(self, tier, getattr(self, tier) + 1)

    @property
    def decisions(self) -> int:
        """Total agent decisions observed (every parse tier + every hold path)."""
        return (self.strict_json + self.salvaged_labeled
                + self.salvaged_single_number + self.unparseable_hold + self.errors
                + self.budget_holds + self.cache_only_holds)


def build_agent_policy(provider: LLMProvider, cache: ResponseCache | None = None,
                       system: str = SYSTEM_PROMPT, max_unique_calls: int | None = None,
                       cache_only: bool = False) -> Callable[[Any], float]:
    """Return a `fn(PolicyContext) -> float` that asks `provider` for a target
    exposure. Identical (bucketed) contexts are served from `cache`. Any provider
    error or unparseable reply falls back to holding the previous position, so a
    single bad call never corrupts the whole walk-forward.

    Two fail-closed guards on live calls:

      * `max_unique_calls` — hard ceiling on billed provider calls per run. The
        bucketing normally collapses a window to a few unique calls (measured:
        about 4 to 17 per run on the 28 pinned snapshots with stub providers,
        more when the positions vary more); if an asset's
        distribution defeats it, we HOLD rather than fan out on the user's key.
      * `cache_only` — replay mode: serve only what is already in `cache`, never
        call the provider. Any public-facing surface must use this; combined
        with the CLI-only import rule it makes the agent untriggerable.
    """
    cache = cache if cache is not None else ResponseCache()
    stats = AgentStats()

    def policy(ctx: Any) -> float:
        user = json.dumps(_format_context(ctx), sort_keys=True)
        identity = f"{provider.id}|{provider.model}|{system}|{user}"
        # Appended only when non-zero: every key written at the default 0.0
        # stays byte-identical, so existing caches remain valid.
        temperature = float(getattr(provider, "temperature", 0.0))
        if temperature != 0.0:
            identity += f"|temperature={temperature}"
        key = hashlib.sha256(identity.encode()).hexdigest()
        if not cache.contains(key):
            if cache_only:
                stats.cache_only_holds += 1
                return float(ctx.prev_pos)
            if max_unique_calls is not None and cache.misses >= max_unique_calls:
                if stats.budget_holds == 0:
                    logger.warning(
                        "agent call budget (%d unique calls) exhausted -> holding from here on",
                        max_unique_calls,
                    )
                stats.budget_holds += 1
                return float(ctx.prev_pos)
        try:
            raw = cache.get_or_call(key, lambda: provider.complete(system, user))
        except Exception as e:  # noqa: BLE001
            stats.errors += 1
            logger.warning("agent provider error -> holding (%s)", e)
            return float(ctx.prev_pos)
        pos, tier = _parse_position(raw, float(ctx.prev_pos))
        stats.tally(tier)
        return pos

    policy.stats = stats   # type: ignore[attr-defined]
    policy.cache = cache   # type: ignore[attr-defined]
    return policy
