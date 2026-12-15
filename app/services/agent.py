"""Claude agent — strict JSON contract."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from app.config import Settings
from app.schemas.agent import AgentDecision
from app.services.regime import RegimeFeature

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a paper trading decision engine. Respond with raw JSON only — no markdown, no backticks, no prose.
Schema: {"action": "BUY"|"SELL"|"HOLD", "percentage": 0-100, "reasoning": "short data-backed note"}
Use HOLD when uncertain. percentage is the percent (0-100) of cash (BUY) or of the position (SELL) to use."""


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return m.group(0) if m else text


def parse_decision(raw: str) -> AgentDecision:
    cleaned = _strip_fences(raw)
    data = json.loads(cleaned)
    return AgentDecision.model_validate(data)


async def get_agent_decision(
    metrics: dict[str, Any],
    feature: RegimeFeature,
    symbol: str,
    settings: Settings,
    request_budget: Callable[[], bool] | None = None,
) -> AgentDecision:
    """``request_budget``, when given, is asked before EACH provider request (the
    repair included); False means that request is not made and the answer is HOLD.
    """
    if not settings.anthropic_api_key:
        logger.warning("No ANTHROPIC_API_KEY; falling back to HOLD")
        return AgentDecision(action="HOLD", percentage=0, reasoning="missing API key")
    if settings.agent_cache_only:
        logger.warning("AGENT_CACHE_ONLY is set; the legacy agent has no cache, holding")
        return AgentDecision(action="HOLD", percentage=0,
                             reasoning="AGENT_CACHE_ONLY is set and the legacy agent has no "
                                       "response cache (fail-closed)")
    if request_budget is not None and not request_budget():
        return AgentDecision(action="HOLD", percentage=0,
                             reasoning="agent call budget exhausted (fail-closed)")

    user_payload = {
        "symbol": symbol,
        "metrics": metrics,
        "regime": {"state": feature.state, "p_next": feature.p_next},
    }

    try:
        import anthropic

        # one attempt: the budget is charged once per messages.create, so the SDK must not multiply it
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key, max_retries=0)
        message = await client.messages.create(
            model=settings.anthropic_model,
            max_tokens=256,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(user_payload)}],
        )
        raw = message.content[0].text
        try:
            return parse_decision(raw)
        except Exception as error:
            if request_budget is not None and not request_budget():
                return AgentDecision(action="HOLD", percentage=0,
                                     reasoning="agent call budget exhausted before repair (fail-closed)")
            logger.warning("agent reply did not parse (%s); requesting one repair", error)
            repair = await client.messages.create(
                model=settings.anthropic_model,
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": json.dumps(user_payload)},
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Invalid JSON. Reply with valid JSON only matching the schema."},
                ],
            )
            return parse_decision(repair.content[0].text)
    except Exception as e:
        logger.exception("agent call failed")
        return AgentDecision(action="HOLD", percentage=0, reasoning=f"agent error: {e}")


def get_agent_decision_sync(
    metrics: dict[str, Any],
    feature: RegimeFeature,
    symbol: str,
    settings: Settings,
    request_budget: Callable[[], bool] | None = None,
) -> AgentDecision:
    """Sync path for comparison replay (no running event loop).

    ``request_budget``, when given, is asked before EACH provider request (the
    repair included); False means that request is not made and the answer is HOLD.
    """
    if not settings.anthropic_api_key:
        return AgentDecision(action="HOLD", percentage=0, reasoning="missing API key")
    if settings.agent_cache_only:
        return AgentDecision(action="HOLD", percentage=0,
                             reasoning="AGENT_CACHE_ONLY is set and the legacy agent has no "
                                       "response cache (fail-closed)")
    if request_budget is not None and not request_budget():
        return AgentDecision(action="HOLD", percentage=0,
                             reasoning="agent call budget exhausted (fail-closed)")

    user_payload = {
        "symbol": symbol,
        "metrics": metrics,
        "regime": {"state": feature.state, "p_next": feature.p_next},
    }
    try:
        import anthropic

        # one attempt: the budget is charged once per messages.create, so the SDK must not multiply it
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key, max_retries=0)
        message = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=256,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(user_payload)}],
        )
        raw = message.content[0].text
        try:
            return parse_decision(raw)
        except Exception as error:
            if request_budget is not None and not request_budget():
                return AgentDecision(action="HOLD", percentage=0,
                                     reasoning="agent call budget exhausted before repair (fail-closed)")
            logger.warning("agent reply did not parse (%s); requesting one repair", error)
            repair = client.messages.create(
                model=settings.anthropic_model,
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": json.dumps(user_payload)},
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Invalid JSON. Reply with valid JSON only matching the schema."},
                ],
            )
            return parse_decision(repair.content[0].text)
    except Exception as e:
        logger.exception("agent sync call failed")
        return AgentDecision(action="HOLD", percentage=0, reasoning=f"agent error: {e}")
