"""The legacy agent's system prompt states percentage in one unit: percent 0-100.

app/services/agent.py gave the schema as `"percentage": 0-100` and then called
the same number a "fraction". A model that followed the second sentence would
reply 0.2 for 20%, which AgentDecision accepts (it is in range) and the ledger
books as 0.2% of cash. docs/04-agent-contract.md also says 0-100.
"""

from __future__ import annotations

from app.services import agent as agent_service


def test_the_legacy_prompt_never_calls_percentage_a_fraction():
    assert "fraction" not in agent_service.SYSTEM_PROMPT


def test_the_legacy_prompt_says_percent_0_to_100():
    assert "percent (0-100)" in agent_service.SYSTEM_PROMPT


def test_the_legacy_prompt_schema_line_still_says_0_to_100():
    schema_lines = [line for line in agent_service.SYSTEM_PROMPT.splitlines()
                    if line.startswith("Schema:")]
    assert len(schema_lines) == 1
    assert '"percentage": 0-100' in schema_lines[0]
