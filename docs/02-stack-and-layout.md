# Stack & target layout

> **Status:** the `dexscreener` mode described below was never built. The provider is a stub (`app/services/ingestion.py`) and `POST /runs` refuses it with a 400; yfinance is the only working ingestion path. See [STATUS](STATUS.md), Open decisions. The tree below is the original target layout: `tests/` lives at the repository root, not inside `app/`.

## Stack

- **Python 3.11+**
- **FastAPI** — async, application-factory pattern (`create_app`)
- **httpx.AsyncClient** for outbound HTTP to DEX Screener when that provider is enabled
- **yfinance** for historical and live quote pulls (Phase 0 default; Phase 1 `yfinance` mode)
- **SQLite** first (zero-setup, fast to demo), behind a repository interface so it can be swapped to Postgres later without touching business logic
- **Pydantic v2** for all request/response/config models
- **Anthropic API** (Claude) as the LLM — model + key from env
- **numpy / pandas** for regime math
- **pytest** for tests

## Conventions

- Use dependency injection for DB sessions and external clients.
- Keep route handlers thin; business logic lives in `services/`.
- Override `get_db` and mock http + agent clients in tests.
- **Ingestion** implements a small provider interface (`yfinance` | `dexscreener`); config selects mode per run.

## Target directory layout

```text
app/
|-- main.py            # create_app factory, router registration, lifespan
|-- config.py          # Settings: API keys, poll interval, ingestion provider, regime window
|-- dependencies.py    # DB session, http client, agent client providers
|-- exceptions.py      # ApiError + handlers
|-- api/routes/
|   |-- health.py
|   |-- runs.py        # start/stop a run, list trades, fetch comparison report
|-- services/
|   |-- ingestion.py   # pluggable: yfinance (default) + optional DEX Screener
|   |-- regime.py      # Markov transition matrix, walk-forward, signal  <-- PHASE 0
|   |-- agent.py       # Claude call, strict JSON parsing, retry/repair
|   |-- guards.py      # hardcoded risk rules — AGENT CANNOT OVERRIDE
|   |-- ledger.py      # paper trading: cash, positions, fills, PnL
|   |-- baseline.py    # non-LLM regime strategy (the benchmark)
|   |-- comparison.py  # run both strategies, compute metrics, build report
|-- models/            # SQLAlchemy models: Run, Trade, Snapshot
|-- schemas/           # Pydantic models, incl. the AgentDecision contract
`-- tests/
```

## As built

The stack, conventions and layout above are the original spec and stay as written. The code differs from them in five places:

1. **There is no repository interface.** Routes and services use the SQLAlchemy `Session` directly: `app/api/routes/runs.py` calls `db.get`, `db.query`, `db.add` and `db.commit`, and `app/services/ledger.py` adds and commits rows on the session it is given. A Postgres swap would touch those files.
2. **`app/dependencies.py` provides two things only:** the settings (`get_settings_dep`) and the DB session (`get_db_dep`). There is no http-client or agent-client provider. The Anthropic client is built inside the code that calls it (`app/services/agent.py`).
3. **Tests override `get_db_dep` and `get_settings_dep`,** the two dependencies the routes declare, not `get_db` (which lives in `app/db.py` and is what `get_db_dep` wraps).
4. **The tests live in the repository-root `tests/` directory,** not in `app/tests/`.
5. **The layout omits what was added later:** `app/db.py` (engine, session factory, `get_db`), `app/cli/` (the command-line entry points), and in `app/services/` the modules `runner.py`, `evaluation.py`, `agent_policy.py` and `data_cache.py`.
