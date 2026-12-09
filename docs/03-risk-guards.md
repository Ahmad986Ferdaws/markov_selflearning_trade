# Risk guards (non-negotiable)

These live in `services/guards.py`. They are **hardcoded**. The LLM output is clamped to them after the fact — the agent never sees them as negotiable and can never widen them. Each is a config value with the defaults below.

## Guards

### 1. Max allocation cap
- No single order may exceed **20% of current cash**, regardless of the agent returning `percentage: 100`.
- Clamp the executed size, do not reject.

### 2. Liquidity floor
- Before a token is ever shown to the agent, drop it if `liquidityUsd < 50_000`.
- Illiquid tokens never reach the reasoning layer.

### 3. Transaction cost model
- Every simulated fill applies a configurable cost to the executed price:
  - default fee: **0.3%**
  - default slippage: **0.5%**
- This is **mandatory** — a backtest without costs is a lie.
- PnL must be reported **net of costs**.

### 4. Position bounds
- Ledger can never go negative cash.
- No shorts in v1 — long/flat only.
- Reject any decision that would breach this; log the rejection.

## Logging

Every clamp or rejection must log:
- the **original agent intent**, and
- the **enforced action**.

That log is part of the final writeup — it shows how often and how badly the agent tried to violate the guards.

## As implemented

The rules above are the original spec and stay as written. The code enforces two of them more narrowly than they read, and its own comments say so; they are quoted here so the doc and the code agree.

1. **The 20% cap is a per-order throttle on buys, not a cap on exposure.** It applies to BUY orders only and bounds one order against *current cash*, not total exposure: repeated capped buys still converge to fully invested. A SELL percentage is a share of the existing position and may reach 100%, so a position can always be closed in full (the `action == "BUY"` and `action == "SELL"` branches of `enforce_decision` in `app/services/guards.py`). The SCOPE NOTE comment in that BUY branch:

   > SCOPE NOTE: this bounds a SINGLE order against *current cash*, not total exposure — repeated capped buys still converge to fully invested (0.85^n cash after n polls at 15%). It is a per-order throttle, exactly as docs/03 defines it, not a portfolio cap.

2. **The liquidity floor runs after the agent has decided, and only when a liquidity figure exists.** It is checked inside `enforce_decision`, where it turns the intent into a HOLD with a guard note; nothing drops a token "before it is ever shown to the agent". It fires only when the provider supplies a liquidity figure. The yfinance provider supplies none, so in the shipped pipeline it has never fired (the liquidity check and its HONESTY NOTE comment in `enforce_decision`). The HONESTY NOTE comment:

   > HONESTY NOTE: this floor fires only when the caller supplies a liquidity figure. The yfinance provider produces none, so in the shipped pipeline liquidity_usd is always None and this guard has never fired — it is a hook for providers that report liquidity, not an active protection.

3. **The cap and the floor belong to the quarantined legacy intraday path.** The daily evaluation engine behind the published results (`app/services/evaluation.py`) does not call `guards.py`: a policy returns a target exposure in [0, 1] (the `Policy` alias in `app/services/evaluation.py`), and the engine applies only the cost model to it (`_policy_metrics` in `app/services/evaluation.py`).
