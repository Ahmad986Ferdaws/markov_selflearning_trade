"""Research-layer acceptance tests — spec criteria 11, 13, 15 + state machine,
health gating, calibration hygiene, and walk-forward integrity."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from kalman import research
from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import (WalkForwardConfig, _causal_z, calibrate,
                             format_report, walk_forward)
from kalman.strategy import Position, StateMachine, StrategyConfig


# 11 — no operational path uses backfill, centered windows, or future params.
# We ban the CODE constructs (docstrings legitimately discuss the ban itself).
def test_no_backfill_or_centered_windows_in_source():
    import ast
    import importlib
    import pkgutil

    import kalman

    def negative_shift_lines(source):
        # a `shift` call whose first positional argument or `periods=` keyword
        # is negated, however it is spelled: the syntax tree is the same for
        # `shift(-1)`, `shift(periods=-1)`, extra spaces and a multi-line call
        hits = []
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if called != "shift":
                continue
            periods = node.args[:1] + [k.value for k in node.keywords if k.arg == "periods"]
            if any(isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub)
                   for a in periods):
                hits.append(node.lineno)
        return hits

    # every module of the package, discovered so a new one is scanned too
    names = sorted(m.name for m in pkgutil.iter_modules(kalman.__path__))
    # ...and the discovery cannot silently return nothing
    assert names == ["cli", "core", "data", "ledger", "pairs", "research", "strategy"]
    sources = {n: inspect.getsource(importlib.import_module(f"kalman.{n}"))
               for n in names}
    src = "".join(sources.values())
    code = "\n".join(ln for ln in src.splitlines()
                     if not ln.lstrip().startswith(("#",)))
    for banned in (".bfill(", "method='bfill'", 'method="bfill"',
                   "center=True", ".fillna(method",
                   ".backfill(", "shift(-", "method='backfill'", 'method="backfill"'):
        assert banned not in code, f"banned construct present: {banned}"
    for name, source in sources.items():
        assert negative_shift_lines(source) == [], f"negative shift in kalman.{name}"

    # the tree walk catches the spellings the "shift(-" substring misses...
    for snippet in ("s.shift(-1)", "s.shift(periods=-1)", "s.shift( -1 )",
                    "s.shift(periods = -3)", "s.shift(\n    -1,\n)",
                    "s.shift(\n    periods=-2,\n)", "s.shift(-n)",
                    "s.shift(periods=-n)", "m = s.rolling(5).mean().shift(periods=-1)"):
        assert negative_shift_lines(snippet) == [1], f"not caught: {snippet!r}"
    # ...and leaves causal (lagging) shifts alone
    for snippet in ("s.shift(1)", "s.shift()", "s.shift(periods=1)", "s.shift(n)",
                    "x - s.shift(1)", "s.shift(1, fill_value=-1)"):
        assert negative_shift_lines(snippet) == [], f"false positive: {snippet!r}"


def test_causal_z_uses_only_lagged_history():
    rng = np.random.default_rng(0)
    resid = rng.normal(0, 0.1, 100)
    resid[80] += 8.0                      # a shock AT bar 80
    z = _causal_z(resid, window=20)
    # the shock standardizes against the calm PAST -> huge z at bar 80
    assert z[80] > 10
    # and z strictly before the shock is IDENTICAL with or without it
    resid_clean = resid.copy(); resid_clean[80] -= 8.0
    z_clean = _causal_z(resid_clean, window=20)
    assert np.array_equal(np.nan_to_num(z[:80]), np.nan_to_num(z_clean[:80]))


def test_warmup_forces_flat():
    from kalman.research import backtest
    pair, _ = synthetic_pair(n=300, seed=1)
    # a hand-built signal that wants to trade from bar 0, so only the warm-up
    # gate can keep the book flat (a quiet signal passes with the gate deleted)
    z = np.full(300, -3.0)
    beta = np.ones(300)
    led, dec = backtest(pair, z, beta, StrategyConfig(warmup=100), LedgerConfig(),
                        with_decisions=True)
    # decisions 0..99 are gated; the first ungated decision is bar index 100,
    # filled at bar 101
    assert (led["s1"][:101] == 0).all()
    assert led["s1"].iloc[101] != 0
    assert all(d.reason == "gate:warmup" and d.gated for d in dec[:100])
    assert dec[100].reason == "enter-long-residual"
    # the same signal without a warm-up holds a position at bar 1
    led0 = backtest(pair, z, beta, StrategyConfig(warmup=0), LedgerConfig())
    assert led0["s1"].iloc[1] != 0


# state machine unit behavior: hysteresis, stop, cooldown, gates
def test_state_machine_hysteresis_and_gates():
    cfg = StrategyConfig(entry_z=2.0, exit_z=0.5, stop_z=4.0, warmup=0,
                         cooldown=2, max_holding=0)
    sm = StateMachine(cfg)
    assert sm.decide(0, -2.5, 1.0).target is Position.LONG_RESIDUAL
    assert sm.decide(1, -1.0, 1.0).target is Position.LONG_RESIDUAL   # hold: |z|>exit
    assert sm.decide(2, -0.4, 1.0).target is Position.FLAT            # exit band
    assert sm.decide(3, -3.0, 1.0).gated                              # cooldown
    assert sm.decide(4, -3.0, 1.0).gated
    assert sm.decide(5, -3.0, 1.0).target is Position.LONG_RESIDUAL   # re-entry
    assert sm.decide(6, 9.0, 1.0).reason == "emergency-stop"
    sm2 = StateMachine(StrategyConfig(warmup=0))
    assert sm2.decide(0, 3.0, 99.0).reason == "gate:extreme-beta"     # circuit breaker
    assert sm2.decide(1, None, 1.0).reason == "gate:stale-data"
    assert sm2.decide(2, 3.0, 1.0, healthy=False).reason == "gate:health"


def test_hysteresis_config_validated():
    with pytest.raises(ValueError):
        StrategyConfig(entry_z=1.0, exit_z=1.5)       # exit must be < entry


# calibration: training-only, positive params, sensitivity surface returned
@pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")
def test_calibration_training_only_and_surface():
    import copy

    pair, _ = synthetic_pair(n=600, seed=2)
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    qb, qa, r, surface = calibrate(y[:300], x[:300])
    assert (qb, qa, r) == (1e-7, 1e-8, 1e-5)
    assert sorted(set(surface.q_beta)) == [1e-7, 1e-6, 1e-5, 1e-4]
    assert sorted(set(surface.r)) == [1e-5, 1e-4, 1e-3, 1e-2]
    top = surface.loc[surface.loglik.idxmax()]
    assert (top.q_beta, top.r) == (qb, r)              # the chosen point holds the max
    assert {"q_beta", "r", "loglik"} <= set(surface.columns)
    assert len(surface) == 16                          # full 4x4 surface reported
    # mutating data AFTER a fold's training window cannot change that fold's
    # qualification or calibration: fold 0 trains on bars 0..400, fold 1 on
    # 0..520, and the copy's p1 close is rewritten from bar 400 onward
    pair, _ = synthetic_pair(n=900, seed=4)
    wf = WalkForwardConfig(train=400, validation=120, test=120)
    mutated = copy.deepcopy(pair)
    mutated.p1.loc[mutated.p1.index[400:], "Close"] *= 1.3
    f_a = walk_forward(pair, wf, LedgerConfig())["folds"]
    f_b = walk_forward(mutated, wf, LedgerConfig())["folds"]
    assert f_a[0]["train"] == (0, 400) and f_a[1]["train"] == (0, 520)
    assert f_a[0]["calibrated"] == f_b[0]["calibrated"]
    assert f_a[0]["diagnostics"] == f_b[0]["diagnostics"]
    # ...while fold 1's training window does contain mutated bars
    assert f_a[1]["calibrated"] != f_b[1]["calibrated"]
    assert f_a[1]["diagnostics"] != f_b[1]["diagnostics"]


# 15 — the report regenerates identically from the same inputs (and quickly,
# on a reduced fold layout so the suite stays fast)
def test_walkforward_report_regenerates_identically():
    pair, _ = synthetic_pair(n=900, seed=4)
    wf = WalkForwardConfig(train=400, validation=120, test=120)
    res1 = walk_forward(pair, wf, LedgerConfig())
    res2 = walk_forward(pair, wf, LedgerConfig())
    r1, r2 = format_report(res1, "SYN"), format_report(res2, "SYN")
    assert r1 == r2
    assert "VERDICT" in r1
    # all six variants evaluated on identical folds
    assert set(res1["aggregate"].keys()) == set(research.VARIANTS)
    folds = res1["aggregate"]["kalman_fixed"]["folds"]
    assert all(res1["aggregate"][v]["folds"] == folds for v in research.VARIANTS)


# cash reference is exactly flat and cost-free
def test_cash_reference_is_flat():
    pair, _ = synthetic_pair(n=900, seed=4)
    wf = WalkForwardConfig(train=400, validation=120, test=120)
    res = walk_forward(pair, wf, LedgerConfig())
    for m in res["by_variant"]["cash"]:
        assert m["trades"] == 0
        assert m["total_costs"] == 0.0
        assert m["total_return"] == pytest.approx(0.0)


# review fix K3: warm-up counts causal history, not slice-local bars
def test_warmup_not_reapplied_mid_series():
    from kalman.strategy import Position, StateMachine, StrategyConfig

    sm = StateMachine(StrategyConfig(entry_z=2.0, exit_z=0.5, warmup=60), _seen=1000)
    assert sm.decide(0, -3.0, 1.0).target is Position.LONG_RESIDUAL


# review fix K10: cooldown ticks on gated bars too
def test_cooldown_consumed_during_gated_bars():
    from kalman.strategy import Position, StateMachine, StrategyConfig

    sm = StateMachine(StrategyConfig(entry_z=2.0, exit_z=0.5, warmup=0, cooldown=3))
    sm.decide(0, -2.5, 1.0)                       # enter
    sm.decide(1, -0.1, 1.0)                       # exit -> cooldown=3
    for t in (2, 3, 4):
        sm.decide(t, None, 1.0)                   # stale/gated bars still count
    assert sm.decide(5, -3.0, 1.0).target is Position.LONG_RESIDUAL


# review fix K2: the walk-forward gate is variant-agnostic and causal
def test_health_from_signal_causal_and_symmetric():
    import numpy as np

    from kalman.research import health_from_signal

    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, 300)
    h1 = health_from_signal(z)
    z_mut = z.copy(); z_mut[200] = 50.0           # bar-200 shock
    h2 = health_from_signal(z_mut)
    assert np.array_equal(h1[:201], h2[:201])     # healthy[t] uses z<t only
    assert not h2[201:230].all()                  # ...and the gate does react after


# review fix K4: calibration likelihood is predictive (init never scored)
def test_train_loglik_scores_only_post_init_region():
    import numpy as np

    from kalman.data import synthetic_pair
    from kalman.research import train_loglik

    pair, _ = synthetic_pair(n=400, seed=6)
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    full = train_loglik(y, x, 1e-5, 1e-6, 1e-3, init=60)
    tail = train_loglik(y, x, 1e-5, 1e-6, 1e-3, init=len(y) - 20)
    assert np.isfinite(full) and np.isfinite(tail)
    assert abs(tail) < abs(full)                  # far fewer scored bars
    assert train_loglik(y, x, 1e-5, 1e-6, 1e-3, init=len(y) - 5) == -np.inf


# review fix K6: the audit table aligns for non-zero-start slices
def test_audit_table_aligns_on_sliced_backtest():

    from kalman.data import synthetic_pair
    from kalman.ledger import LedgerConfig
    from kalman.research import audit_table, backtest, signals_kalman
    from kalman.strategy import StrategyConfig

    pair, _ = synthetic_pair(n=500, seed=8)
    c1 = pair.p1["Close"].to_numpy(float); c2 = pair.p2["Close"].to_numpy(float)
    z, b, recs = signals_kalman(c1, c2, 1e-5, 1e-6, 0.05, train_end=100)
    led, dec = backtest(pair, z, b, StrategyConfig(warmup=50), LedgerConfig(),
                        None, 200, 400, with_decisions=True)
    at = audit_table(recs, dec, led, start=200)
    assert len(at) == len(led)
    assert int(at["t_abs"].iloc[0]) == 200        # filter cols from the right bars
    assert at["equity"].notna().all()             # ledger cols actually joined


# review fix K5: proper Engle-Granger p-value is reported (coint, not raw ADF)
def test_pair_diagnostics_use_proper_engle_granger():
    import warnings

    from statsmodels.tsa.stattools import adfuller, coint

    from kalman.data import synthetic_pair
    from kalman.pairs import qualify_pair

    pair, _ = synthetic_pair(n=900, seed=12)
    d = qualify_pair(pair, train_end=800, min_overlap=100)
    assert 0.0 <= d.eg_pvalue <= 1.0
    assert "EG p=" in d.summary() and "anti-conservative" in d.summary()
    # the EG number is statsmodels' coint p on the training closes, not the
    # residual-ADF p (seed 12: 0.219 vs 0.083, so the two cannot be confused)
    y = np.log(pair.p1["Close"].to_numpy(float)[:800])
    x = np.log(pair.p2["Close"].to_numpy(float)[:800])
    expected = coint(y, x)[1]
    assert d.eg_pvalue == pytest.approx(float(expected), rel=1e-12)
    assert d.eg_pvalue != d.resid_adf_pvalue
    # the reference number is the plain ADF on the OLS residual (with intercept)
    A = np.column_stack([x, np.ones(len(x))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    with warnings.catch_warnings():
        # statsmodels 0.15 deprecation of the tuple return; the suite already
        # counts it once for this test via qualify_pair
        warnings.filterwarnings("ignore", message="adfuller currently returns",
                                category=FutureWarning)
        adf_p = adfuller(resid, autolag="AIC")[1]
    assert d.resid_adf_pvalue == pytest.approx(adf_p)
