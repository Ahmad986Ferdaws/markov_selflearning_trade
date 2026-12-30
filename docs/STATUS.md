# Project status (living)

Updated at the end of each dev session. New chats: read this file first—skip long recap unless asked.

## Product direction

- **Core product:** paper trading application (ledger, guards, simulated fills).
- **Regime / training data:** yfinance (Yahoo), liquid symbols (e.g. BTC-USD).
- **Live polling (v1):** yfinance watchlist (default); DEX Screener deferred post–Phase 1 gate.
- **Charts (later):** TradingView on internal bar DB.
- **Excluded:** Binance and similar Asia-centric exchange APIs.

## Implementation state

| Phase | Status | Notes |
|---|---|---|
| 0 — Regime | Done | `regime-cli`, `app/services/regime.py`, tests pass |
| 1 — Loop | Done (legacy intraday) | yfinance ingestion, ledger, guards, baseline, FastAPI `/runs` |
| 2 — LLM + compare | Done (validated) | `agent.py`, `GET /runs/{id}/comparison`, `compare-cli`; headline-integrity blockers closed |
| **Reframe Phase A — daily eval** | **Done (audited)** | `evaluate-cli`, `app/services/evaluation.py`; daily walk-forward, z-score regimes, accuracy + buy-hold, train/test split. See [13-reframed-plan](13-reframed-plan.md), [15-phase-a-results](15-phase-a-results.md) |
| **Reframe Phase B — one engine + repro** | **Done** | Pluggable single engine (policies through one `_policy_metrics`); data pinned + hashed (`data_cache.py`); deterministic run records in `results/`; legacy intraday quarantined. 30 tests. |
| **Phase C — LLM agent policy** | **Foundation done (offline-verified); live run pending** | `app/services/agent_policy.py`: agent is a pluggable `PolicyContext -> position` like any other. Provider switch `anthropic\|ollama\|none` (keys from env only). Prompt-hash response cache → only ~7 unique calls cover 328 test days (reproducible, cheap). `evaluate-cli --provider …` health-checks the provider, adds the agent as the 3rd policy, persists the cache. Verified: always-long agent == buy_hold exactly. **Still needed:** a reachable model (Ollama on the M4, or `ANTHROPIC_API_KEY`) to produce the real agent row. |
| **Phase C — honesty hardening** | **Done (offline; from the article-fit workflow)** | Mined the ReAct/quant-agent article for honesty+enforcement, not capability (the prompt-hash cache already *is* a safe "agentic memory"; ReAct/tools/vector-store/multi-agent rejected as contamination/scope-incompatible). Applied 3 on-identity changes: (1) `AgentStats` now counts decision provenance per tier (`strict_json`/`salvaged_labeled`/`salvaged_single_number`/`unparseable_hold`/`errors`) — `_parse_position` returns a stable tier tag, the closure tallies it, the CLI prints a "% clean" histogram (a *measured* confidence report, not a self-asserted accuracy). (2) **Gate 6** in `evaluate()`: warns when the agent acted on near-uniform forecasts (`max(p_next) < 1/n+0.15`) on ≥25% of test days — finally using the `p_next` hook designed into `PolicyContext`; appends a caveat, never overrides. (3) Three enforcement tests (`tests/test_agent_invariants.py`): agent stays off the web/API surface (CLI-only, not publicly triggerable), keys are env-only (never a call argument), and the decision is invariant to `day_index` (no timeline leak into the cache). Tests: **52 passing**. |
| **Robustness study (cross-asset)** | **Done (57-agent workflow + hand-verified)** | `scripts/robustness_study.py`, `results/robustness/`, [16-robustness-study.md](16-robustness-study.md). Ran the honest eval across **20 assets + 4 sub-periods**. Finding: model edge over persistence is **exactly 0.000 on 20/20** — re-verified as a pointwise identity (**0 divergences / 5,425 predictions**). "Beats buy-hold 10/20" is a downtrend artifact (all 10 winners are net-negative; cash dominates). Only non-zero edge anywhere is early-BTC **−0.167** (model did *worse*, 1 divergence on a 2-day class). Caught + fixed 3 numeric errors in the agent synthesis before publishing. |
| **Website (design/)** | **Done — Robinhood-language rebuild, critiqued + polished** | `design/index.html`: single-file site in the verified Robinhood 2024 (COLLINS) brand language — Newsreader serif / Schibsted Grotesk / IBM Plex Mono, black-white-neutrals + one neon `#CCFF00` pop, product green `#00C805`, pills, dark verdict band, dense disclosure footer. Motion: GSAP + ScrollTrigger + Lenis + Three.js (SRI-pinned CDNs, `.nogsap` + reduced-motion fallbacks). Equity chart shows the **real** held-out series (165 pts from the engine — cash shelves visible), not procedural noise. A 5-critic + adjudicator workflow produced 10 MUST fixes (all applied: payoff timeline race→tie→stamp, contrast pass, sentence-case labels, anchored 3D self-loops, reduced-motion support, small-screen fixes). Proof media regenerated: `media/01-04*.png` + `regime-demo.mp4` (≈21 s, real-time). **+ ui-design-brain refinement pass** (a11y semantics, keyboard chart, scroll-spy nav, AA contrast, 375px fixes) — see Last session. |
| **Long-history study (20y)** | **Done — retires the #1 limitation** | `scripts/long_history_study.py`, `results/long_history/`, [18-long-history.md](18-long-history.md). Same protocol as the robustness study on the max Yahoo span per asset (BTC 12y, ETH 10y, SPY/QQQ/AAPL/GLD/TLT/EURUSD 20y — spans 2008, COVID, 2022). Edge vs persistence **+0.0000 on 8/8**, identity verified pointwise: **0 divergences / 11,348 predictions** (combined total now **0 / 16,773**). Confirms the docs' caveat with data: on uptrending long windows the baseline **loses** to buy-and-hold on 7/8 (the earlier "beats hold" was a downtrend artifact). |
| **Phase C — guards + diagnoser** | **Done (offline; the 3 deferred items)** | (1) **Call-budget ceiling** — `build_agent_policy(max_unique_calls=…)` / `AGENT_MAX_CALLS` (default 64): a run can never fan out unbounded billed calls; fails closed (holds) and warns. (2) **Cache-only replay** — `--cache-only` / `AGENT_CACHE_ONLY`: serves only the persisted response cache, zero live calls, no health-check ping; the mode any public surface must use. (3) **`diagnose-cli`** — offline narration of a run record (edge vs the persistence bar, policy outcomes, every gate warning); reads only the already-computed JSON, so lookahead-safe by construction. Stats now track `budget_holds`/`cache_only_holds`; CI added (`.github/workflows/ci.yml`) running the suite + a determinism grep of the 90.9≡90.9 tie. Tests: **58 passing**. |
| **Model-logic deep dive** | **Done — adversarially verified (2 workflows, all findings applied)** | [19-anatomy-of-zero.md](19-anatomy-of-zero.md), `tests/test_instrument_validation.py`, `scripts/model_logic_study.py`, `scripts/logic_depth_study.py`, `scripts/independent_rederivation.py`, `results/model_logic/` + `results/logic_depth/`. (1) **Positive controls in CI**: the engine detects planted alternation/cycles (+90pp edge) and reproduces the exact zero on sticky synthetic — the zeros are measurements, not malfunctions. (2) **Switch-day anatomy** (new engine metrics + **Gate 7**): BTC 90.9% = 298/298 stay days + 0/30 change days; the model never once predicted a change. (3) **Per-step dominance**: the causal row used at every one of **16,773** decisions had self-prob ≥ **0.600** (> the 1/2 bound) — the identity is forced, step by step; rule-of-three bound: divergence rate < 0.018% at 95%. (4) **Duration + memory-2 tested honestly**: fire 23 + 20 times total, edges uninformative — the obvious fixes don't work. (5) **Honest positive**: the matrix beats sticky baselines on log-loss 28/28 (calibration, never decisions). (6) **Independent re-derivation with zero app imports** reproduces 328/30/0/298 — in CI. A statistician + code-review + replication verification pass caught 9 wording overclaims and 8 code findings; all applied (incl. broadened Gate 7, hash-pinned studies, per-step measurement). Tests: **64 passing**. |
| **Kalman pairs framework** | **Done — built to a 14-section external spec, 16/16 mandatory tests** | [20-kalman-pairs.md](20-kalman-pairs.md), `kalman/` package (`core/data/pairs/strategy/ledger/research/cli`), `kalman-cli`. Joseph-form filter (no inversions, PSD-guarded, S>0 checked, missing-obs explicit, separate q_beta/q_alpha), pre-update-innovation signal, diffuse/OLS init, fixed+adaptive Q (lagged vol, clipped), dt-aware local-linear-trend module. Two-leg cash-and-holdings ledger (next-open fills, costs on traded notional, borrow, freeze/rehedge modes) — the `position*spread.diff()` shortcut is banned and test-enforced absent. Training-only likelihood calibration + sensitivity surface; hysteretic state machine with 5 gates; causal health monitoring (NIS/CUSUM/beta-uncertainty — never raw covariance trace); chronological walk-forward: train→validation (predeclared grid)→untouched test, two Kalman variants against three OLS baselines and cash through the identical engine. **Validated at exact specification: ~95% coverage of the filter's own posterior uncertainty.** Honest findings (corrected 2026-09-08 after adversarial review — see below): SPY/QQQ fails proper Engle-Granger upfront (p≈0.43–0.83); 15-fold/20y walk-forward verdict: **no robust edge after costs** — every variant's 90% bootstrap CI straddles or sits below zero (kalman_fixed −0.08 [−0.33, 0.35]). |
| **Deep codebase review (2026-09-08)** | **Done — 24 findings verified + fixed, all with tests** | Two hostile audits (legacy `app/` paths + `kalman/`) followed by hand-verification and implementation. **CRITICAL (legacy):** the LLM agent WAS publicly triggerable via `POST /runs {"strategy":"agent"}` and `GET /runs/{id}/comparison` (live Anthropic client, no ceiling, no cache) while the tripwire test grepped the wrong module — now fail-closed behind `ALLOW_LEGACY_AGENT_API` (default off) at route, runner, and replay layers, enforced by runtime TestClient tests (`tests/test_legacy_api_guards.py`). **CRITICAL (kalman):** LOG sizing used only sign(β) — fixed to a true elasticity hedge; plus symmetric health gating, per-fold warm-up fix, predictive-likelihood calibration, proper `coint` EG p-values, REHEDGE desync, cooldown/audit/count fixes (docs/20 review section). **Legacy correctness:** same-day close lookahead in `as_of` replays (now strictly past), cross-symbol snapshot mixing (refused), dead `start_run_task` wired (stop/cancel now real), dust-trade explosion flattened, run-own capital base stored, inert zscore thresholds warned, `regime_k` finally reachable, regime-cli pinned to snapshots. Canonical headline unaffected — the uniform-row fallback is documented and its never-fired receipt (min prefix self-prob 0.600 on all 16,773 decisions) is pinned as a test. Walk-forward re-run under corrected methodology: **verdict unchanged, evidence upgraded**. Tests: **105 passing**. |
| **Deep review + landscape** | **Done (multi-agent, harvested + hand-verified)** | [17-review-and-landscape.md](17-review-and-landscape.md). 11 review/positioning agents (vs vectorbt/freqtrade, hmmlearn HMMs, TradingAgents arXiv:2412.20138, the persistence/overfitting literature) + 10 verified web searches. The review workflow stalled overnight; findings harvested from its journal and re-verified by hand — **caught a false CRITICAL** (claimed snapshots unreadable; they read fine under pandas 3.0.3). Grades A−/B+ across most dims. **Fixes applied:** SRI integrity hashes on the 4 CDN scripts; hardened `_parse_position` (no more mistaking a stray number for the position) + 4 tests; `requirements.lock` (77 pins). Tests: **49 passing**. Verdict: strong *honest-measurement artifact*, not a strategy; novelty is the framing (persistence bar + honesty-gates-as-code + contamination-proof agent), not technique. |

**Direction (current):** reframed to an **honest daily evaluation harness** (portfolio artifact), per [13-reframed-plan.md](13-reframed-plan.md). The legacy 15s intraday loop is superseded by the daily path.

**Repo:** `app/` implemented; run with Python 3.11+ (3.12 venv recommended).

## Commands

```bash
source .venv/bin/activate   # Python 3.12 venv

# Console scripts (pyproject [project.scripts])
evaluate-cli                # daily walk-forward evaluation on the pinned snapshot, the headline; --refresh, --provider, --cache-only, --symbol, --years
regime-cli                  # Phase 0 regime report on the pinned snapshot; --symbol, --window, --k, --fee-pct, --slippage-pct, --years override .env for one run
diagnose-cli [record.json]  # narrate a run record offline: edge vs the persistence bar, policy outcomes, every gate warning
kalman-cli <demo|pairs|walkforward|trend|replay>   # Kalman pairs research harness (docs/20); SPY/QQQ from the 20y pins
compare-cli <run_id>        # legacy intraday comparison of a stored run's snapshots
uvicorn app.main:app --reload                      # legacy web API (/runs, /health); agent routes off by default

# Make targets
make eval                   # python -m app.cli.evaluate
make regime                 # python -m app.cli.regime
make diagnose               # python -m app.cli.diagnose: narrate the newest run record offline
make robust                 # scripts/robustness_study.py -> results/robustness/
make long                   # scripts/long_history_study.py -> results/long_history/
make rederive               # scripts/independent_rederivation.py: the headline with zero app imports
make test                   # the offline suite
make lint                   # ruff check app kalman scripts tests (what CI runs)
make site                   # serve design/ at http://localhost:8000 (PORT=... to change)
make demo                   # scripts/record_demo.mjs -> media/ (needs Node, Google Chrome, ffmpeg)
make clean-media            # delete the rendered png/mp4/gif files in media/ (keeps media/README.md)

# Studies and the re-derivation (from the repo root; pinned snapshots, network only if one is missing)
python scripts/robustness_study.py          # 20 assets x 3y + BTC/SPY halves -> results/robustness/ (docs/16)
python scripts/long_history_study.py        # 8 assets, up to 20y -> results/long_history/ (docs/18)
python scripts/model_logic_study.py         # dominance, hazards, duration model -> results/model_logic/ (docs/19)
python scripts/logic_depth_study.py         # divergence bound, memory-2, log-loss/Brier -> results/logic_depth/ (docs/19)
python scripts/independent_rederivation.py  # the headline with zero app imports; exit 0 reproduced, 1 mismatch, 2 snapshot missing or changed
```

## Open decisions

- **DEX Screener provider:** stub only; implement after Phase 1 sign-off if memecoin mode needed.
- **Regime `window`:** default 20; tune via `REGIME_WINDOW` in `.env`.
- **Default `anthropic_model` (#167):** which current model id replaces the `claude-sonnet-4-20250514` default in `app/config.py`, and where that choice is documented.
- **`og:url` / canonical URL (#169):** which public URL the static site records in `og:url` and `<link rel="canonical">`; it is not settled until the deployed URL is.
- **`temperature` on the hosted agent (#483):** whether `AnthropicProvider` stops passing `temperature` to the Anthropic SDK, which gives up the temperature-0 setting for hosted-agent decisions.
- **`regime-cli` and unpinned symbols (#484):** whether it refuses a symbol with no pinned snapshot, as `evaluate-cli` does, or keeps fetching and pinning it.
- **Orphaned `running` rows (#485):** whether the legacy app marks them stopped at start-up; that assumes one process per database.
- **Watchlist bound (#486):** whether `POST /runs` caps the watchlist, and at how many symbols (25 is the proposed number, not one derived from the code).

## Last session

- **2026-12-25 — sixty-five more one-concern pull requests (#1245–#1309), each closing one of issues
  #1180–#1244; opened, not yet merged.** The backlog came from six read-only survey passes on main
  at 60a4ef0 (legacy API, evaluation and regime, kalman, docs and site, a mutation run of about
  2,300 single-line mutants concentrated on the last two batches, and a review of what the previous
  batch changed): 79 verified candidates, 65 kept after removing duplicates between the passes; the
  surveys were again told not to pad, and the docs pass called its area close to exhausted. Real
  fixes include holes the previous batch left next to its own fixes (`evaluate-cli --provider
  anthropic` with no key still saving a baseline-only record, an opted-in agent run with a call
  budget of 0, the re-derivation tracing back on a snapshot it can load but not hash, `kalman-cli`
  pins failing to unpickle without the file named), a Kalman report table whose rows sat one column
  left of their header, a report verdict that did not mention a baseline beating the bar, a filter
  step that could commit its mean before its covariance was accepted, a scheme-less `OLLAMA_HOST`
  reported unreachable, and an in-memory database URL that answered 500. 58 new test files, most
  pinning behaviour a surviving mutant showed was untested. Client-visible changes: `--provider
  anthropic` needs a key; the web app refuses a poll interval below 1 second (the gap the previous
  entry listed as not filed); the Kalman report table is one column wider; CI's locked job runs on
  3.11 and 3.12. Automated review: Codex reviewed all 65 and raised nothing; Cursor Bugbot did not
  run. CI is green on all 65. A trial merge of all 65 branches in PR-number order is conflict-free
  and gives 3431 passing tests with no warnings; #1273 is stacked on #1256 (adjacent imports in
  `app/db.py`). Left for a later change: once #1247 and #1269 are both in, the OpenAPI 400
  description of `POST /runs` should also name `AGENT_MAX_CALLS=0`. Not filed, owner's call: the
  site ticker's valueless first cell, the invented candles in the site's Sense and Act
  illustrations, stale adfuller warning filters in about twenty test files, and a run that stops
  itself being reported as "stopped" like a user stop. #483–#486, #166, #167 and #169 stay open; the
  Dependabot PRs #487–#489 are untouched.
- **2026-12-24 — ninety-three more one-concern pull requests (#1086–#1178), each closing one of
  issues #993–#1085; merged 2026-12-24 (main: 3183 passing tests, 0 warnings).** The backlog came from six read-only survey passes on
  main at 5a2d728 (legacy API, evaluation and regime, kalman, docs and site, a mutation run of about
  1,300 single-line mutants over the code, and a regression pass over the previous batch): 99
  verified candidates, 93 kept; the round is smaller than the earlier ones because the surveys were
  told not to pad. Real fixes include four regressions from the previous batch (`evaluate-cli`
  losing its report when the agent cache cannot be saved, the runner holding a database connection
  across the day-change benchmark refetch and across the legacy agent's reply, `kalman-cli` still
  tracing back on a damaged pin, `diagnose-cli` contradicting the engine's reworded WORSE warning),
  `evaluate-cli --cache-only` silently dropping the agent when no key is set, a misspelt
  `LLM_PROVIDER` running without the agent, `walk_forward_backtest` accepting a negative fee, an
  open position at a 0.0 quote reported with no unrealized loss, and a re-derivation that exited
  with its MISMATCH code on an unreadable snapshot. About 75 new test files, most pinning behaviour
  a surviving mutant showed was untested. Client-visible changes: an unknown `LLM_PROVIDER` fails at
  load; the Kalman walk-forward report gains grid-edge and flat-fold lines and prints `n/a` for an
  undefined Sharpe CI; the Phase 0 report prints rounded figures; CI keeps every run on main.
  Automated review: Codex reviewed all 93; Cursor Bugbot did not run. Two findings, both real, fixed
  and answered: #1086 still let a pending main run be cancelled (main runs now have a concurrency
  group each), and #1091 took the upper middle gap instead of the median. CI found one more: #1148's
  test provoked a numpy overflow warning on Linux only, now allowed for that module. A trial merge
  of all 93 branches in PR-number order is conflict-free and gives 3183 passing tests with no
  warnings; no PR is stacked. Not re-checked in a browser: the site PR #1099 (one CSS rule in the
  existing noscript block; the CSP hash is unchanged). Not filed: `POLL_INTERVAL_SECONDS` accepts 0
  and negative values (a bound would touch about fifteen test files). #483–#486, #166, #167 and #169
  stay open; the Dependabot PRs #487–#489 are untouched.
- **2026-12-15 → 12-19 — one hundred more one-concern pull requests (#892–#991), each closing one of
  issues #792–#891; merged 2026-12-20 (main: 2774 passing tests, 0 warnings).** The backlog came from five read-only survey passes on
  main at 4093702 (legacy API, evaluation and regime, kalman, docs and site, and a regression pass
  over the previous batch). The first ten PRs were opened on 2026-12-15 before the session stopped;
  the other ninety on 2026-12-19 from the same issues, with no item skipped. Real fixes include a
  combined fee and slippage of 100% or more loading as valid settings (a ledger could then go to
  negative cash), SDK retries escaping `AGENT_MAX_CALLS`, today's unfinished daily bar pinned as a
  settled close, the runner holding a database connection across awaits and leaving runs `running`
  at shutdown, a 500 for a `POST /runs` body with NaN or a lone surrogate, the selection's 10%
  regime floor measured over labelled days only, a wiped-out Kalman ledger reported with a positive
  Sharpe, and the site hiding its content when the inline script is blocked. About 80 new test files. Client-visible changes: invalid `.env` values are one line and exit 2 in the three app
  CLIs; `REGIME_WINDOW`, `REGIME_K` and the absolute thresholds are checked when settings load; the
  daily report gains a Sharpe-basis line and the Phase 0 report a header with window, costs, data
  source and hash. Automated review: Codex reviewed all 100; Cursor Bugbot was out of quota. One
  finding, real, fixed and answered: #918 compared share times share against 10%, which dropped a
  regime holding exactly 10% of train days when warm-up days were unlabelled; it now compares days.
  A trial merge of all 100 branches in PR-number order is conflict-free and gives 2774 passing tests
  with no warnings. One pair failed only when combined (#908's CLI test against #916's earlier
  refusal) and was resolved by stacking. Merge notes: five PRs are stacked on another PR and must
  merge after it (each PR body says so in its first line): #916 after #908, #924 after #907, #959
  after #949, #984 after #980, and #990 after #920. Merging in PR-number order satisfies all of
  them; the changelog PR for this batch merges last. Not re-checked in a browser this round: the
  three site PRs (#909, #915, #923) are covered by tests on the markup, stylesheet and script only.
  #930 changes a public claim on the site (disclosure 01) and deserves one read. #483–#486, #166,
  #167 and #169 stay open; the Dependabot PRs #487–#489 are untouched.
- **2026-12-08 — one hundred more one-concern pull requests (#691–#790), each closing one of
  issues #591–#690; merged 2026-12-13 (main: 2381 passing tests, 0 warnings).** The backlog came from five read-only survey passes on
  main at 2ce81d0 (legacy API, evaluation and regime, kalman and scripts, docs/site/CI, and a
  mutation run over the test suite): 140 candidates, 100 kept (three adjacent settings items merged
  into one). Issue #327 (CSP hash for the site's inline script) is closed by #711. Two items were
  first skipped by their agents because an existing test pinned the old behaviour (#597, a negative
  `AGENT_MAX_CALLS`; #616, the Phase 0 cost note on a never-invested run) and were redone with that
  test updated (#787, #789). Real fixes include `AGENT_CACHE_ONLY` ignored by the legacy agent, no
  call ceiling on the `POST /runs` agent loop, NaN settings that silently disabled the allocation
  cap and the liquidity floor, a NaN volume discarding a valid price, a run looping forever on an
  unimplemented provider, the comparison's max drawdown missing the first fee, a "barely beats
  persistence" note for a model that loses to it, `REGIME_MODE` ignored by `regime-cli`, a NaN beta
  traded unhedged in the Kalman backtest, CAGR over n instead of n-1 intervals, and site sections
  hidden from screen readers until scrolled (`autoAlpha`). About 46 new test files. Client-visible
  changes: `created_at` in `GET /runs/{id}/trades` ends in `+00:00`; the Phase 0 report's
  "Return:" is "Annualized return (252 bars/yr):" and it gains a `Labelling:` line; pytest treats
  warnings as errors; CI gains a `locked` job; `make site` binds 127.0.0.1. Automated review: Codex
  reviewed all 100; Cursor Bugbot was out of quota for 99 of 100. One finding, real, fixed and
  answered: #730 refused a whole window grid when only one window was oversized; oversized windows
  are now skipped and only an all-oversized grid is refused (#742 and #760 were re-merged with
  it). CI found one more: with warnings as errors (#710), CI's newer statsmodels raised a
  divide-by-zero warning on the deliberately degenerate identical-legs test, which now expects it.
  A trial merge of all 100 branches in PR-number order is conflict-free and gives 2381 passing
  tests with no warnings (also under `-W error`). Merge notes: ten PRs are stacked on another PR and
  must merge after it (each PR body says so in its first line): #712 after #697, #721 after #712,
  #742 after #730, #760 after #742, #777 after #766, #778 after #700, #789 after #722, #728 after
  #701, #774 after #755, and #711 (CSP hash) after #699. Merging in PR-number order satisfies all
  of them; the changelog PR for this batch merges last. #483–#486, #166, #167 and #169 stay open
  (decisions and deploy-time items); the Dependabot PRs #487–#489 are untouched.
- **2026-11-30 → 12-01 — one hundred more one-concern pull requests (#490–#589), each closing
  one of issues #383–#482; merged 2026-12-07 (main: 2045 passing tests, 0 warnings).** The third batch (#331–#382) and the older
  review and Dependabot PRs were merged by 2026-11-19 (main: 1291 passing tests). This round's
  backlog came from six read-only survey passes on that tree: 144 candidates, 100 kept, four filed
  as decisions (#483–#486: the Anthropic `temperature` parameter, `regime-cli` on an unpinned
  symbol, orphaned "running" rows at startup, a bound on the watchlist). Real fixes include
  settings and `.env` values that skipped the checks their flags get, snapshots pinned before they
  validated, NaN and infinite prices reaching the guards, snapshots and the ledger, a run id that
  produced a 500, study scripts that exited 0 after a failed asset, a CI receipt that could not
  fail, walk-forward configurations that scored nothing or mixed price models, and a site caption
  claiming guards the daily engine does not have. 67 new test files; four existing tests that could
  not fail were rebuilt. Automated review: Codex completed on all 100 and Cursor Bugbot on 66 (out
  of quota for 34); six findings, all real, all fixed on their branches and answered: an env leak
  into a test (#493), unpinned statsmodels dependencies in the lock (#498), lock pins that needed
  Python 3.12 (#520), a lookahead scan that missed `shift(periods=-1)` (#543), an offline guard
  that did not cover yfinance's native transport (#567), and repair requests escaping the agent
  call ceiling (#574). A trial merge of all 100 branches in PR order is conflict-free and gives
  2045 passing tests with no warnings. Merge notes: seven PRs are stacked on another PR and must
  merge after it (each PR body says so in its first line): #519 and #520 after #498, #551 after
  #523, #561 after #556, #573 after #538, #574 after #557, #578 after #556, #561 and #570. Merging
  in PR-number order satisfies all of them. The Dependabot PRs #487–#489 are untouched.
- **2026-11-08 → 09 — the second batch merged, then fifty more one-concern pull requests
  (#331–#381, no #357), each closing one of issues #277–#326.** All 102 PRs of the 2026-11-07 batch
  were merged into `main` one at a time with merge commits (no conflicts; main went from 387 to 872
  passing tests, CI green on 3.11 and 3.12). The third round was planned from a locally pre-merged
  preview of that tree by four read-only survey passes (app, kalman + scripts, docs + site, tests):
  66 candidates, 50 kept, four filed as follow-ups (#327–#330: pin the site's inline script by CSP
  hash once this round's `design/index.html` edits merge, decide `kalman.__version__`, pin the
  regime lookup after #30 lands, break `created_at` ties by id). Real fixes: a 500 on
  `GET /runs/{id}/comparison` for an unknown run, runs left "running" when the benchmark download
  failed, one bad ticker starving a whole poll, an empty watchlist accepted on run creation,
  `evaluate()` not validating `policies`, `regime-cli --symbol ""`, the Phase 0 report printing zero
  Sharpe for a backtest that scored nothing, and in `kalman/` unusable OLS training data, negative or
  empty `qualify_pair` windows (one read from the end of the series), a zero test window hanging
  `walk_forward`, missing closes silently flattening baselines, bootstrap argument crashes, numpy
  scalars in the ledger config, and a timezone mismatch reported as "overlap too short". The site now
  draws the engine's BTC transition matrix instead of invented odds, quotes the record's warning
  verbatim, keeps its 12 px label floor and reads without JavaScript. 38 new test files. Automated
  review: Codex raised four real findings (a racy stop test, narrow-integer wraparound in the ledger
  config, particles on zero-probability Markov edges, a persist test that could not tell a flush from a
  commit), all fixed on their branches and answered;
  Cursor Bugbot stayed out of quota for the whole round, so every PR has Codex-only coverage. Merge
  notes: #373 (Annotated route dependencies) rewrites every signature in `app/api/routes/runs.py`
  and must merge after #331 and #335; #332 and #339 carry two commits each (a follow-up that made
  their tests tolerate the `<noscript>` block from #346). The older review PRs #21–#31 and the
  Dependabot PRs #58–#63 are untouched and still mergeable.
- **2026-11-07 → 08 — one hundred one-concern pull requests (#174–#273), each closing one of
  issues #64–#173.** The batch was planned from a full read of the codebase: every item carried a
  file-and-line scope and the lines it must not touch so the eleven older review PRs (#21–#31) stay
  mergeable. Real fixes: the duplicated Sharpe-annualization warning, cross-symbol pricing in
  `GET /runs/{id}`, unknown fields and blank watchlist entries on run creation, `compare-cli`'s
  traceback on a missing run, the Kalman report's false "positive Sharpe" verdict on zero folds and
  its hidden zero z-std, import-time `results/` side effects in all five study scripts, whitespace in
  `LLM_PROVIDER`, the missing `py.typed` markers, and the site's relative social-card image.
  Features: `regime-cli --years`, a typed comparison response, `run_id` indexes, an OpenAPI
  description, a corrupt-cache warning, all-missing-snapshots error. Performance: worker-thread
  yfinance I/O in the legacy loop, a vectorised trailing z-score (byte-identical report), a
  dtype-first pair validator. Hygiene and docs: folder READMEs for six directories, a feature-request
  template, private-reporting link, code of conduct, extra pre-commit hooks, glossary terms, this
  file's commands block, CONTRIBUTING lint notes. Tests: **58 new files** pinning boundaries (suite
  387 → roughly 600 once all merge). Every PR: one commit off `origin/main`, full suite gated on the
  captured exit code, labels, `Closes #N`. Review triage: CI green on 3.11 and 3.12 for all 100,
  all MERGEABLE, zero findings from Codex; Cursor Bugbot hit its account usage limit part-way
  through (about 04:13 UTC) so roughly 40 PRs have Codex-only coverage. One backlog item (#79,
  "fee after cash clamp") was closed as not-a-bug: `TradeIntent.percentage` is validated `le=100`,
  so the clamp is unreachable. Nine follow-ups stay open as issues #165–#173 (statsmodels floor,
  ruff config, model id, the unused `Metric` table, `og:url`, Makefile targets, the lock count,
  kalman-cli tests, `Annotated` dependencies). Merge note: sibling PRs that touch the same file in
  different places (comparison.py ×4, research.py ×4, data.py ×3, the study scripts, README ×4)
  merge cleanly in any order but GitHub may show the later ones as UNKNOWN for a minute after each
  merge; `results/robustness/summary.csv` is stored CRLF and the new `mixed-line-ending` hook
  would rewrite it under `--all-files`.

- **2026-11-02 — repository hygiene, three small fixes, and a test-coverage batch (a set of
  one-concern pull requests from #32 onward, open for review).** Real fixes: the yfinance
  provider collapsed a reported zero volume to `None`; `str(ApiError)` was blank; the OpenAPI
  document advertised 0.1.0. Features: `regime-cli` flags; `--snapshot` on the independent
  re-derivation. Hygiene: PR/issue templates, CODEOWNERS, Dependabot, CONTRIBUTING / SECURITY /
  CITATION, editorconfig and gitattributes, opt-in pre-commit, a docs index and glossary,
  pyproject metadata. CI: read-only token, cancel-in-progress, timeout, 3.11 + 3.12 matrix.
  Tests: 16 new files (about 120 tests) that pin boundaries and read the committed records
  back against the docs. Suite on `main` at the start: **252 passing**. Also: the local
  `.venv` had lost its interpreter (miniforge removed); rebuilt on Homebrew Python 3.12.
  The eleven earlier review PRs (#21–#31) are untouched and still open.

- **Done — website design refinement pass (ui-design-brain skill).** `design/index.html`: accessibility + component-quality upgrade — semantic landmarks and strict h1→h2→h3 outline, scroll-spy nav with `aria-current`, keyboard-operable chart scrub, table caption/scope, ≥44 px touch targets, WCAG AA contrast (`--muted` darkened), ≥12 px micro-text, 375 px tie-band overflow fixed, dead footer link now points at the repository. Brand language, GSAP/Lenis/Three.js stack, SRI pins, reduced-motion fallbacks, and the real 165-pt data series untouched. Verified in-browser at desktop and 375 px; `design/philosophy.md` documents the pass. Note: `design/media/` (proof media referenced in earlier notes) is absent from the repo; nothing on the page references it.

### Earlier session

- **Done — Reframe Phase A (daily evaluation), audited.** New `app/services/evaluation.py` + `evaluate-cli`. Tests: **28 passing**.
  - **R1 daily walk-forward** — signal clock == trade clock (kills the 15s mismatch). Causal, no lookahead.
  - **R2 z-score regimes** — `define_states` now thresholds on `±k·rolling_std` (via `label_state`), not fixed ±2%/day. BTC test mix: sideways 72% / bear 14% / bull 14% (was ~99% sideways → it now actually trades).
  - **R3 buy-and-hold** added as the yardstick.
  - **R4 accuracy** — hit-rate, balanced accuracy, log-loss, vs **two** baselines: naive(majority) and **persistence ("tomorrow=today")**.
  - **R5 train/test split** (70/30) — hyperparams chosen on train by balanced accuracy among configs with ≥2 well-represented regimes; reported on held-out test only.
  - **R6 overfit check** + single-regime fallback warnings.
  - **Adversarial audit** (workflow, 4 auditors + adjudicator): 4 LOW findings, all fixed (selection train-isolation `split-1`, honest naive-balanced print, train-region guard, effective train/test sizes). Verdict: numbers trustworthy.
- **HONEST FINDING (BTC, held-out test):** model predicts next-day regime at 90.9% hit-rate — but **persistence scores identically (90.9%)**. The Markov transition matrix adds ~nothing over autocorrelation. Both trading policies lose net of costs (baseline −41%, buy-hold −48%). This is the publishable result; see [15-phase-a-results.md](15-phase-a-results.md).
- **Done — Reframe Phase B (foundation before any LLM).** 30 tests passing.
  - **One engine:** policies are now pluggable functions (`PolicyContext` -> position) that all flow through the same `_walk_forward` + `_policy_metrics`. No duplicated fill math. Custom-policy test proves the Phase-C agent plugs in with zero new engine code.
  - **Reproducibility:** `app/services/data_cache.py` — `load_or_fetch` pins the yfinance pull to a local snapshot (`data/snapshots/`), `history_hash` stamps it, `evaluate-cli` is deterministic and writes a run record to `results/{symbol}_{hash}.json`. Determinism test added.
  - **Legacy quarantined:** `comparison.py` and `runner.py` (the buggy 15s intraday path) carry deprecation headers; the LLM must NOT be wired there.
  - Scoping note: the original "merge ledger+comparison engines / async / tz / lifecycle" items were all in the deprecated intraday path, so they were intentionally NOT polished — the daily path is canonical.
- **Next:** Phase C — add the LLM agent as a third pluggable policy in `evaluation.py` (provider switch anthropic|ollama), run the three-way daily comparison, write up, rename repo.

### Even earlier session
- **Done:** Closed the 4 headline-integrity blockers from the architecture review ([12-architecture-review.md](12-architecture-review.md)), plus a 5th bug the golden tests surfaced. Tests: **22 passing**.
  1. **Point-in-time regime** — `regime_feature(history, as_of=...)`; comparison precomputes one regime per snapshot date via `_build_regime_lookup`. Baseline is now a real regime strategy, not a constant.
  2. **Sharpe annualization** — derived from `poll_interval_seconds` (`_annualization_factor`), not hardcoded √252. Report labels the basis, e.g. `Sharpe (ann@2,102,400/yr)`.
  3. **Win rate** — denominator is closes (SELLs), not all trades. Separate `Closes` row.
  4. **Validation gate** — `_validate_report` warns loudly on constant-regime runs and non-finite metrics; surfaced in `format_report` and the `/comparison` API (`warnings`).
  5. **Guard bug (bonus):** the 20% allocation cap was clamping SELL % too, so positions never fully closed. Cap now applies to BUY only (matches brief: "20% of current *cash*").
- **New tests:** `tests/test_metrics_correctness.py` — golden-number tests for each fix.
- **Next (from review, not yet done):** reproducibility (freeze run config + store regime inputs per snapshot); move blocking yfinance calls to `asyncio.to_thread`; unify run lifecycle on `start_run_task` and drop the `BackgroundTasks` infinite-loop path; minor dead-code cleanup.
- **Note on Sharpe magnitude:** annualizing 15s returns yields large-magnitude Sharpe by nature; the value is now honestly labeled with its per-year basis rather than mislabeled as daily.
- **Blockers:** none headline-affecting.
