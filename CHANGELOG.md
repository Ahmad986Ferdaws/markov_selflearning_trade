# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); the project is a portfolio /
research artifact rather than a released package, so versions are snapshots.

## [Unreleased] — repository hygiene, three small fixes, and a test-coverage batch, then a second batch of one hundred one-concern pull requests, a third batch of fifty, a fourth of one hundred, a fifth of one hundred, a sixth of one hundred, a seventh of ninety-three, and an eighth of sixty-five

The first set of small pull requests (one concern each) was opened 2026-11-02; the second,
one hundred pull requests #174–#273 each closing one of issues #64–#173, was opened 2026-11-07
and merged 2026-11-09; the third, fifty pull requests #331–#381 each closing one of issues
#277–#326, was opened 2026-11-09 on the merged tree and merged by 2026-11-19; the fourth, one
hundred pull requests #490–#589 each closing one of issues #383–#482, was opened 2026-11-30 and
merged 2026-12-07; the fifth, one hundred pull requests #691–#790 each closing one of issues
#591–#690, was opened 2026-12-08 and merged 2026-12-13; the sixth, one hundred pull requests #892–#991 each
closing one of issues #792–#891, was opened 2026-12-15 and 2026-12-19 and merged 2026-12-20; the
seventh, ninety-three pull requests #1086–#1178 each closing one of issues #993–#1085, was opened
2026-12-24 and merged the same day; the eighth, sixty-five pull requests #1245–#1309 each closing one
of issues #1180–#1244, was opened 2026-12-25. Entries below are grouped by batch.

### Fixed
- The yfinance provider turned a reported volume of `0.0` into `None` ("not reported")
  because it tested truthiness; it now keeps the zero, the same rule the price field
  already followed.
- `str(ApiError)` was an empty string (`Exception.__init__` was never called), so a
  traceback or log line for an unhandled one showed no message.
- The FastAPI app advertised version `0.1.0` in its OpenAPI document; it now reads
  `app.__version__`, and a test keeps `pyproject.toml`, the newest CHANGELOG heading, and
  the OpenAPI document in agreement.
- A stray product-symbol character at the end of the docs/13 title.

### Added
- `regime-cli --symbol / --window / --k / --fee-pct / --slippage-pct`, each overriding one
  setting for one invocation, with usage-error validation before any report runs.
- `scripts/independent_rederivation.py --snapshot PATH`, documented exit codes
  (0 reproduced, 1 mismatch, 2 snapshot changed), and a first output line naming the
  snapshot it scored.
- Repository files: pull-request and issue templates, `CODEOWNERS`, Dependabot for pip and
  GitHub Actions, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, `.editorconfig`,
  `.gitattributes` (binary pins and media, collapsed result diffs), an opt-in
  `.pre-commit-config.yaml`, a docs index (`docs/README.md`) and glossary
  (`docs/21-glossary.md`), project URLs / keywords / classifiers in `pyproject.toml`, and
  `robots.txt` plus a favicon cache header for the static site.
- CI: a read-only token, cancellation of superseded runs, a 15-minute job timeout, and a
  Python 3.11 + 3.12 matrix (3.11 is the floor `requires-python` declares; it had never run).
- Tests, 16 new files and roughly 120 tests, each pinning a boundary rather than re-running
  a study: risk-guard thresholds, the web-surface inventory (OpenAPI path tripwire), schema
  contracts, the baseline's three rules, data-hash sensitivity and the snapshot cache,
  regime-labelling boundaries, the Kalman data layer, the provider's price fallback chain,
  version consistency, scope tripwires (no exchange or wallet SDK imported, no
  credential-shaped literal tracked, no dead README doc link), the committed run records
  read back against the README/docs numbers (328 / 298 / 30 / 0; +0.000 on 20/20; 0 of
  11,348 divergences), ledger accounting identities, `ApiError` and `app.db`, the
  re-derivation script's exit codes, and the console-script entry points.

### Changed
- `.gitignore` covers the ruff, mypy, coverage, and hypothesis caches.
- pytest-asyncio's fixture loop scope is explicit, which removes the deprecation warning
  printed at the top of every run; ruff's target version is pinned to 3.11.

### Fixed (2026-11-07 batch)
- The legacy comparison appended its "Sharpe annualization factor unresolved" warning once per
  strategy; it now appears once per report (#175).
- `GET /runs/{id}` priced a position with the newest snapshot of *any* symbol when the trade
  symbol had none; it now reports no price (unrealized 0.0) instead of mixing instruments (#193).
- `CreateRunRequest` silently ignored unknown fields (a typo such as `stratgy` created a baseline
  run) and accepted blank or duplicate watchlist entries; both are now 422s (#202).
- `compare-cli <unknown id>` printed a traceback; it is now a usage error with the message on
  stderr and exit code 2 (#243).
- The Kalman walk-forward report claimed "test Sharpe is positive" when no complete fold fit the
  history; it now says that nothing was evaluated (#178). A test z-std of exactly 0.0 was treated as
  missing and hidden from the report; it is now shown and the far-from-1 caveat fires on it (#186).
- The four study scripts created `results/` directories as a side effect of being imported
  (#181, #184, #187, #192); `scripts/_verify_divergence.py` ran a 20-asset study on import
  and is now behind a `main()` guard (#203).
- `LLM_PROVIDER=" ollama"` (stray whitespace) disabled the agent as an unknown provider (#206).
- The `Typing :: Typed` classifier was declared without the `py.typed` markers it promises (#266).
- The static site's social-card image was a relative path that escaped the deploy root, so link
  previews rendered no image; it is now an absolute URL (#209).

### Added (2026-11-07 batch)
- `regime-cli --years N` selects the matching pinned snapshot, so the 20-year pins are reachable
  from the CLI (#224).
- A typed `ComparisonResponse` model on `GET /runs/{id}/comparison` (#198); indexes on the
  `run_id` foreign keys the legacy queries filter on (#226); an OpenAPI description and licence for
  the legacy app (#229).
- A warning when a corrupt agent response cache is discarded (#214); `load_pair_from_snapshots`
  names every missing pickle at once (#242).
- Repository files: folder READMEs for `design/`, `scripts/`, `results/`, `data/`, `media/` and
  `tests/` (#233, #244, #249, #254, #257, #259); a feature-request issue template (#176); a
  private-reporting link in the issue chooser (#179); `CODE_OF_CONDUCT.md` (#185); indentation
  rules for web files (#196); merge-conflict, JSON and line-ending pre-commit hooks (#201);
  `object-src 'none'` in the site's CSP (#213); glossary entries for data hash, stay-day credit,
  decision provenance, diagonal dominance, sub-period and positive control (#262); a complete
  commands block in `docs/STATUS.md` (#264); lint and single-file instructions in CONTRIBUTING
  (#267); a bot-review checkbox in the PR template (#273).
- Tests, 58 new files, each pinning a boundary: the accuracy and metric helpers,
  `evaluate()`'s size and control edges, stationary distributions, the sparse-cell threshold,
  `regime_feature` fallbacks, the runner lifecycle and its worker-thread fetch, the LLM provider
  layer, `AgentStats` and the forecast bucketing, fail-closed `Settings` defaults, `.env.example`
  keys, the Kalman filter's adaptive Q, process noise, state intervals, strategy config edges, exit
  precedence, two-leg sizing, degenerate metrics and health gates, the fold layout and pair
  qualification, the re-derivation script's hash and label rules against the engine, the committed
  snapshots and study configs, every Markdown link, `CITATION.cff`, the site's SRI pins, and the
  legacy `/runs` lifecycle offline.

### Changed (2026-11-07 batch)
- yfinance polling and the runner's benchmark download run in a worker thread so the legacy loop
  no longer blocks the event loop (#182, #189). The Kalman trailing z-score is vectorised with
  pandas rolling statistics (byte-identical report, pinned by an equivalence test, #218) and the
  pair-data validator scans cells only in object-dtype columns (#238).
- `Policy` is a real `Callable` alias and the policy registry is typed with it (#174); the regime
  lookup, `app.db` accessors and two Kalman forward references carry their real types (#180,
  #234, #222); redundant casts, a lambda, a chained comparison, duplicated helpers and a
  recomputed fee rate are tidied (#190, #230, #252, #188, #183, #245, #177, #240).
- Every `pct_change` in the study scripts and the Kalman ledger passes `fill_method=None`
  explicitly, matching the engine (#212, #250).
- README stops quoting a test count, gains a repository-layout table and links the docs index and
  glossary (#268, #269, #270); SECURITY describes dependency updates (#272).
- Issues #64–#173 record every item of this batch (nine remain open as follow-ups: #165–#173);
  #79 was closed as not-a-bug because the percentage schema already caps buys at 100 %.

### Fixed (2026-11-09 batch)
- `GET /runs/{id}/comparison` returned a 500 for an unknown run while its sibling routes returned a
  JSON 404; it now 404s the same way (#331). Creating a run with an empty watchlist (which polled
  nothing) or a blank `trade_symbol` is now a 422 (#335).
- The legacy runner left a run "running" forever when the benchmark download failed or was
  cancelled mid-fetch; it now finalises the run (#336). One failing yfinance ticker no longer loses
  the whole poll (#352). `AgentStats.tally` raised on names that were not counters (#341).
- `evaluate()` now validates its `policies` mapping like every other control instead of returning
  an empty table or dying on a bare `TypeError` (#348). `regime-cli --symbol ""` reported on the
  settings symbol as if asked; it is now a usage error (#366). The Phase 0 report printed zero
  Sharpe plus the cost NOTE for a backtest that scored no day; it now says so (#361).
- Kalman: `PairFilter.from_ols` refuses unusable training data (constant leg, fewer than three rows,
  NaNs) with a clear `ValueError` instead of a numpy error or a misleading covariance message
  (#334); `qualify_pair` rejects empty, negative or over-long windows, one of which silently read
  from the end of the series (#342); `calibrate` names a too-short window instead of "all
  likelihoods -inf" (#333); a zero `test` window can no longer hang `walk_forward` (#337);
  missing closes are refused instead of silently flattening the baselines (#343); a constant
  innovation stream returns NaN without a `RuntimeWarning` (#345); the Sharpe bootstrap validates
  `block` and `n_boot` (#349); the ledger accepts numpy scalars and stores them as plain floats so
  narrow integers cannot wrap (#347); `align_pair` names a naive-vs-aware timezone mismatch
  (#351).
- Scripts: a missing snapshot is reported as exit 2 by the re-derivation script, not as a
  "MISMATCH" exit 1 with a traceback (#380); the logic-depth study's self-checks survive
  `python -O` (#381).
- Site: lane values and all three method steps show when GSAP is blocked (#339).

### Added (2026-11-09 batch)
- Tests, 38 new files: the legacy agent's key-less, repair and error fallbacks
  (#350), the Gate 6 low-confidence warning (#354), `/runs/{id}/trades` (#359),
  `regime_feature` across timezones (#368), the partial-sell ledger path (#372), the exact history
  refusal messages (#375), the Kalman report verdicts (#377), `persist_snapshot` (#369),
  `health_series`' gates (#363), the OLS signal producers (#370), the divergence verifier against
  the engine (#379), AdaptiveQ after a NaN (#356), and relative links in every folder README
  (#358).
- A `<noscript>` stylesheet keeps the site readable without JavaScript (#346); the chart's
  keyboard scrub announces its values to screen readers (#365).

### Changed (2026-11-09 batch)
- The unused `Metric` table and `Run.metrics` relationship are gone (#338); the legacy routes
  declare their dependencies as `Annotated` parameters and drop an unused `settings` parameter
  (#373); typing gaps in the agent, runner and lifespan signatures are filled (#344); the runner
  docstring no longer lists two limits the code fixed (#340).
- The yfinance study records are written as strict UTF-8 JSON (#353); `pre-commit run
  --all-files` leaves the committed tree untouched (#355).
- Site content now matches the engine: the Markov scene draws the BTC transition matrix the engine
  estimates instead of invented odds (#360), the pull-quote cites the record's warning verbatim
  (#367), the meta description no longer calls the zero edge a net-of-costs result (#371), and
  the micro-labels meet the 12 px floor the refinement notes claim (#332).
- Docs: `make clean-media` wording (#374), the `site/` and `ci/` branch prefixes in CONTRIBUTING
  (#362), the media and tests folder notes in the docs index (#364), the test that reads
  `results/model_logic` (#376), and what `.env.example` actually ships (#378).
- Issues #277–#330 record every item of this round; four remain open as follow-ups (#327–#330).

### Fixed (2026-11-30 batch)
- Command lines: `regime-cli` range-checks the window, k and costs it takes from `.env`, not only
  its flags (#493); `evaluate-cli` reports a failed data load as one line instead of a traceback
  (#505) and refuses `--cache-only` when no provider is configured (#511); `diagnose-cli` names a
  record path that does not exist (#542), refuses a record whose policy rows or `n` are missing
  instead of printing 0 (#554), and takes its edge verdict from the engine's own persistence
  comparison (#497).
- Data and settings: a refreshed snapshot is pinned only after it validates, and is written
  atomically (#527); `history_hash` raises on a frame with several columns and no `Close` (#535);
  `NormalizedSnapshot` rejects NaN and infinite prices and volumes (#555) and the yfinance provider
  skips such a quote (#530); `Settings` refuses a negative or 100%+ `FEE_PCT` / `SLIPPAGE_PCT`
  (#571); `evaluate()` rejects a non-string or blank symbol before the walk runs (#525); the
  Phase 0 backtest's max drawdown counts a first-day loss (#506).
- Legacy app: the risk guards reject a non-positive or non-finite price (#515) and treat a
  non-finite liquidity figure as below the floor (#523), and the liquidity note no longer rounds
  9999.6 up to the floor it failed (#551). A run id outside the 64-bit range is a 422, not a 500
  (#538); a watchlist entry containing a comma is rejected (#546); a `trade_symbol` outside the
  watchlist is a standard validation error (#563); the three ordered queries break `created_at`
  ties by primary key (#502); a run cancelled during the sleep between polls is finalised (#509).
  The comparison report warns when the agent leg never ran (#557), reports a failed benchmark
  download as such (#566), and caps the opt-in replay's live agent requests at `AGENT_MAX_CALLS`,
  repair requests included (#574).
- Kalman: `qualify_pair` passes `result_object=False` to `adfuller`, which removes the suite's 15
  `FutureWarning`s and raises the statsmodels floor to 0.15 (#498), and flags collinear legs
  instead of reporting the p-value of a test that could not run (#519); `run_pair_filter` raises on
  an infinite observation (#553); `StrategyConfig` accepts numpy integers for its bar counters
  (#550); `kalman.__version__` is read from the installed project metadata (#508). `kalman-cli`
  requires zero or two distinct symbols for pair commands (#528), rejects path-like symbols before
  building a snapshot path (#539), and `replay` exits 1 when batch and replay disagree (#547). The
  walk-forward annualises with the ledger's `bars_per_year` (#565), refuses windows too short to
  score (#572), validates every entry/exit pair when its config is built (#577), and refuses to
  mix log signals with level sizing (#582).
- Scripts and CI: `robustness_study` and `long_history_study` exit non-zero when an asset or
  sub-period failed (#556, #561); the two logic studies say so when they find no run records
  (#570); `--help` on the four study scripts prints help instead of running the study (#578); the
  CI determinism receipt fails when `evaluate-cli` itself exits non-zero (#526).
- Site: the Act scene no longer claims a 20% cap and a liquidity floor the daily engine does not
  have (#532); the Markov scene's pointer parallax stops under `prefers-reduced-motion` (#521).

### Added (2026-11-30 batch)
- Tests, 67 new files. The honesty gates of `evaluate()` are each pinned at their boundary: regime
  mix (#495), naive majority (#501), persistence margin (#507), overfit gap (#512), constant regime
  (#516), switch recall (#522), low confidence (#531), plus the selection rule (#540) and the
  accuracy helpers (#549). Kalman: one `PairFilter` and one `TrendFilter` step by hand (#558,
  #564), the adaptive-Q lag (#496), ledger carry, re-hedge bookkeeping, audit columns and refusals
  (#504, #510, #518, #529), the state machine's gates (#533), `eg_pvalue` (#534), the CLI commands
  offline (#503), and a lookahead scan over every module that also catches `shift(periods=-1)`
  (#543). Four tests that could not fail were rebuilt so they can: warm-up (#492), cost
  monotonicity (#500), future data (#513) and calibration (#524). The committed study records are
  re-derived from the pinned snapshots (#585, #587, #588). Also: `evaluate-cli` provider wiring
  and agent summary (#537, #548), the agent call budget on failed calls (#579), `apply_trade`
  edge cases (#544), the regime lookup contract (#491), `CITATION.cff` against the changelog and
  records (#545), and the site's security headers and page outline (#541, #552).
- The suite no longer depends on the working directory and refuses network connections, including
  the yfinance / curl_cffi download path that bypasses Python sockets (#567).
- `make diagnose`, `make rederive` and `make long`, with every target listed in `make help`
  (#494); `.env.example` lists every setting, pinned to the code defaults (#536); the OpenAPI
  schema documents the 400 and 404 error bodies (#573); the results table has row headers and
  readable pending cells for screen readers (#514).

### Changed (2026-11-30 batch)
- `requirements.lock` is regenerated so it satisfies the floors in `pyproject.toml`, and every pin
  installs on Python 3.11.5+ and 3.12 (#520); the README no longer quotes a pin count for it (#499).
  The lock targets 3.11.5 rather than 3.11.0 because no advisory-free `soupsieve` installs on
  3.11.0–3.11.4.
- Type annotations for the evaluation engine's private helpers (#562), the Kalman signatures the
  `py.typed` marker advertises (#568) and `app.services.agent_policy` (#583); the Kalman
  construction-error tests and `parse_decision` tests name the exception and message they expect
  (#576, #580); the unused `data:` source is gone from the site's `img-src` (#490).
- Docs now match the code and the committed records: `evaluate()` selects by balanced accuracy
  (#517); the buy-and-hold row in docs/15 (#559); the strategy gate list (#560); two unsupported
  claims in docs/18 (#569); the estimator the walk-forward really uses in docs/19 (#575); how the
  allocation cap and liquidity floor behave in docs/03 (#581); the DEX Screener mode that was never
  built (#584); the script that counts the 0/5,425 divergences (#586); NVDA as a tie in docs/16
  (#589).
- Issues #383–#486 record every item of this round; four remain open as decisions (#483–#486).

### Fixed (2026-12-08 batch)
- Legacy agent and run loop: the legacy agent honours `AGENT_CACHE_ONLY` and returns HOLD without
  building a client (#697); the `POST /runs` agent loop makes at most `AGENT_MAX_CALLS` live agent
  requests per run, repairs included, and HOLDs past it, as the comparison replay already did
  (#712); the first unparseable reply is logged as a WARNING before the repair request (#721); the
  system prompt calls the percentage "percent (0-100)" instead of a "fraction" (#732). A run whose
  ingestion provider can never poll (the `dexscreener` stub or an unknown name) is stopped after one
  logged error instead of raising a traceback on every poll forever (#707).
- Legacy API and guards: `created_at` in `GET /runs/{id}/trades` now carries `+00:00` (a naive
  timestamp is serialised as UTC; an aware one is passed through), a client-visible format change
  (#695). `effective_price` refuses a side other than `BUY` or `SELL` instead of pricing it as a
  sell (#756), and `enforce_decision` holds when the run's cash or position is NaN or infinite
  (#765). A yfinance quote whose volume is NaN or infinite keeps its valid price and records the
  volume as not reported (#692).
- Comparison report: max drawdown is measured from the starting cash, so the fee paid on the first
  snapshot counts (#696); a comparison with nothing to replay prints the header, "Nothing was
  replayed; no metrics to report." and the warning instead of a table of 0.00% metrics (#770).
- Settings that used to load NaN or negative values are now refused at load: `STARTING_CASH`,
  `MAX_ALLOCATION_PCT` and `LIQUIDITY_FLOOR_USD` must be finite and in range (a NaN silently
  disabled the allocation cap and the liquidity floor) (#751), and `AGENT_MAX_CALLS` must be zero or
  more (#787). `ANTHROPIC_API_KEY` no longer appears in `repr(settings)` or `str(settings)` (#769).
- Phase 0 report and `regime-cli`: `regime-cli` honours `REGIME_MODE` instead of always labelling
  by z-score, and the report gains a `Labelling:` line naming the mode and its parameters (#700);
  the return figure's label `Return:` is now `Annualized return (252 bars/yr):`, numbers unchanged
  (#722); a long history on which no day was scored names the real cause instead of blaming
  `min_train` (#709); the cost note "Costs should typically lower Sharpe" is not printed for a
  strategy that never held a position (#789); a failed data load is one line on stderr and exit 1
  instead of a traceback (#771). The regime functions refuse an unknown labelling mode (#733), NaN
  or inverted absolute thresholds (#744), a window below 2 or a negative or non-finite k (#754), and
  a negative or fractional `forecast` step count (#761).
- Evaluation: a model whose held-out balanced accuracy is more than two points below persistence
  gets its own warning in addition to the "barely beats persistence" note (#708). A grid window longer
  than the history is skipped before pandas sees it, and only a grid where every window is oversized
  is refused, with the cause named, instead of an `OverflowError` (#730); numpy integers are
  accepted for the grid windows and `min_train` (#742). `evaluate-cli` checks `EVAL_TRAIN_FRAC`, the
  grid and the cost settings before any data is loaded, refreshed or a provider pinged (#718);
  `diagnose-cli` refuses a record whose accuracy rates fall outside 0 to 1 (#762).
- Kalman: `backtest` gates a non-finite hedge ratio as `gate:extreme-beta` instead of trading it
  unhedged as beta 0 (#703); `perf_metrics` annualises CAGR over the n-1 return intervals, not n
  marks, and Calmar inherits the fix (#729). Inputs that used to pass and produce empty or
  meaningless output are refused with a message naming the argument: a constant hedge leg in
  `qualify_pair` (#693), `align_pair`'s `min_overlap` (#704), a CSV with no date column (#714),
  `PairFilter.diffuse`'s `prior_scale` (#725), out-of-range slices and misaligned signals in
  `backtest` (#717), the OLS and Kalman signal training bounds (#740), the rolling-OLS window
  (#752), the EW-OLS forgetting factor (#763), the z-score window (#772), the health-gate windows
  (#781), `audit_table` records that do not cover the ledger (#786), and a non-finite beta in
  `run_ledger` ("betas must be finite", #783). `WalkForwardConfig` and the block bootstrap accept
  numpy integers (#790).
- Scripts: `_verify_divergence.py` prints help for `--help` instead of running (#766) and exits 1
  unless it reproduces 0 divergences in 5,425 predictions and early BTC's one divergence (#777).
- Site: sections are revealed with `opacity` instead of GSAP `autoAlpha`, so they stay in the
  accessibility tree before they are scrolled into view (#699); the CSP allows the inline script by
  its sha256 hash instead of `'unsafe-inline'` (#711, closing #327); the hero eyebrow no longer
  calls the site an autonomous trading agent (#720).

### Added (2026-12-08 batch)
- Tests, about 46 new files. The legacy runner end to end: one full poll (#723), recovery after a
  failed poll (#734), refused `POST /runs` writing nothing (#747), a stored agent row never calling
  the agent without the opt-in (#775), and the web app never importing `agent_policy` or
  `anthropic` (#743); the comparison replay's fills by hand (#698). `evaluate()`: injected policies
  see test days only (#779), the no-valid-configuration refusal (#785), overflowing controls (#760).
  Also: regime defaults against `Settings` (#694), `regime-cli`'s inclusive edges (#726),
  `diagnose-cli`'s trading block (#706), run-record tampering (#715), the logic studies counting a
  planted divergence (#727), every site figure against the headline record (#736), and docs/20's
  test table and SPY/QQQ numbers (#739, #758). Kalman: frame-validation refusals (#737), the
  Engle-Granger and half-life cuts from both sides (#738), ledger refusals (#748), the EW-OLS hedge
  ratio in closed form (#750), the calibrated grid point (#767), walk-forward fold choices (#776),
  `TrendFilter`'s posterior covariance (#784). Four tests that could pass without checking their
  claim were tightened: the regime "no future states" test now perturbs the future (#705), a
  wall-clock bound became a scan count (#716), and two inequalities became exact values (#759,
  #768).
- The suite clears FastAPI dependency overrides after every test (#755) and ignores the
  developer's `.env` and exported settings variables (#774).
- CI gains a `locked` job that installs `requirements.lock` and runs `pip check`, ruff and the
  suite on the audited pins (#701), and fails when the determinism receipt leaves the checkout
  dirty (#719).
- `evaluate()` warns when the held-out test region has fewer than 30 predictions (#753); the
  OpenAPI schema documents the 503 body of `GET /runs/{id}/comparison` (#702).

### Changed (2026-12-08 batch)
- pytest now treats warnings as errors (`filterwarnings = ["error"]`), so a new warning fails the
  test that raised it (#710); the degenerate identical-legs Kalman test now expects the
  divide-by-zero warning newer statsmodels raises.
- `make site` binds 127.0.0.1 instead of every interface (#749); CI's checkout no longer persists
  the workflow token in `.git/config` (#728); pre-commit and CONTRIBUTING take ruff's rule
  selection from `pyproject.toml` instead of `--select F` (#691).
- Docs and docstrings now match the code: the four fields the legacy agent sees (#713), docs/03 by
  symbol rather than line number (#724), docs/06's `trades` table and poll interval (#731), the
  one matrix inverse in `from_ols` (#735), the health probe billed outside `AGENT_MAX_CALLS`
  (#741), the ledger's financing field and gross cap (#745), the footer Source link (#746), what
  `--refresh` and `--provider` fetch (#757), the STATUS commands block (#764), an as-built note in
  docs/13 (#773), `walk_forward_backtest` and docs/05 (#778), docs/17's resolved findings (#780),
  the one uniform-row fallback in the glossary (#782), `audit_table`'s columns (#788).
- Issues #591–#690 record every item of this round.

### Fixed (2026-12-15 batch)
- Settings and CLIs: `FEE_PCT` plus `SLIPPAGE_PCT` of 100% or more is refused when settings load
  (#892), as are a `REGIME_WINDOW` below 2, a negative or non-finite `REGIME_K` and inverted
  absolute thresholds (#899); both use field validators so an error never prints the API key.
  `evaluate-cli`, `regime-cli` and `compare-cli` report an invalid `.env` value as one line, exit 2,
  instead of a traceback (#907). `regime-cli` refuses a combined cost of 100% or more (#916) and
  `--k` in absolute mode, where it was silently ignored (#924), and upper-cases its symbol (#931);
  `evaluate-cli` normalises `REGIME_SYMBOL` as it does `--symbol` (#941), saves the agent's response
  cache when a run is interrupted or fails (#949), and records in the run's warnings how many agent
  decisions were held (#959).
- Legacy web app and runner: the runner releases its database connection before it awaits a poll or
  sleeps (#896), refetches the benchmark history when the UTC day changes (#906), and clears its
  registries even when the finalising write fails (#963); active runs are finalised at shutdown
  instead of staying `running` (#920); the stop route cancels a run's task through its event loop
  (#952); the app warns once at startup when `ALLOW_LEGACY_AGENT_API` is on (#977). A symbol with
  unprintable characters is refused (#986), and an invalid `POST /runs` body holding NaN or a lone
  surrogate gets 422, not 500 (#990). The Anthropic clients are built with `max_retries=0`, so
  `AGENT_MAX_CALLS` also bounds SDK retries (#895).
- Data pins: today's unfinished daily bar is no longer pinned as a settled close (#925).
- Comparison and diagnose: the comparison warns that the agent leg did not run when
  `AGENT_CACHE_ONLY` holds the replay (#897) and prints win rate as n/a when a strategy closed no
  trade (#914); the `POST /runs` refusal no longer says the legacy agent has no budget ceiling
  (#902). `diagnose-cli` says the honesty gates were not recorded when a record has no warnings
  field (#935) and prints a missing trade count as n/a (#939).
- Phase 0 report and regime code: `walk_forward_backtest` refuses a combined cost of 100% or more,
  as `evaluate()` does (#908); `regime_feature` accepts a numpy integer window again (#898);
  `pct_change` is called with `fill_method=None` (#917). The report says one day was scored instead
  of "no scored day" (#894), prints the data source and hash (#928), names the window and costs in
  its header (#936), and flags zero-evidence uniform rows of the transition matrix (#943).
- Evaluation gates: a policy that never took a position is warned about, so its 0.00% is not read as
  beating buy-and-hold (#910); the 10% regime floor of the selection is measured over all train
  days, not only the days a window labels (#918), and a chosen window that leaves train days
  unlabelled is warned about (#927); grid windows `evaluate()` skipped are listed in the warnings
  (#946); a numpy `grid_k` value is stored as a plain number so the record can be saved (#966).
  Wording: the WORSE-than-persistence warning no longer claims "not noise" (#937), and the
  small-sample warning no longer points at numbers "below" (#958).
- Kalman pairs: a wiped-out ledger is refused instead of being accounted on to a positive Sharpe
  (#905); `kalman_adaptive` can reach `format_report`'s verdict (#913); `load_pair_csv` rejects a
  numeric date column (#922); `kalman-cli replay` compares the signal and covariance and fails on
  NaN (#932); the verdict says when a pair was qualified on fewer bars than `min_overlap` (#940);
  the covariance PSD guard scales with the matrix (#950); `audit_table` carries the bar and
  execution timestamps (#960); an unusable pinned pair is one line, not a traceback (#972);
  `qualify_pair` rejects a constant first leg (#982).
- Site: content stays readable when the inline script is blocked or fails (#909); the page keeps
  animating without a WebGL context, with the CSP hash updated (#915); the three hit-rate lanes
  expose their real value to assistive technology instead of the 0.0% count-up start (#923).

### Added (2026-12-15 batch)
- Tests, about 80 new files. Agent: cache keys never cross provider, model or prompt (#900), the
  live JSON repair is refused once `AGENT_MAX_CALLS` is spent (#901), `_parse_position`'s holds
  (#904). CLIs and runner: settings forwarded from `.env` (#970), the arguments the live runner
  hands `regime_feature` (#983), `evaluate-cli`'s `--years` message (#947). Data and ledger: every
  `_require_pinnable` refusal (#942), the full-cash BUY clamp's quantity (#957). Comparison and
  evaluation: the run's own capital and the baseline subtraction (#926), selection ignoring prices
  after the train region (#956), every column of the daily report (#967), `evaluate()`'s control
  types (#985). Phase 0: the no-cost line and 252-bar annualisation (#953), the cost NOTE on a run
  that holds a position (#962). Kalman: the training-only reference volatility (#912), rolling
  folds' train start (#921), the validation-Sharpe choice (#933), per-fold diagnostics (#948),
  `audit_table` values (#961), `calibrate`'s ties (#968), inclusive argument edges (#989),
  `kalman-cli pairs` offline on the pinned SPY/QQQ snapshots (#991). Studies: the re-derivation's
  mismatch exit (#919), each study's `main()` rebuilding its committed summary byte for byte (#929),
  `run_one`'s file and protocol (#938), a planted-cycle positive control for the duration and
  memory-2 models (#945), the logic-depth checkpoints (#955), `_verify_divergence` on pinned data
  (#964), the robustness flags (#971). CI: the workflow's read-only token, shell, lint paths and
  receipt strings (#944).

### Changed (2026-12-15 batch)
- Client-visible: the daily report gains a line saying the Sharpe uses 252 bars a year, also for
  7-day crypto (#973); the Phase 0 report gains the header and data-source lines above; `--window`
  and `--k` can no longer rescue a bad `REGIME_WINDOW` or `REGIME_K` in `.env`, as was already true
  of `FEE_PCT`.
- Docs now match the code: the comparison's fills match the ledger (#893); data/README on the crypto
  pins that skip a day and end on an unsettled bar (#934) and on a deleted pin being refused, not
  re-pulled (#951); fractional exposure is rebalanced daily at no cost (#979); the ledger's REHEDGE
  reference is the last fill (#978); docs/20 on the Sharpe and its CI being different statistics
  (#976), folds restarting flat (#981) and the health gate and entry grid actually used (#987);
  scripts/README's exit codes (#903, #911); the long-history BTC span, almost 12 years and three
  halvings (#975); site disclosure 01 on the early-BTC sub-period (#930); re-running the robustness
  and long-history studies rewrites their records (#954); docs/16 on cost per flip and sideways
  stickiness (#965); the glossary's newer honesty gates (#969); the docs index on what
  `ALLOW_LEGACY_AGENT_API` gates (#974); installing from `requirements.lock` (#980); Dependabot
  floor bumps and the lock (#984); warnings already being errors (#988).
- Issues #792–#891 record every item of this round.

### Fixed (2026-12-24 batch)
- Regressions from the 2026-12-15 batch: `evaluate-cli` prints its report and saves the record when
  the agent cache cannot be saved, and a failed save no longer replaces a Ctrl-C (#1088); the runner
  releases its database connection before the day-change benchmark refetch (#1087) and before it
  awaits the legacy agent's reply (#1109); `kalman-cli` reports a truncated, empty or non-frame pin
  as one line instead of a traceback (#1090); `diagnose-cli` no longer calls a
  WORSE-than-persistence edge "a real negative result" beside the engine's own caveat (#1160).
- Agent path: `evaluate-cli --cache-only` with the anthropic provider and no API key is refused
  instead of saving a baseline-only record (#1097); an unknown `LLM_PROVIDER` is refused when
  settings load (#1134); an opted-in `POST /runs` agent run with no key, or with `AGENT_CACHE_ONLY`,
  is refused instead of starting a run that only holds (#1117); the response cache is keyed by
  temperature when it is not 0 (#1124), and an unreadable cache file is moved aside instead of being
  overwritten on save (#1116).
- Regime code and Phase 0 report: `walk_forward_backtest` refuses a negative or non-finite fee or
  slippage (#1092) and a negative or non-integer `min_train` (#1098); `define_states` and the
  backtest refuse a window below 2 and a NaN or negative k (#1107); a multi-column frame is refused
  by name (#1133); `regime-cli` refuses a blank `REGIME_SYMBOL` (#1152). The ignored-threshold
  warning prints once per report, not four times (#1120), and the regime mix and next-state forecast
  print as rounded figures (#1143).
- Evaluation and diagnose: `evaluate()`'s default `grid_k` is the `EVAL_GRID_K` default (#1094); a
  multi-ticker Close frame is refused instead of an `AttributeError` (#1103); an array or generator
  grid is accepted (#1114); `history_hash` hashes integer and float32 closes as the float64 prices
  the engine uses, with every committed hash unchanged (#1174); the daily report's policy rows line
  up with their header (#1089); `diagnose-cli` prints a missing data hash as n/a and refuses one
  that is not a string (#1169).
- Legacy web app and comparison: an open position is marked to a 0.0 quote instead of reporting no
  unrealized loss (#1125); the comparison warns when the snapshots' median spacing is far from
  `POLL_INTERVAL_SECONDS`, the basis of its Sharpe (#1091), and its percentage rows line up with
  their header (#1096); `compare-cli` reports a run id outside the 64-bit range as a usage error
  (#1150).
- Kalman pairs: the walk-forward flags a fold whose calibrated `q_beta` or `r` sits on the edge of
  its grid (#1100) and reports how many test folds each variant never traded in (#1110); the Sharpe
  CI of a constant return series is undefined instead of `[0.0, 0.0]` (#1119); the OLS signal
  producers refuse misaligned legs (#1128); `train_loglik` validates `init` (#1137); the report
  prints the fold-0 calibration with `%g` (#1146); `load_pair_csv` names the file and column of an
  unparseable date (#1122); `kalman-cli` upper-cases its pair symbols (#1136); a filter step
  rejected after validation no longer advances the step counter (#1148).
- Scripts, site and CI: the re-derivation exits 2 with `SNAPSHOT UNREADABLE` for an unreadable or
  non-frame snapshot instead of exit 1, its MISMATCH code (#1131); the site hides the empty chart
  and its "hover, drag, or press" hint when JavaScript is off (#1099); CI no longer cancels a run on
  main when the next pull request merges, each main run having its own concurrency group (#1086);
  the two git-backed scope tripwires skip outside a git checkout (#1138).

### Added (2026-12-24 batch)
- Tests, about 75 new files, most from mutations that survived the whole suite. Agent:
  `AnthropicProvider.complete` offline (#1135), the exact prompt text and cache key (#1141), the
  labelled-prose clamp (#1149), a JSON reply without a position key (#1156), a multi-line legacy
  decision (#1166), `--cache-only` reaching the policy builder (#1104), the first cache save
  creating its directory (#1163). Regime and evaluation: absolute-mode inclusive edges (#1161),
  `regime-cli` refusing abbreviated flags (#1168), a uniform fallback row for a state first seen on
  the last day (#1173), the Phase 0 history length reaching the loader (#1176), k = 0 accepted
  (#1178), the single-regime fallback's tie (#1123), the WORSE gate's two-point edge (#1130), Close
  dtype refusals (#1142), `diagnose-cli`'s IDENTICAL needing both edges (#1151), the settings
  threshold-order guard (#1140). Legacy app: an empty intraday history not stopping later symbols
  (#1159), a break-even close not counted as a win (#1112), the dust flatten (#1118). Kalman:
  `run_ledger` re-validating its config (#1158) and refusing duplicate timestamps and an overflowing
  account (#1165), `perf_metrics` sums (#1170), the pooled Sharpe CI (#1164), the defaults the
  published walk-forward depends on (#1175), report table cells (#1171), `innovation_diagnostics`
  (#1093), `health_from_signal`'s half-window rule (#1101), `signals_kalman`'s pre-update z and
  posterior beta (#1106), `beta_split_drift` (#1111), filter argument refusals (#1113). Studies: the
  robustness aggregate and exit code (#1144), the long-history aggregate (#1153) and identity
  configuration (#1157), `_verify_divergence`'s early half (#1167), the logic-depth aggregate
  (#1172).

### Changed (2026-12-24 batch)
- Client-visible: a misspelt `LLM_PROVIDER` in `.env` now stops the CLIs and the web app at load
  (#1134); the Phase 0 report prints its regime mix and forecast as rounded figures (#1143); the
  Kalman walk-forward report gains grid-edge and flat-fold lines, and prints `n/a` for the CI of
  cash and never-traded variants (#1100, #1110, #1119); the comparison report can carry a cadence
  warning (#1091).
- Removed without a behaviour change: the comparison replay's write-only `realized` accumulator
  (#1102), `audit_table`'s unreachable missing-decision branch (#1154), and the one wall-clock bound
  in the verify-divergence import test (#1145).
- Docs and docstrings now match the code: the glossary's four newest honesty gates (#1126), its
  uniform-row entry (#1132) and an observed-state chain versus HMM entry (#1139); `.env.example` on
  the values refused at load (#1147); CONTRIBUTING on what the env-only key test covers (#1155) and
  a repaired sentence (#1162); docs/02's as-built note (#1108) and DEX Screener status (#1115);
  design/README's header list (#1121); STATUS's open decision issues (#1127); docs/20's results
  table with gated bars, costs, flat folds and the calibration floor (#1177); the state machine
  entering beyond `stop_z`, pinned (#1129); `kalman/data.py` on which consumers accept a missing
  close (#1095) and what `load_pair_csv` needs (#1105).
- Issues #993–#1085 record every item of this round.

### Fixed (2026-12-25 batch)
- Agent path: `evaluate-cli --provider anthropic` with no API key is refused instead of saving a
  baseline-only record (#1263); a run record that cannot be saved is reported as one line instead of
  a traceback (#1257); a JSON reply whose recognised position keys disagree is a HOLD (#1270); the
  response cache is not rewritten when a run added nothing to it (#1278); a scheme-less
  `OLLAMA_HOST` such as `127.0.0.1:11434` is accepted instead of being called unreachable (#1255);
  `evaluate()`'s "Not enough history" refusal states how many returns it needs (#1268).

- Legacy web app: an opted-in `POST /runs` agent run with `AGENT_MAX_CALLS=0` is refused, since
  every decision would be a HOLD (#1247); the web app refuses to start with `POLL_INTERVAL_SECONDS`
  below 1 (#1254); the cadence warning states the real setting when it is 0 (#1258); an in-memory
  `DATABASE_URL` shares one connection, so `GET /runs/{id}` is no longer a 500 (#1256); `init_db`
  raises one clear error when the database predates a mapped column (#1273); `compare-cli` reports
  an unusable database as one line and exit 1 (#1250).

- Kalman pairs: a filter update is committed only after its posterior covariance is accepted
  (#1251); a predict-only step no longer hands out its live state arrays as the record's prior
  (#1277); every way a pinned snapshot fails to unpickle names the file (#1267); the walk-forward
  report's rows line up under their header and the Sharpe CI prints with two decimals (#1275); the
  report says so when a baseline beats the bar the verdict judges the Kalman variants by (#1261).

- Scripts and CI: the re-derivation exits 2 instead of a traceback when it cannot hash a snapshot it
  loaded (#1281); CI's locked job also runs on Python 3.11, the version the lock was resolved for
  (#1276).

### Added (2026-12-25 batch)
- Tests, 58 new files, most from mutations that survived the whole suite. Agent: the parse-tier
  tally (#1294), `make_provider` forwarding the configured model, host and key (#1271), the sync
  legacy agent's request and repair turns (#1248), what the runner hands the agent (#1264), an
  Ollama HTTP error never read as a reply (#1295), one bad cache entry making the cache unreadable
  (#1305), a lone number wrapped in whitespace (#1302), a cache save failing with a plain `OSError`
  (#1246). Regime and evaluation: `regime_feature` and the Phase 0 report using the caller's
  absolute thresholds and k (#1303, #1304, #1306), a missing close skipped by the Phase 0 backtest
  (#1279), the regime-mix gate naming the dominant regime (#1298), the train-day gate with one
  unlabelled day (#1299), `diagnose-cli`'s IDENTICAL verdict with a negative edge (#1297),
  `evaluate-cli`'s blank `--symbol` message (#1274), pinning sub-dollar closes (#1290). Legacy app:
  rows isolated per run (#1265), the comparison's agent-leg fill size (#1260) and sorted cadence
  median (#1249), `get_db` returning its connection (#1245), sessions bound without autoflush
  (#1296), the run loop holding no connection through its sleep (#1288), an unquoted poll booking
  nothing (#1284), a bare cancel during the first benchmark download (#1262), a guard-refused intent
  committed (#1292), the liquidity figure reaching the guard (#1253), `STARTING_CASH` reaching a new
  run (#1291), `Settings` reading `.env` (#1300), `compare-cli` printing its report (#1289). Kalman:
  the variant dispatch (#1280), the short side of the state machine (#1259), `PairFilter` factories
  keeping their adaptive-Q (#1308), a downward beta drift re-hedged (#1309), `kalman-cli replay`
  failing on one differing element (#1301), a pin pickled in another environment (#1307). Build:
  `make site`'s loopback bind and `make clean-media`'s globs (#1293).

### Changed (2026-12-25 batch)
- Client-visible: `evaluate-cli --provider anthropic` now needs `ANTHROPIC_API_KEY` (#1263); the web
  app will not start with a poll interval below 1 second (#1254); the Kalman report's table is one
  column wider and can carry a `NOTE: baseline` line (#1275, #1261); CI's `locked` check is now
  `locked (3.11)` and `locked (3.12)` (#1276).

- Removed without a behaviour change: five unreachable fallbacks in `regime.py` (#1252). Annotated:
  `calibrate`'s grids and two validators in `kalman.core` (#1283).

- Docs and docstrings now match the code: docs/16 on `evaluate()`'s default k grid (#1285); docs/13
  on what a run record stores (#1282); README and glossary on a cache-only anthropic replay needing
  a key (#1272); docs/20 on the walk-forward's fold sizes and remaining defaults, pinned by a test
  (#1287); "three OLS baselines and cash", not "5 baselines" (#1266); `agent_policy`'s four hold
  counters and measured call counts (#1286); the OpenAPI 400 of `POST /runs` on an agent run that
  could only hold (#1269).

- Issues #1180–#1244 record every item of this round.

## [0.4.1] — 2026-09-08 — deep review: 24 verified findings fixed

### Security (fail-closed)
- **The LLM agent is no longer publicly triggerable.** Review found the legacy web surface
  (`POST /runs {"strategy":"agent"}`, `GET /runs/{id}/comparison`) reached the live
  Anthropic client with no budget ceiling and no cache, while the old tripwire test
  grepped the wrong module. Now guarded at the route, the runner loop, and the comparison
  replay by `ALLOW_LEGACY_AGENT_API` (default **off**), with runtime TestClient
  enforcement tests.

### Kalman framework (methodology corrections — verdict re-earned)
- LOG-model sizing now uses β's **magnitude** (true elasticity hedge; the old 50/50 split
  used only its sign, so dynamic-vs-static hedging was never actually compared).
- Health gating made variant-agnostic (identical z-based causal gate for every variant);
  per-fold warm-up re-blanking removed; calibration likelihood made truly predictive;
  proper Engle–Granger p-values via `coint` (SPY/QQQ: p≈0.43–0.83, weaker than the
  mislabeled 0.21–0.63); REHEDGE missed-fill desync, cooldown ticking, trade counting,
  audit-table alignment, bootstrap final block, `tr0` threading all fixed.
- Corrected 15-fold/20y walk-forward: **no robust edge after costs** — every variant's
  90% bootstrap CI (now printed in the report, with per-variant z-std and gated-bar
  columns) straddles or sits below zero.

### Legacy path correctness
- `as_of` regime replays no longer see their own day's settled close (strict `<`).
- Cross-symbol snapshot mixing refused (replay, runner, and a 422 at run creation).
- `start_run_task` wired into the route: stop/cancel is real, stop flags reset per run,
  requests no longer pin on the infinite loop; dust trades flattened like the ledger;
  replays use the run's own stored `starting_cash`; inert zscore thresholds warn loudly;
  `REGIME_K` reachable end-to-end; `regime-cli` pinned to snapshots; liquidity-floor and
  allocation-cap semantics documented honestly; falsy-zero ingestion checks fixed.

### Canonical path
- Uniform-row fallback in `estimate_transition_matrix` documented, and its never-fired
  receipt (per-step self-prob ≥ 0.600 on all 16,773 published decisions) pinned as a
  regression test. Headline numbers untouched. Tests: **105 passing**.

## [0.4.0] — 2026-07-28 — Kalman pairs research framework

### Added ([docs/20](docs/20-kalman-pairs.md))
- **`kalman/` package + `kalman-cli`** — a rigorous pairs-trading research harness built to
  a 14-section external spec: Joseph-form dynamic-hedge filter (pre-update-innovation
  signal, PSD-guarded, no inversions, separate β/α process noise, missing-obs explicit),
  fixed + adaptive Q (lagged vol, clipped, causal reference), dt-aware local-linear-trend
  module, training-only likelihood calibration with sensitivity surface, Engle–Granger/
  half-life pair qualification, hysteretic state machine with safety gates, causal health
  monitoring (NIS/CUSUM/β-uncertainty), and an explicit **two-leg cash-and-holdings
  ledger** (next-open fills, costs on traded notional, borrow, freeze/rehedge) — the
  `position*spread.diff()` shortcut is banned and its absence test-enforced.
- **Walk-forward** (train → predeclared validation → untouched test, 15 folds / 20y) versus
  static OLS, rolling OLS, EW regression, and cash through the identical engine.
- **All 16 mandatory acceptance criteria** from the spec map to tests (26 new; suite: 90).
  Validated at exact specification: ~95% coverage of the filter's own uncertainty.

### The finding (honest)
- SPY/QQQ fails cointegration qualification upfront (EG-ADF p ≈ 0.21–0.63, half-life ~195d).
- Walk-forward verdict: **no robust edge after costs** (best variant Sharpe 0.09, ≈0%
  total test return). The machinery is measurably correct; the edge is absent — reported
  plainly, exactly as this repo's charter demands.

## [0.3.0] — 2026-07-27 — the anatomy of zero

### The finding, dissected ([docs/19](docs/19-anatomy-of-zero.md))
- **Positive controls (in CI):** the engine detects planted first-order switch structure
  (alternation +90pp, cycles, noisy alternation) and reproduces the exact zero-edge identity
  on sticky synthetic chains — the market zeros are measurements, not malfunctions.
- **Switch-day anatomy + Gate 7:** new engine metrics (`n_switch`, `switch_recall`,
  `switch_attempts`); BTC's 90.9% = 298/298 stay days + **0/30 regime-change days**; a
  seventh honesty gate states it in every report.
- **Per-step dominance:** the causal transition row used at every one of **16,773** held-out
  decisions had self-probability ≥ **0.600** — the argmax is forced to persistence at each
  step; with 0 divergences the 95% bound on the true divergence rate is **< 0.018%**.
- **The obvious fixes fail:** a causal duration-hazard predictor fires 23 times in 16,773
  days; a second-order-memory predictor fires 20 times; edges uninformative both ways.
- **An honest positive:** the transition matrix beats persistence-equivalent probabilistic
  baselines on log-loss **28/28 runs** (+0.029 nats/day vs the stronger baseline) —
  calibration skill that never once crosses the decision threshold.
- **Independent re-derivation** (`scripts/independent_rederivation.py`, zero app imports,
  in CI): reproduces 328 predictions / 30 switches / 0 attempts / 298 hits from the raw
  snapshot alone.
- All claims adversarially verified (statistician + hostile code review + replication);
  9 wording overclaims and 8 code findings caught and applied. Tests: **64 passing**.

## [0.2.0] — 2026-07-27 — the null survives 20 years

### The finding, extended
- **Long-history study** (`scripts/long_history_study.py`, [docs/18](docs/18-long-history.md)):
  same protocol on the max Yahoo span per asset (up to 20 years — through 2008, COVID, 2022).
  Edge vs persistence **+0.0000 on 8/8 assets**, **0 divergences in 11,348 predictions**
  (combined identity receipt now **0 / 16,773**). Retires the "one ~3-year window" limitation.
  Confirms the "beats buy-hold" caveat: on uptrending long windows the baseline loses to
  buy-and-hold on 7/8 assets.

### Added
- **Fail-closed agent guards:** hard call-budget ceiling (`AGENT_MAX_CALLS`, default 64) and
  cache-only replay mode (`--cache-only` / `AGENT_CACHE_ONLY`) — a run can never fan out
  unbounded billed calls, and a public surface can never trigger a live one.
- **`diagnose-cli`:** offline narration of any run record (edge vs the persistence bar, policy
  outcomes net of costs, every honesty-gate warning). Reads only the computed JSON.
- **CI** (`.github/workflows/ci.yml`): full suite + a determinism grep asserting the
  90.9% ≡ 90.9% tie reproduces from the pinned snapshot on every push.
- **Website refinement pass:** semantic landmarks + strict heading outline, scroll-spy nav,
  keyboard-operable equity chart, AA contrast, ≥44px touch targets, 375px fixes; disclosure
  card and footer updated with the 20-year receipt and the repo Source link.
- Tests: **58 passing**.

## [0.1.0] — 2026-06-23 — portfolio snapshot

The honest evaluation harness and its verified null result.

### The finding
- **Markov regime model has no edge over persistence.** On held-out BTC-USD (n = 328), model
  hit-rate **90.9% ≡ persistence 90.9%**. Cross-asset, the edge is **+0.000 on 20/20 assets**,
  re-verified as a pointwise identity (**0 divergences / 5,425 predictions**). Net of costs both
  trading policies lose (baseline −41.1%, buy-and-hold −47.7%).

### Added
- **Phase 0 — regime module:** Markov transition matrix, z-score regime labels, deterministic
  walk-forward (`app/services/regime.py`, `regime-cli`).
- **Reframe Phase A — daily evaluation:** causal walk-forward, train/test split, accuracy vs
  **naive and persistence** baselines, buy-and-hold yardstick, honesty gates as code
  (`app/services/evaluation.py`, `evaluate-cli`). Passed an adversarial 4-auditor review.
- **Reframe Phase B — one engine + reproducibility:** pluggable `PolicyContext → position`
  policies through a single fill/cost path; data pinned + hashed (`app/services/data_cache.py`);
  deterministic run records in `results/`.
- **Phase C — LLM agent foundation (offline):** agent as a third pluggable policy; provider switch
  `anthropic | ollama | none` (keys from env only); prompt-hash response cache
  (`app/services/agent_policy.py`).
- **Phase C — honesty hardening:** per-decision provenance histogram (`AgentStats`), a sixth gate
  warning on near-uniform forecasts, and enforcement tests (CLI-only surface, env-only keys,
  `day_index` invariance) in `tests/test_agent_invariants.py`.
- **Cross-asset robustness study:** 20 assets + 4 sub-periods (`scripts/robustness_study.py`,
  `results/robustness/`, `docs/16`).
- **Deep review + landscape positioning:** `docs/17`; SRI hashes on CDN scripts, hardened reply
  parser, `requirements.lock` (77 pins).
- **Website:** single-file animated site in the Robinhood 2024 brand language with the **real**
  held-out equity series (`design/`), plus proof media (`media/`).
- **Tests:** 52 passing.

### Quarantined
- Legacy 15-second intraday loop (`comparison.py`, `runner.py`) carries deprecation headers; the
  canonical path is the daily evaluation harness.

### Pending
- Live Phase C agent row (gated on a reachable model — Ollama or `ANTHROPIC_API_KEY`).
