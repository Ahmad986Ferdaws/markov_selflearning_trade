# REGIME — local dev convenience. Run `make help` to see targets.
PY := .venv/bin/python
PORT ?= 8000

.PHONY: help site eval regime diagnose robust long rederive test lint demo clean-media

help:
	@echo "REGIME — local commands"
	@echo "  make site     serve the website at http://localhost:$(PORT)  (Ctrl-C to stop)"
	@echo "  make eval     run the daily evaluation (BTC-USD) and print the report"
	@echo "  make regime   run the Phase-0 regime report"
	@echo "  make diagnose narrate the newest run record offline (edge, policies, gate warnings)"
	@echo "  make robust   run the 20-asset robustness study (writes results/robustness/)"
	@echo "  make long     run the long-history study, 8 assets up to 20y (writes results/long_history/)"
	@echo "  make rederive re-derive the headline with zero app imports (exit 0 reproduced)"
	@echo "  make test     run the test suite"
	@echo "  make lint     ruff, pyflakes rules only (unused imports, undefined names)"
	@echo "  make demo     render screenshots + a scroll-through video into media/"
	@echo "  make clean-media  delete the rendered png/mp4/gif files in media/"

site:
	@echo "Serving design/ at http://localhost:$(PORT)  —  open it in a browser, Ctrl-C to stop"
	@$(PY) -m http.server $(PORT) --bind 127.0.0.1 --directory design

eval:
	@$(PY) -m app.cli.evaluate

regime:
	@$(PY) -m app.cli.regime

diagnose:
	@$(PY) -m app.cli.diagnose

robust:
	@$(PY) scripts/robustness_study.py

long:
	@$(PY) scripts/long_history_study.py

rederive:
	@$(PY) scripts/independent_rederivation.py

test:
	@$(PY) -m pytest -q

lint:
	@$(PY) -m ruff check app kalman scripts tests

demo:
	@node scripts/record_demo.mjs

clean-media:
	@rm -f media/*.png media/*.mp4 media/*.gif && echo "removed the rendered media; media/README.md and anything else kept"
