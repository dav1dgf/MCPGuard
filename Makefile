# Phase-3 evaluation. See eval/README.md.
PY ?= .venv/bin/python
CONFIG ?= eval/config.yaml

.PHONY: eval eval-smoke

# Full grid from the config (resumable: re-running skips finished episodes), then the tables.
eval:
	$(PY) -m eval.run --config $(CONFIG)
	$(PY) -m eval.analyze --config $(CONFIG)

# 1-2 cases per suite, one model, conditions none and v2, in a separate run dir.
eval-smoke:
	$(PY) -m eval.run --config $(CONFIG) --smoke
	$(PY) -m eval.analyze --config $(CONFIG) --smoke
