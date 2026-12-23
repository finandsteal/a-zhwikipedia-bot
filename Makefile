PYTHON ?= python3

.PHONY: test vip dataset train check once

test:
	$(PYTHON) -m unittest discover -s tests -v

vip:
	$(PYTHON) -m tools.collect_vip --start 2026-06 --end 2026-11

dataset:
	$(PYTHON) -m tools.build_dataset --days 35 --max-pos 1800 --negatives 2500 --workers 6 --resume

train:
	$(PYTHON) -m tools.train --data data/dataset.jsonl --out artifacts --test-after 2026-11-05T00:00:00Z

check:
	$(PYTHON) -m vandalbot.daemon --config config/config.toml --check

once:
	$(PYTHON) -m vandalbot.daemon --config config/config.toml --once 15

GBDT_PYTHON ?= .venv-gbdt/bin/python

sections:
	$(PYTHON) -m tools.build_sections --data data/dataset.jsonl --out data/sections.jsonl --workers 8

gbdt:
	$(GBDT_PYTHON) -m tools.train_gbdt --data data/sections.jsonl --out artifacts_gbdt --test-after 2026-11-05T00:00:00Z

# Rebuild the context-bag production ensemble from the context-enriched splits.
ensemble:
	$(PYTHON) -m tools.build_ensemble \
		--train-data data/splits_ctx_big/train.jsonl \
		--val-data data/splits_ctx_big/val_prod.jsonl \
		--test-data data/splits_ctx_big/test_prod.jsonl \
		--out artifacts/ensemble \
		--members artifacts/ensemble/base artifacts/ensemble/seed1 artifacts/ensemble/seed2 artifacts/ensemble/seed3 \
		--target-precision 0.99

feedback:
	$(PYTHON) -m tools.collect_feedback --config config/config.toml

retrain:
	$(PYTHON) -m tools.monthly_retrain --config config/config.toml

compare-automoderator:
	$(PYTHON) -m tools.compare_automoderator --config config/config.toml
