# Reproduce the whole project.
#   make setup   create .venv and install pinned packages
#   make all     ingest (if raw files are present) and rebuild every result
#   make test    run the test suite
# Paths, memory limit and the disk floor live in config.yaml.

PY := .venv/bin/python

.PHONY: setup all ingest target models calibrate reasons expected_loss monitoring fairlending web test clean-results

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

all: ingest target models calibrate reasons expected_loss monitoring fairlending test

# Converts any raw year folders (raw_dir in config.yaml) to Parquet; does nothing if there are none.
ingest:
	$(PY) -m mcr.ingest

target:
	$(PY) -m mcr.target
	$(PY) -m mcr.report_target

models:
	$(PY) -m mcr.train
	$(PY) -m mcr.report_models

calibrate:
	$(PY) -m mcr.calibrate

reasons:
	$(PY) -m mcr.reasons

expected_loss:
	$(PY) -m mcr.expected_loss

monitoring:
	$(PY) -m mcr.monitoring

fairlending:
	$(PY) -m mcr.hmda
	$(PY) -m mcr.fairlending

# Data for the website in web/ (group totals and model weights only).
web:
	$(PY) -m mcr.web_export

test:
	$(PY) -m pytest -q -p no:warnings
