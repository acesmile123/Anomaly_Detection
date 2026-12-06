.DEFAULT_GOAL := help

PYTHON ?= python3.11
VENV ?= .venv
ifeq ($(OS),Windows_NT)
VENV_PYTHON := $(VENV)/Scripts/python.exe
else
VENV_PYTHON := $(VENV)/bin/python
endif

.PHONY: help check-runtime setup check audit train run test clean

help:
	@echo "setup: create a Python 3.11 virtualenv and install pinned dependencies"
	@echo "check: validate runtime, dependencies and imports in the virtualenv"
	@echo "audit: reproduce the CSV quality audit and EDA report (standard library only)"
	@echo "test: run pytest, including audit tests"
	@echo "train: fit and evaluate the grouped baseline; save model and evaluation"
	@echo "clean: remove generated outputs/caches; preserve model, data and environments"
	@echo "run: replay the stream with the committed artifact; no training"
	@echo "Override interpreter when needed: make setup PYTHON=python3.11"

check-runtime:
	$(PYTHON) -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 'Python 3.11 is required')"

setup: check-runtime
	$(PYTHON) -m venv "$(VENV)"
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

check:
	"$(VENV_PYTHON)" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 'Python 3.11 is required')"
	"$(VENV_PYTHON)" -m pip check
	"$(VENV_PYTHON)" -c "import numpy, pandas, sklearn, joblib, pytest; print('Dependency imports OK')"

audit:
	$(PYTHON) scripts/eda.py

train:
	"$(VENV_PYTHON)" -m src.train

run:
	"$(VENV_PYTHON)" -m src.stream

test:
	"$(VENV_PYTHON)" -m pytest -q tests

clean:
	$(PYTHON) scripts/clean.py
