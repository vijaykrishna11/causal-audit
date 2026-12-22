.PHONY: setup download sql audit infer uplift report all test lint docker-run

PYTHON := .venv/bin/python

setup:
	uv venv .venv --python 3.12
	uv pip install --python $(PYTHON) -e ".[dev]"

download:
	$(PYTHON) -m causalaudit.cli download

sql:
	$(PYTHON) -m causalaudit.cli sql

audit:
	$(PYTHON) -m causalaudit.cli audit

infer:
	$(PYTHON) -m causalaudit.cli infer

uplift:
	$(PYTHON) -m causalaudit.cli uplift

report:
	$(PYTHON) -m causalaudit.cli report

all:
	$(PYTHON) -m causalaudit.cli all

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

docker-run:
	docker build -t causal-audit .
	docker run --rm -v "$$PWD/data:/app/data" -v "$$PWD/results:/app/results" causal-audit all
