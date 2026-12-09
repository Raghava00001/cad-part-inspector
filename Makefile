PY ?= python

.PHONY: install run test lint eval claims demo all
install:        ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt
run:            ## run the checker on both provided cases -> results/<case>/
	$(PY) main.py --all data
test:           ## unit + edge-case + end-to-end tests
	$(PY) -m pytest
lint:           ## ruff lint + format check
	$(PY) -m ruff check . && $(PY) -m ruff format --check .
eval:           ## metrics on labelled + synthetic sets -> results/metrics.json
	$(PY) scripts/evaluate.py
claims:         ## verify README numbers against results/metrics.json
	$(PY) scripts/check_claims.py
demo:           ## static HTML page of all results -> results/index.html
	$(PY) scripts/make_index.py
all: lint test run eval demo claims
