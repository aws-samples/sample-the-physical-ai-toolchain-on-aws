.PHONY: install install-dev run view test docker-build clean

PY ?= python3
DATASET ?= examples/pick_place
PROVIDERS ?= configs/mock.yaml
OUT ?= out

install:
	$(PY) -m pip install -r container/requirements.txt

install-dev:
	$(PY) -m pip install -r requirements-dev.txt

run:
	PYTHONPATH=src $(PY) -m annotation.cli run --dataset $(DATASET) --providers $(PROVIDERS) --out $(OUT)

view:
	PYTHONPATH=src $(PY) -m annotation.cli view --episode $(OUT)/ep_0001

test:
	$(PY) -m pytest

docker-build:
	docker build -f container/Dockerfile -t annotation:dev .

clean:
	rm -rf $(OUT) .pytest_cache **/__pycache__
