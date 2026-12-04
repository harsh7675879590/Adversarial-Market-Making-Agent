IMAGE ?= yubi-mm

.PHONY: run test bench run-local test-local

run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

test:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE) python -m pytest

run-local:
	PYTHONPATH=src python3 -m mm.cli demo

test-local:
	PYTHONPATH=src python3 -m pytest

bench:
	PYTHONPATH=src python3 -m mm.cli bench --seeds 30 --steps 3000 --out results
