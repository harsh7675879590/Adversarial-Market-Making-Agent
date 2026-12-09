.PHONY: run test health bench tune docker-build docker-run clean

run:
	uv run --frozen pytest -v
	uv run --frozen amm-eval --health-check
	uv run --frozen amm-eval

test:
	uv run --frozen pytest -v

health:
	uv run --frozen amm-eval --health-check

bench:
	uv run --frozen amm-eval --episodes 12

tune:
	uv run --frozen python benchmarks/tune.py

docker-build:
	docker build -t amm-agent:latest .

docker-run: docker-build
	docker run --rm -v "$(CURDIR)/reports:/app/reports" amm-agent:latest

clean:
	rm -rf .pytest_cache .hypothesis dist build reports
