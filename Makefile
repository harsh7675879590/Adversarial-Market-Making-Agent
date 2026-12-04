.PHONY: run test docker-build docker-run clean

run:
	uv run --frozen pytest
	uv run --frozen amm-eval

test:
	uv run --frozen pytest -v

docker-build:
	docker build -t yubi-amm:latest .

docker-run: docker-build
	docker run --rm yubi-amm:latest

clean:
	rm -rf .pytest_cache .hypothesis dist build reports
