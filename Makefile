.PHONY: install data results test lint

install:
	pip install -e ".[dev]"

data:
	hsiseg download

# Full benchmark: about 30-40 minutes on a 4-core CPU, a few minutes on a GPU.
results:
	hsiseg run --dataset indian_pines --split random --train-fraction 0.10
	hsiseg run --dataset indian_pines --split spatial --train-fraction 0.10
	hsiseg run --dataset pavia_university --split random --train-fraction 0.05
	hsiseg run --dataset pavia_university --split spatial --train-fraction 0.05

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
