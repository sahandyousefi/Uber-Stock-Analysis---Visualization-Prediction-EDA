.PHONY: install run diagnostics forecast test lint notebooks clean

install:
	pip install -r requirements.txt
	pip install -e .

run:
	uber-forecast run

diagnostics:
	uber-forecast diagnostics

forecast:
	uber-forecast forecast

test:
	pytest

lint:
	ruff check src tests

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
