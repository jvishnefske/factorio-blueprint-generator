.PHONY: test coverage lint clean fuzz

test:
	uv run pytest

coverage:
	uv run pytest --cov=. --cov-report=html --cov-report=xml

lint:
	uvx flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics --exclude=.venv
	uvx flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics --exclude=.venv

# Run each atheris target for FUZZ_SECONDS (see fuzz/README.md).
FUZZ_SECONDS ?= 60
fuzz:
	for t in elfsym maps blueprint energy extract; do \
		mkdir -p fuzz/work/$$t && \
		uv run --with atheris==3.1.0 python fuzz/fuzz_$$t.py -max_total_time=$(FUZZ_SECONDS) fuzz/work/$$t fuzz/corpus/$$t || exit 1; \
	done

clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov coverage.xml fuzz/work fuzz/artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
