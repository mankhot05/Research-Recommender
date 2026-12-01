# Shortcuts for common commands. Uses the venv binaries, so no need to activate it.
VENV ?= .venv/bin

.PHONY: api test lint

# Run the API with auto-reload on http://localhost:8000 (docs at /docs).
api:
	$(VENV)/uvicorn app.main:app --reload

test:
	$(VENV)/pytest -q

lint:
	$(VENV)/ruff check app tests scripts && $(VENV)/ruff format app tests scripts
