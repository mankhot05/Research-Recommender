# Shortcuts for common commands. Uses the venv binaries, so no need to activate it.
VENV ?= .venv/bin
IMAGE ?= research-recommender
# make docker-build INSTALL_SCIENTIFIC=true adds the local SciNCL/SPECTER embedders.
INSTALL_SCIENTIFIC ?= false

.PHONY: api test lint docker-build docker-run docker-size

# Run the API with auto-reload on http://localhost:8000 (docs at /docs).
api:
	$(VENV)/uvicorn app.main:app --reload

test:
	$(VENV)/pytest -q

lint:
	$(VENV)/ruff check app tests scripts && $(VENV)/ruff format app tests scripts

# Build the production image (secrets are passed at runtime, never baked in).
docker-build:
	docker build --build-arg INSTALL_SCIENTIFIC=$(INSTALL_SCIENTIFIC) -t $(IMAGE) .

# Run the image on http://localhost:8000 with settings from .env.
docker-run:
	docker run --rm -p 8000:8000 --env-file .env $(IMAGE)

# Show the image size.
docker-size:
	docker image ls $(IMAGE)
