# Production image for the FastAPI app. Secrets are never baked in: pass them
# at runtime (docker run --env-file .env, or env_file in docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Core dependencies first: this layer is reused until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional local embedders (SciNCL/SPECTER) with CPU-only PyTorch:
#   docker build --build-arg INSTALL_SCIENTIFIC=true .
# torch comes from the CPU index first, so sentence-transformers (read from the
# "scientific" extra in pyproject.toml) finds it installed and skips CUDA wheels.
ARG INSTALL_SCIENTIFIC=false
COPY pyproject.toml README.md ./
RUN if [ "$INSTALL_SCIENTIFIC" = "true" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
        pip install --no-cache-dir $(python -c "import tomllib; print(' '.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['optional-dependencies']['scientific']))"); \
    fi

# App code last, since it changes most often.
COPY app/ ./app/

# Run as an unprivileged user; the home dir holds the Hugging Face model cache.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# slim has no curl, so check /health with Python's standard library.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
