# Research Paper Recommender

Agentic RAG app: a research question goes in, and a ranked list of arXiv papers comes out, each with a one-line reason it is relevant.
Stack: Python 3.12, LangChain + LangGraph, Pinecone, Hugging Face sentence-transformers (SPECTER), OpenAI, FastAPI, Docker.
The roadmap and current chunk are in @docs/ROADMAP.md.

## Commands
- Install: `python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"` (add `,scientific` for the local SciNCL/SPECTER embedders, which pull in PyTorch)
- Core runtime dependencies are listed in both `pyproject.toml` and `requirements.txt`; change both together (`tests/test_packaging.py` fails if they drift). Optional extras (`scientific`, `dev`) live only in `pyproject.toml`.
- Test: `pytest -q`
- Lint: `ruff check app tests scripts && ruff format app tests scripts`
- Ingest arXiv papers into Pinecone: `python scripts/ingest_arxiv.py --query "graph neural networks" --max 200`
- Re-ingest cached papers (data/papers.jsonl) without calling arXiv: `python scripts/ingest_arxiv.py --from-cache [--embedder NAME]`
- Rebuild the cache from a Pinecone index (merges, de-duplicated by arxiv_id): `python scripts/export_cache.py [--index papers-openai-1536]`
- Search the index: `python scripts/search.py "message passing for molecules" --k 5 --year-min 2022 [--category cs.LG]`
- Compare embedders (writes docs/embedding_comparison.md): `python scripts/compare_embedders.py [--k 5] [--embedder NAME ...] ["query" ...]`
- Recommend papers (runs the agent loop): `python scripts/recommend.py "message passing GNNs for molecules" [--max-iterations 3] [--no-fetch]`
- Regenerate the agent diagram (docs/graph.md; paste into README too): `python scripts/draw_graph.py`
- Run the API (from Chunk 5 on): `uvicorn app.main:app --reload`
- Docker: `make docker-build [INSTALL_SCIENTIFIC=true]`, `make docker-run`, `make docker-size`, or `docker compose up --build` (secrets come from `.env` at runtime, never baked into the image)
- CI (`.github/workflows/ci.yml`, on push/PR to `main`): pytest on a `.[dev]` install with no API keys, plus `docker build .`

## Conventions
- App code goes in `app/` and tests go in `tests/`. One module per concern: main, graph, retrieval, embeddings, sources, llm, schemas.
- Use type hints everywhere. Use Pydantic models for any data that crosses a boundary (API, LLM output, external APIs).
- Read secrets only from env vars loaded from `.env`. Never commit `.env`, and keep `.env.example` up to date.
- Keep changes small and focused. Add or update a test for every behavior change, and run `pytest -q` before saying a task is done.

## Working with me (I'm learning)
- I'm using this project to learn AI engineering. After each change, give me 3–5 bullets on what you did and why, and name the key concepts.
- Prefer simple, readable code over clever code. Ask before adding a new dependency.
- Don't run `git commit`. I review the diff and commit myself.
