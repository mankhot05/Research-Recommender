# Research Paper Recommender

[![CI](https://github.com/mankhot05/Research-Recommender/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mankhot05/Research-Recommender/actions/workflows/ci.yml)

An agentic RAG service: send a research question and get back a ranked list of arXiv papers, each graded for relevance by an LLM and explained in one line.

## Demo

```bash
curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"question": "sequential recommendation with transformers", "fetch": false}'
```

<!-- TODO: replace this skeleton with the trimmed real response (ranks 1, 3 and 4; first author + "et al."; keep iterations and elapsed_ms). -->
```json
{
  "question": "sequential recommendation with transformers",
  "papers": [
    {"rank": 1, "arxiv_id": "TODO", "title": "TODO", "authors": ["TODO et al."], "year": "TODO",
     "url": "TODO", "relevance": "TODO", "similarity": "TODO", "reason": "TODO"},
    "... rank 2 omitted ...",
    {"rank": 3, "arxiv_id": "TODO", "title": "MaTrRec TODO", "authors": ["TODO et al."], "year": "TODO",
     "url": "TODO", "relevance": "TODO", "similarity": "TODO", "reason": "TODO"},
    {"rank": 4, "arxiv_id": "TODO", "title": "Denoising TODO", "authors": ["TODO et al."], "year": "TODO",
     "url": "TODO", "relevance": "TODO", "similarity": "TODO", "reason": "TODO"}
  ],
  "iterations": [{"iteration": 1, "queries": ["TODO"], "relevant": "TODO", "total": "TODO"}],
  "elapsed_ms": "TODO"
}
```

MaTrRec (rank 3) outranks the Denoising paper (rank 4) despite its lower similarity, because papers are sorted by the LLM's relevance grade first (TODO: 3 vs 2) and similarity only breaks ties.

Interactive API docs with a pre-filled example are at <http://localhost:8000/docs>.

## Architecture

**Stack:** Python 3.12, FastAPI, LangGraph, OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), Pinecone, optional sentence-transformers (SciNCL/SPECTER), Docker, GitHub Actions.

```mermaid
flowchart LR
    client["Client<br/>(curl, /docs)"] -->|"POST /recommend"| api["FastAPI"]
    api --> agent["LangGraph agent"]
    agent -->|"search new papers"| arxiv["arXiv API"]
    agent -->|"query rewrite, critique,<br/>embeddings"| openai["OpenAI"]
    agent -->|"upsert, vector search"| pinecone["Pinecone"]
```

The agent graph (generated from `app/graph.py` by `scripts/draw_graph.py`; dotted arrows are the conditional edge):

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	rewrite_query(rewrite_query)
	fetch_candidates(fetch_candidates)
	index_candidates(index_candidates)
	retrieve(retrieve)
	critique(critique)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> rewrite_query;
	critique -.-> finalize;
	critique -.-> rewrite_query;
	fetch_candidates --> index_candidates;
	index_candidates --> retrieve;
	retrieve --> critique;
	rewrite_query --> fetch_candidates;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

1. **rewrite_query:** the LLM turns the question (plus any critique feedback) into 1–3 arXiv queries.
2. **fetch_candidates → index_candidates:** about 20 papers per query come from arXiv and are upserted into Pinecone. If arXiv fails, the agent logs a warning and continues with the existing index.
3. **retrieve:** vector search for the top 10 papers, always with the *original* question.
4. **critique:** one LLM call grades every paper 0–3 (0 = irrelevant, 1 = tangential, 2 = relevant, 3 = directly answers the question), with a one-line reason and feedback on what is missing.
5. **route:** finish with 5+ relevant papers (grade ≥ 2) or when `max_iterations` is reached; otherwise loop back to step 1 with the feedback.

## Key design decisions

- **OpenAI embeddings by default, after comparing three models.** `scripts/compare_embedders.py` ran 5 benchmark queries against OpenAI `text-embedding-3-small`, SciNCL and SPECTER, each with its own index over the same papers ([results](docs/embedding_comparison.md)). On "sequential recommendation with transformers", OpenAI's top 5 included two papers with "Sequential Recommendation" in the title; SciNCL's and SPECTER's top 5 were general recommender-systems papers with none. The comparison is qualitative (5 queries, no relevance labels). The local models remain selectable with `EMBEDDER=scincl|specter`.
- **SPECTER2 skipped because of a dependency conflict.** SPECTER2 needs the `adapters` library, whose newest release (1.3.0) requires `transformers~=4.57`, while sentence-transformers 6 requires transformers 5.
- **LLM relevance grade as the ranking key, similarity as the tiebreak.** Cosine similarity measures topical closeness, not whether a paper answers the question. Results are sorted by `(relevance, similarity)`, and only papers graded 2 or 3 are returned.
- **A workflow with a feedback loop, not an autonomous agent.** The graph has fixed steps and one conditional edge, so cost and latency are bounded: at most `max_iterations` passes (1–3 via the API), each with one rewrite call and one critique call. The critique's feedback steers the next round of queries.
- **Idempotent ingestion.** The vector ID is the version-less arXiv ID (`2401.01234v2` → `2401.01234`), and duplicates are removed within each batch. Re-ingesting a paper overwrites it instead of creating a duplicate, so the agent can re-fetch overlapping results on every loop.
- **arXiv rate limits (HTTP 429/503).** Each query is fetched as a single page (page size = max results, up to 500), with 3 s between requests. On 429/503 the whole fetch is retried with exponential backoff and jitter (10 s, 30 s, 90 s; up to 4 attempts). The library's own retries are kept at 1 because they re-send with no backoff.
- **Sync `def` endpoints for blocking calls.** The OpenAI, Pinecone and arXiv clients block, so the endpoints are plain `def`. FastAPI runs them in a worker thread and the event loop stays free. The streaming endpoint is a sync generator for the same reason.
- **PyTorch as an optional extra for a slim image.** sentence-transformers (and PyTorch) live in the `scientific` extra and are imported only when a local embedder is built. The default Docker image has no PyTorch (size: TODO). `docker build --build-arg INSTALL_SCIENTIFIC=true` adds the extra with CPU-only wheels. A test checks that importing the API does not import torch.

## Quickstart

Both options need `OPENAI_API_KEY` and `PINECONE_API_KEY` in `.env`:

```bash
cp .env.example .env   # then fill in the keys
```

**Local** (Python 3.12+):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # API + OpenAI embedder, no PyTorch
# pip install -e ".[dev,scientific]"  # adds the local SciNCL/SPECTER embedders

python scripts/ingest_arxiv.py --query "sequential recommendation" --max 200   # fill the index
make api                           # uvicorn app.main:app --reload, on :8000
```

**Docker:**

```bash
docker compose up --build          # or: make docker-build && make docker-run
```

The image runs as a non-root user, with a healthcheck on `/health`. Secrets are never baked into it: `.dockerignore` excludes `.env`, and keys are passed when the container starts.

Other scripts (search the index, compare embedders, run the agent from the CLI) are listed in [CLAUDE.md](CLAUDE.md#commands).

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` without calling any external service. |
| `POST /recommend` | Runs the agent and returns ranked papers, per-iteration queries and counts, and `elapsed_ms`. |
| `POST /recommend/stream` | Same input. Streams Server-Sent Events: a `node` event per finished step, then a `result` (or `error`) event. |

Request body: `question` (10–500 chars), `max_iterations` (1–3, default 3), `fetch` (default true; false searches only the existing index, in one pass) and `k` (1–10, default 5). Each paper has `relevance` (0–3) and `similarity`. Invalid input returns 422; an OpenAI quota or rate limit returns 503.

## Testing

```bash
make test   # pytest -q
make lint   # ruff check + format
```

222 tests, with no network access or API keys needed: OpenAI, Pinecone and arXiv are replaced by fakes. On a core install (no PyTorch), the 2 tests that need torch are skipped. [CI](.github/workflows/ci.yml) runs the suite on a core install and builds the Docker image on every push and pull request to `main`.

## Limitations and future work

- **LLM-judge errors.** Relevance grades come from a single `gpt-4o-mini` call and can be wrong or inconsistent between runs. Nothing measures their accuracy yet.
- **Latency.** A request with `fetch=true` takes about 30–60 s (several LLM calls plus arXiv). Next step: background jobs (submit a request, then poll for the result) instead of holding the HTTP request open.
- **HyDE.** Embed an LLM-written hypothetical abstract instead of the raw question, so the query looks more like the documents.
- **Paper-to-paper endpoint.** SciNCL is trained on citation neighbours, so it suits "papers like this one" queries better than question search.
- **Formal evaluation.** Build a small labeled set and measure retrieval (recall@k, nDCG) and the critique's agreement with human grades, replacing the qualitative embedder comparison.
