"""FastAPI app: GET /health and POST /recommend, which runs the agent graph.

The expensive dependencies (settings, embedder, Pinecone index) are built once
in the lifespan handler and the compiled graph is kept on app.state. Endpoints
get it through the get_graph dependency, which tests override with a fake.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import openai
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langgraph.graph.state import CompiledStateGraph

from app.graph import AgentState, build_default_graph, invoke_graph, stream_graph
from app.schemas import (
    IterationReport,
    NodeEvent,
    RecommendedPaper,
    RecommendRequest,
    RecommendResponse,
)

logger = logging.getLogger(__name__)

Lifespan = Callable[[FastAPI], Any]

QUOTA_MESSAGE = "OpenAI quota exceeded; check the account's billing and try later."
RATE_LIMIT_MESSAGE = "OpenAI rate limit reached; try again shortly."
INTERNAL_ERROR_MESSAGE = "Internal error while generating recommendations."

APP_DESCRIPTION = (
    "Agentic RAG over arXiv: send a research question, get back a ranked list of "
    "papers, each with a one-line reason it is relevant."
)
RECOMMEND_SUMMARY = "Recommend arXiv papers for a research question"
RECOMMEND_DESCRIPTION = """\
Runs the agent loop: **rewrite** the question into arXiv queries, **search**
arXiv and add new papers to the vector index, **retrieve** the closest papers,
and **critique** them with an LLM. It repeats with the critique's feedback until
at least 5 papers are relevant or `max_iterations` is reached.

Each paper has two scores:
- `relevance`: the LLM's grade, from 0 (irrelevant) to 3 (directly answers the
  question). Papers are ranked by it, and only those graded 2 or 3 are returned.
- `similarity`: cosine similarity from the vector index. It breaks ties.

With `fetch=false`, arXiv is skipped and only one iteration runs.
A request makes several LLM calls, so expect it to take tens of seconds."""
STREAM_SUMMARY = "Recommend papers, streaming progress as Server-Sent Events"
STREAM_DESCRIPTION = """\
Same input and agent loop as `POST /recommend`, but the response is a
`text/event-stream` that reports progress while the graph runs:

- `event: node`: one per finished node, e.g.
  `{"node": "critique", "iteration": 1, "relevant": 3, "total": 10}`
- `event: result`: last, with the full `RecommendResponse`
- `event: error`: instead of `result` if the run fails, as
  `{"status": 503, "detail": "..."}` (the HTTP status is already 200 by then)

Try it with `curl -N`; Swagger UI shows the events only once the stream ends."""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: build the graph once. Missing keys fail here, not on a request."""
    app.state.graph = build_default_graph()
    yield


def get_graph(request: Request) -> CompiledStateGraph:
    """Dependency: the compiled graph built at startup."""
    return request.app.state.graph


def _to_response(
    question: str, state: AgentState, elapsed_ms: int
) -> RecommendResponse:
    papers = [
        RecommendedPaper(
            rank=rank,
            arxiv_id=rec.paper.arxiv_id,
            title=rec.paper.title,
            authors=rec.paper.authors,
            year=rec.paper.year,
            url=rec.paper.url,
            relevance=rec.critique_score,
            similarity=rec.vector_score,
            reason=rec.reason,
        )
        for rank, rec in enumerate(state.get("final", []), start=1)
    ]
    iterations = [
        IterationReport(
            iteration=step.iteration,
            queries=step.queries,
            relevant=step.relevant,
            total=step.candidates,
        )
        for step in state.get("history", [])
    ]
    return RecommendResponse(
        question=question, papers=papers, iterations=iterations, elapsed_ms=elapsed_ms
    )


def _run_options(body: RecommendRequest) -> dict[str, Any]:
    """Graph options for a request; shared by /recommend and /recommend/stream."""
    # Without fetching, the index can't change between passes, so extra
    # passes would return the same candidates and only cost LLM calls.
    return {
        "max_iterations": body.max_iterations if body.fetch else 1,
        "fetch": body.fetch,
        "top_n": body.k,
    }


def _error_response(error: Exception) -> tuple[int, str]:
    """Log a failed run and return a safe (status, message) for the client."""
    if isinstance(error, openai.RateLimitError):
        quota = error.code == "insufficient_quota"
        logger.warning("OpenAI %s: %s", "quota" if quota else "rate limit", error)
        return 503, QUOTA_MESSAGE if quota else RATE_LIMIT_MESSAGE
    # Full details (with traceback) go to the log, never to the client.
    logger.error("recommend failed", exc_info=error)
    return 500, INTERNAL_ERROR_MESSAGE


def _node_event(node: str, update: dict[str, Any] | None, iteration: int) -> NodeEvent:
    """Summarize one node's partial state update (counts, not whole papers)."""
    update = update or {}  # a node that changes nothing reports None
    event = NodeEvent(node=node, iteration=iteration)
    if node == "rewrite_query":
        event.queries = update.get("search_queries")
    elif node == "fetch_candidates":
        event.fetched = len(update.get("fetched", []))
    elif node == "retrieve":
        event.candidates = len(update.get("candidates", []))
    elif node == "critique":
        graded = update.get("graded", [])
        event.relevant = sum(1 for g in graded if g.relevant)
        event.total = len(graded)
    elif node == "finalize":
        event.papers = len(update.get("final", []))
    return event


def create_app(lifespan: Lifespan = lifespan) -> FastAPI:
    """Build the app. Tests pass a lifespan that doesn't touch the network."""
    app = FastAPI(
        title="Research Paper Recommender",
        description=APP_DESCRIPTION,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s %d %.0fms",
            request.method,
            request.url.path,
            response.status_code,
            latency_ms,
        )
        return response

    @app.get(
        "/health",
        summary="Liveness check",
        description="Returns ok without calling OpenAI, Pinecone or arXiv.",
    )
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # A plain def (not async def): the graph makes blocking network calls, so
    # FastAPI runs this in a worker thread and the event loop stays free.
    @app.post(
        "/recommend",
        response_model=RecommendResponse,
        summary=RECOMMEND_SUMMARY,
        description=RECOMMEND_DESCRIPTION,
        responses={
            503: {"description": "OpenAI quota or rate limit reached"},
            500: {"description": "Unexpected server error"},
        },
    )
    def recommend(
        body: RecommendRequest,
        graph: Annotated[CompiledStateGraph, Depends(get_graph)],
    ) -> RecommendResponse:
        start = time.perf_counter()
        try:
            state = invoke_graph(graph, body.question, **_run_options(body))
        except Exception as error:
            status, detail = _error_response(error)
            raise HTTPException(status_code=status, detail=detail) from error
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return _to_response(body.question, state, elapsed_ms)

    # A sync generator: FastAPI validates the body first (so bad input is still
    # a 422), then iterates this in a worker thread and sends each yielded
    # ServerSentEvent to the client as soon as it is produced.
    @app.post(
        "/recommend/stream",
        response_class=EventSourceResponse,
        summary=STREAM_SUMMARY,
        description=STREAM_DESCRIPTION,
    )
    def recommend_stream(
        body: RecommendRequest,
        graph: Annotated[CompiledStateGraph, Depends(get_graph)],
    ) -> Iterator[ServerSentEvent]:
        start = time.perf_counter()
        iteration = 0
        state: AgentState = {}
        try:
            for mode, chunk in stream_graph(graph, body.question, **_run_options(body)):
                if mode == "values":
                    state = chunk  # the latest full state; the last one is final
                    continue
                for node, update in chunk.items():
                    if update and "iteration" in update:
                        iteration = update["iteration"]
                    event = _node_event(node, update, iteration)
                    # Drop the fields this node doesn't set (they'd be null).
                    yield ServerSentEvent(
                        event="node", data=event.model_dump(exclude_none=True)
                    )
        except Exception as error:  # noqa: BLE001 (any failure -> error event)
            # The 200 status line is already sent, so report the failure in-band.
            status, detail = _error_response(error)
            yield ServerSentEvent(
                event="error", data={"status": status, "detail": detail}
            )
            return
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        # The request-logging middleware only times until the stream starts.
        logger.info("stream finished in %dms", elapsed_ms)
        yield ServerSentEvent(
            event="result", data=_to_response(body.question, state, elapsed_ms)
        )

    return app


app = create_app()
