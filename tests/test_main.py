"""Tests for the FastAPI app, with a fake graph and a lifespan that stays offline."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

import httpx2
import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import (
    INTERNAL_ERROR_MESSAGE,
    QUOTA_MESSAGE,
    RATE_LIMIT_MESSAGE,
    RECOMMEND_SUMMARY,
    create_app,
    get_graph,
)
from app.schemas import (
    GradedPaper,
    IterationSummary,
    Recommendation,
    RecommendRequest,
)
from tests.fakes import FakeGraph, make_paper

QUESTION = "message passing GNNs for molecules"


@asynccontextmanager
async def offline_lifespan(app: FastAPI):
    yield  # builds nothing: no embedder, no Pinecone, no OpenAI


def canned_state() -> dict:
    return {
        "final": [
            Recommendation(
                paper=make_paper("2401.00001", title="First"),
                critique_score=3,
                vector_score=0.91,
                reason="Directly on topic.",
            ),
            Recommendation(
                paper=make_paper("2401.00002", title="Second"),
                critique_score=2,
                vector_score=0.88,
                reason="Related method.",
            ),
        ],
        "history": [
            IterationSummary(
                iteration=1,
                queries=['abs:"message passing"'],
                relevant=2,
                candidates=10,
            )
        ],
    }


def client_for(fake: FakeGraph) -> TestClient:
    app = create_app(lifespan=offline_lifespan)
    app.dependency_overrides[get_graph] = lambda: fake
    return TestClient(app)


def rate_limit_error(code: str | None) -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.RateLimitError(
        "429", response=httpx2.Response(429, request=request), body={"code": code}
    )


def test_health():
    response = client_for(FakeGraph()).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_recommend_happy_path():
    fake = FakeGraph(canned_state())
    response = client_for(fake).post(
        "/recommend", json={"question": f"  {QUESTION}  ", "k": 2}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == QUESTION  # whitespace stripped
    assert [p["rank"] for p in body["papers"]] == [1, 2]
    first = body["papers"][0]
    assert first == {
        "rank": 1,
        "arxiv_id": "2401.00001",
        "title": "First",
        "authors": ["Ada Lovelace", "Alan Turing"],
        "year": 2024,
        "url": "https://arxiv.org/abs/2401.00001",
        "relevance": 3,
        "similarity": 0.91,
        "reason": "Directly on topic.",
    }
    assert body["iterations"] == [
        {
            "iteration": 1,
            "queries": ['abs:"message passing"'],
            "relevant": 2,
            "total": 10,
        }
    ]
    assert body["elapsed_ms"] >= 0

    ((state, config),) = fake.calls
    assert state["question"] == QUESTION
    assert state["max_iterations"] == 3
    assert state["fetch"] is True
    assert state["top_n"] == 2
    assert config["recursion_limit"] > 0


def test_no_fetch_runs_a_single_iteration():
    fake = FakeGraph()
    response = client_for(fake).post(
        "/recommend", json={"question": QUESTION, "fetch": False, "max_iterations": 3}
    )
    assert response.status_code == 200
    state, _ = fake.calls[0]
    assert state["fetch"] is False
    assert state["max_iterations"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "too short"},
        {"question": "          x          "},  # short once stripped
        {"question": QUESTION, "max_iterations": 5},
        {"question": QUESTION, "k": 11},
    ],
)
def test_invalid_requests_are_rejected_with_422(payload):
    fake = FakeGraph()
    response = client_for(fake).post("/recommend", json=payload)
    assert response.status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("insufficient_quota", QUOTA_MESSAGE),
        ("rate_limit_exceeded", RATE_LIMIT_MESSAGE),
    ],
)
def test_openai_rate_limit_maps_to_503(code, message):
    fake = FakeGraph(error=rate_limit_error(code))
    response = client_for(fake).post("/recommend", json={"question": QUESTION})
    assert response.status_code == 503
    assert response.json() == {"detail": message}


def test_unexpected_error_maps_to_500_without_details(caplog):
    fake = FakeGraph(error=RuntimeError("sk-secret-detail"))
    with caplog.at_level(logging.ERROR, logger="app.main"):
        response = client_for(fake).post("/recommend", json={"question": QUESTION})
    assert response.status_code == 500
    assert response.json() == {"detail": INTERNAL_ERROR_MESSAGE}
    assert "sk-secret-detail" not in response.text
    assert "sk-secret-detail" in caplog.text  # details are logged, not returned


def test_requests_are_logged(caplog):
    with caplog.at_level(logging.INFO, logger="app.main"):
        client_for(FakeGraph()).get("/health")
    assert any(
        r.getMessage().startswith("GET /health 200 ") and r.getMessage().endswith("ms")
        for r in caplog.records
    )


def test_openapi_has_request_example_and_summaries():
    spec = client_for(FakeGraph()).get("/openapi.json").json()

    request_schema = spec["components"]["schemas"]["RecommendRequest"]
    example = request_schema["examples"][0]
    assert example["question"] == "sequential recommendation with transformers"
    RecommendRequest(**example)  # the example itself must be a valid request

    recommend = spec["paths"]["/recommend"]["post"]
    assert recommend["summary"] == RECOMMEND_SUMMARY
    assert "relevance" in recommend["description"]
    assert {"200", "422", "500", "503"} <= set(recommend["responses"])
    assert spec["paths"]["/health"]["get"]["summary"] == "Liveness check"


# POST /recommend/stream


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """Split an SSE body into (event name, JSON data) pairs; skips comments."""
    events = []
    for block in text.strip().split("\n\n"):
        name, data = "message", None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
        if data is not None:
            events.append((name, data))
    return events


def stream_chunks() -> list[tuple[str, object]]:
    """What graph.stream yields for one full iteration (values chunks trimmed)."""
    state = canned_state()
    graded = [
        GradedPaper(
            paper=make_paper(f"2401.{n:05d}"),
            vector_score=0.5,
            critique_score=2 if n <= 2 else 0,
            reason="r",
        )
        for n in range(1, 11)
    ]
    return [
        ("updates", {"rewrite_query": {"search_queries": ["q1"], "iteration": 1}}),
        ("updates", {"fetch_candidates": {"fetched": [make_paper("2401.00001")]}}),
        ("updates", {"index_candidates": None}),
        ("updates", {"retrieve": {"candidates": [(g.paper, 0.5) for g in graded]}}),
        ("updates", {"critique": {"graded": graded, "feedback": "f"}}),
        ("updates", {"finalize": {"final": state["final"]}}),
        ("values", state),
    ]


def test_stream_emits_node_events_then_the_result():
    fake = FakeGraph(canned_state(), chunks=stream_chunks())
    client = client_for(fake)

    response = client.post("/recommend/stream", json={"question": QUESTION, "k": 2})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["node"] * 6 + ["result"]
    assert [data for _, data in events[:6]] == [
        {"node": "rewrite_query", "iteration": 1, "queries": ["q1"]},
        {"node": "fetch_candidates", "iteration": 1, "fetched": 1},
        {"node": "index_candidates", "iteration": 1},
        {"node": "retrieve", "iteration": 1, "candidates": 10},
        {"node": "critique", "iteration": 1, "relevant": 2, "total": 10},
        {"node": "finalize", "iteration": 1, "papers": 2},
    ]

    # The result matches what /recommend returns for the same final state.
    result = events[-1][1]
    plain = client.post("/recommend", json={"question": QUESTION, "k": 2}).json()
    assert result["papers"] == plain["papers"]
    assert result["iterations"] == plain["iterations"]
    assert result["elapsed_ms"] >= 0

    state, _ = fake.calls[0]
    assert state["top_n"] == 2
    assert fake.stream_modes == [["updates", "values"]]


def test_stream_rate_limit_mid_run_ends_with_an_error_event():
    fake = FakeGraph(
        chunks=stream_chunks(), error=rate_limit_error("insufficient_quota")
    )
    response = client_for(fake).post("/recommend/stream", json={"question": QUESTION})

    assert response.status_code == 200  # already sent before the failure
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["node", "error"]
    assert events[-1][1] == {"status": 503, "detail": QUOTA_MESSAGE}


def test_stream_unexpected_error_hides_details():
    fake = FakeGraph(chunks=stream_chunks(), error=RuntimeError("sk-secret-detail"))
    response = client_for(fake).post("/recommend/stream", json={"question": QUESTION})

    assert parse_sse(response.text)[-1] == (
        "error",
        {"status": 500, "detail": INTERNAL_ERROR_MESSAGE},
    )
    assert "sk-secret-detail" not in response.text


def test_stream_rejects_invalid_requests_before_streaming():
    fake = FakeGraph(chunks=stream_chunks())
    response = client_for(fake).post("/recommend/stream", json={"question": "short"})
    assert response.status_code == 422
    assert fake.calls == []
