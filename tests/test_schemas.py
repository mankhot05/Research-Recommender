"""Tests for the schemas' validation rules and derived fields."""

from datetime import date

import pytest
from pydantic import ValidationError

from app.schemas import GradedPaper, Paper, RecommendRequest


def paper_kwargs(**overrides) -> dict:
    kwargs = {
        "arxiv_id": "2401.01234",
        "title": "A Title",
        "abstract": "An abstract.",
        "authors": ["Ada Lovelace"],
        "published": date(2024, 1, 3),
        "year": 2024,
        "primary_category": "cs.LG",
        "url": "https://arxiv.org/abs/2401.01234",
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2401.01234v2", "2401.01234"),
        ("2401.01234v12", "2401.01234"),
        ("2401.01234", "2401.01234"),
        ("hep-th/9901001v1", "hep-th/9901001"),
    ],
)
def test_arxiv_id_version_is_stripped(raw, expected):
    assert Paper(**paper_kwargs(arxiv_id=raw)).arxiv_id == expected


def test_year_must_match_published():
    with pytest.raises(ValidationError, match="does not match"):
        Paper(**paper_kwargs(year=2023))


@pytest.mark.parametrize(
    ("critique_score", "relevant"), [(0, False), (1, False), (2, True), (3, True)]
)
def test_graded_paper_is_relevant_from_score_2(critique_score, relevant):
    graded = GradedPaper(
        paper=Paper(**paper_kwargs()),
        vector_score=0.5,
        critique_score=critique_score,
        reason="r",
    )

    assert graded.relevant is relevant


def test_recommend_request_defaults_and_stripping():
    request = RecommendRequest(question="  graph neural networks  ")
    assert request.question == "graph neural networks"
    assert (request.max_iterations, request.fetch, request.k) == (3, True, 5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"question": "short"},
        {"question": "x" * 501},
        {"max_iterations": 0},
        {"max_iterations": 4},
        {"k": 0},
        {"k": 11},
    ],
)
def test_recommend_request_bounds(overrides):
    kwargs = {"question": "graph neural networks", **overrides}
    with pytest.raises(ValidationError):
        RecommendRequest(**kwargs)
