"""Pydantic models for data that crosses a boundary: the API, arXiv, and LLM output."""

import re
from datetime import date
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

_VERSION_SUFFIX = re.compile(r"v\d+$")


def strip_arxiv_version(arxiv_id: str) -> str:
    """Drop the version suffix so 2401.01234v2 becomes 2401.01234."""
    return _VERSION_SUFFIX.sub("", arxiv_id.strip())


class Paper(BaseModel):
    """An arXiv paper's metadata, keyed by its version-less arXiv ID."""

    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: date
    year: int
    primary_category: str
    url: str

    @field_validator("arxiv_id", mode="before")
    @classmethod
    def strip_version(cls, value: str) -> str:
        return strip_arxiv_version(value)

    @model_validator(mode="after")
    def check_year_matches_published(self) -> "Paper":
        if self.year != self.published.year:
            raise ValueError(
                f"year {self.year} does not match published date {self.published}"
            )
        return self


MAX_QUERIES = 3

# Critique scores: one rubric shared by the PaperVerdict schema and the prompt.
SCORE_RUBRIC = (
    "0 = irrelevant, 1 = tangential, 2 = relevant, 3 = directly answers the question"
)
RELEVANT_SCORE = 2  # a critique score at or above this counts as relevant


class SearchPlan(BaseModel):
    """LLM output: the arXiv search queries to run for a research question."""

    queries: list[str] = Field(
        description=(
            "1 to 3 arXiv API search queries. Prefer abs: over ti:, and use at most "
            "2 AND-ed terms per query (an OR group in parentheses or a cat: filter "
            'counts as one term), e.g. abs:"graph neural network" AND abs:molecule.'
        )
    )

    @field_validator("queries")
    @classmethod
    def clean_queries(cls, queries: list[str]) -> list[str]:
        """Trim, drop blanks and duplicates, and keep at most MAX_QUERIES."""
        cleaned: list[str] = []
        for query in queries:
            query = query.strip()
            if query and query not in cleaned:
                cleaned.append(query)
        if not cleaned:
            raise ValueError("a SearchPlan needs at least one non-empty query")
        return cleaned[:MAX_QUERIES]


class PaperVerdict(BaseModel):
    """LLM output: how relevant one paper is to the question (0-3), and why."""

    arxiv_id: str = Field(description="The paper's arXiv ID, exactly as given.")
    score: int = Field(
        ge=0, le=3, description=f"Relevance to the question: {SCORE_RUBRIC}."
    )
    reason: str = Field(
        description="One line on why the paper got this score, specific to the question."
    )

    @field_validator("arxiv_id", mode="before")
    @classmethod
    def strip_version(cls, value: str) -> str:
        return strip_arxiv_version(value)

    @field_validator("reason")
    @classmethod
    def one_line(cls, value: str) -> str:
        """Collapse newlines and repeated spaces so the reason prints on one line."""
        return " ".join(value.split())


class Critique(BaseModel):
    """LLM output: a verdict for every retrieved paper plus overall feedback."""

    verdicts: list[PaperVerdict] = Field(description="One verdict per paper.")
    feedback: str = Field(
        description=(
            "What the results are missing (subtopics, methods, years, categories) "
            "and how to change the search to find it."
        )
    )


class GradedPaper(BaseModel):
    """A retrieved paper after critique: its vector score plus the LLM's grade."""

    paper: Paper
    vector_score: float  # similarity to the question, from the index
    critique_score: int  # 0-3 from the LLM critique (see SCORE_RUBRIC)
    reason: str

    @property
    def relevant(self) -> bool:
        return self.critique_score >= RELEVANT_SCORE


class Recommendation(BaseModel):
    """One paper in the final answer, with its scores and why it is relevant."""

    paper: Paper
    critique_score: int
    vector_score: float
    reason: str


class IterationSummary(BaseModel):
    """What one pass of the agent loop searched for and how well it did."""

    iteration: int
    queries: list[str]
    relevant: int
    candidates: int


# HTTP API models (POST /recommend).


class RecommendRequest(BaseModel):
    """Body of POST /recommend."""

    # Shown as the pre-filled example in /docs ("Try it out").
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "question": "sequential recommendation with transformers",
                    "max_iterations": 3,
                    "fetch": True,
                    "k": 5,
                }
            ]
        }
    )

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=10, max_length=500)
    ] = Field(description="The research question, 10-500 characters.")
    max_iterations: int = Field(
        3,
        ge=1,
        le=3,
        description="Most search/critique passes (forced to 1 if fetch is false).",
    )
    fetch: bool = Field(
        True, description="Fetch new papers from arXiv; false uses only the index."
    )
    k: int = Field(5, ge=1, le=10, description="How many papers to return at most.")


class RecommendedPaper(BaseModel):
    """One recommended paper, best first."""

    rank: int
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    url: str
    relevance: int = Field(
        ge=0,
        le=3,
        description=f"LLM critique grade that drives the ranking: {SCORE_RUBRIC}.",
    )
    similarity: float = Field(
        description=(
            "Cosine similarity between the question and the paper in the vector "
            "index; breaks ties between equal relevance grades."
        )
    )
    reason: str = Field(description="One line on why the paper is relevant.")


class IterationReport(BaseModel):
    """What one pass of the agent loop searched for and how many papers were relevant."""

    iteration: int
    queries: list[str]
    relevant: int
    total: int = Field(description="Papers retrieved and graded in this pass.")


class NodeEvent(BaseModel):
    """One /recommend/stream progress event: a graph node just finished.

    Only the fields that node produces are set; the rest stay None and are
    left out of the JSON.
    """

    node: str
    iteration: int
    queries: list[str] | None = None  # rewrite_query
    fetched: int | None = None  # fetch_candidates: new papers from arXiv
    candidates: int | None = None  # retrieve: papers from the index
    relevant: int | None = None  # critique
    total: int | None = None  # critique: papers graded
    papers: int | None = None  # finalize: papers recommended


class RecommendResponse(BaseModel):
    """Response of POST /recommend."""

    question: str
    papers: list[RecommendedPaper]
    iterations: list[IterationReport]
    elapsed_ms: int
