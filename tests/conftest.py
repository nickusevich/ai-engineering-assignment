"""Shared fixtures for unit tests."""

from unittest.mock import AsyncMock

import pytest

from src.db.models import ArticleRecord
from src.retrieval.models import RetrievalResult
from src.services.llm import LLMClient


@pytest.fixture
def mock_async_llm() -> AsyncMock:
    """An AsyncMock LLMClient with a stubbed call_structured method."""
    mock = AsyncMock(spec=LLMClient)
    return mock


@pytest.fixture
def sample_candidates() -> list[RetrievalResult]:
    """Three retrieval candidates with hand-picked RRF scores."""
    return [
        RetrievalResult(
            id=1,
            text="Tottenham's Bergvall suffered an ankle sprain.",
            rrf_score=0.05,
            semantic_rank=1,
            keyword_rank=1,
        ),
        RetrievalResult(
            id=2,
            text="Spurs' midfielder injured in Champions League.",
            rrf_score=0.04,
            semantic_rank=2,
            keyword_rank=3,
        ),
        RetrievalResult(
            id=3,
            text="Bayern beat Dortmund 3-1 in the Bundesliga.",
            rrf_score=0.02,
            semantic_rank=5,
            keyword_rank=None,
        ),
    ]


@pytest.fixture
def sample_articles() -> list[ArticleRecord]:
    """Three article records: same story, near miss, unrelated."""
    return [
        ArticleRecord(
            id=10,
            text="Tottenham's Bergvall suffered an ankle sprain.",
            score=0.92,
        ),
        ArticleRecord(
            id=11,
            text="Spurs midfielder limped off vs Dortmund.",
            score=0.71,
        ),
        ArticleRecord(
            id=12,
            text="Bayern beat Dortmund 3-1.",
            score=0.12,
        ),
    ]
