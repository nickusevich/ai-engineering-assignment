"""Tests for NoveltyDetector."""

from unittest.mock import AsyncMock, MagicMock

from src.novelty.detector import NoveltyDetector
from src.novelty.models import Decision, NoveltyResponse
from src.retrieval.models import RankedResult


def _ranked(id_: int, score: float = 0.9) -> RankedResult:
    return RankedResult(
        id=id_,
        text=f"existing-{id_}",
        rrf_score=0.05,
        relevance_score=score,
        relevance_reason="match",
    )


def _detector(retriever=None, reranker=None, llm=None) -> NoveltyDetector:
    return NoveltyDetector(
        retriever=retriever or MagicMock(),
        reranker=reranker or AsyncMock(),
        llm_client=llm or AsyncMock(),
    )


async def test_no_candidates_publishes():
    """Empty retrieval result → PUBLISH at 0.95 confidence."""
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    detector = _detector(retriever=retriever)

    result = await detector.assess("brand new story")

    assert result.decision == Decision.PUBLISH
    assert result.confidence == 0.95
    assert "No existing articles" in result.reasoning


async def test_no_relevant_after_rerank_publishes(sample_candidates):
    """Candidates exist but reranker discards them all → PUBLISH at 0.90."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = []
    detector = _detector(retriever=retriever, reranker=reranker)

    result = await detector.assess("topically near but different story")

    assert result.decision == Decision.PUBLISH
    assert result.confidence == 0.90
    assert "not about the same story" in result.reasoning


async def test_high_confidence_publish(sample_candidates):
    """LLM returns PUBLISH at high confidence → passes through unchanged."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = [_ranked(10)]
    llm = AsyncMock()
    llm.call_structured.return_value = NoveltyResponse(
        decision=Decision.PUBLISH,
        confidence=0.85,
        reasoning="status change from talks to signed",
        new_information=["fee confirmed"],
        status_change_detected=True,
    )
    detector = _detector(retriever=retriever, reranker=reranker, llm=llm)

    result = await detector.assess("new info")

    assert result.decision == Decision.PUBLISH
    assert result.confidence == 0.85
    assert result.status_change_detected is True
    assert result.new_information == ["fee confirmed"]
    assert result.top_match_id == 10


async def test_high_confidence_skip(sample_candidates):
    """LLM returns SKIP at high confidence → passes through unchanged."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = [_ranked(10)]
    llm = AsyncMock()
    llm.call_structured.return_value = NoveltyResponse(
        decision=Decision.SKIP,
        confidence=0.92,
        reasoning="same facts reworded",
    )
    detector = _detector(retriever=retriever, reranker=reranker, llm=llm)

    result = await detector.assess("same info")

    assert result.decision == Decision.SKIP
    assert result.confidence == 0.92


async def test_low_confidence_forces_review(sample_candidates):
    """Confidence below threshold (0.6) → REVIEW with prefixed reasoning."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = [_ranked(10)]
    llm = AsyncMock()
    llm.call_structured.return_value = NoveltyResponse(
        decision=Decision.PUBLISH,
        confidence=0.45,
        reasoning="unclear if status changed",
    )
    detector = _detector(retriever=retriever, reranker=reranker, llm=llm)

    result = await detector.assess("ambiguous article")

    assert result.decision == Decision.REVIEW
    assert result.confidence == 0.45
    assert result.reasoning.startswith("[LOW CONFIDENCE")


async def test_llm_exception_falls_back_to_review(sample_candidates):
    """LLM raises → REVIEW at 0.0 confidence, reasoning mentions failure."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = [_ranked(10)]
    llm = AsyncMock()
    llm.call_structured.side_effect = RuntimeError("boom")
    detector = _detector(retriever=retriever, reranker=reranker, llm=llm)

    result = await detector.assess("article that crashes the LLM")

    assert result.decision == Decision.REVIEW
    assert result.confidence == 0.0
    assert "boom" in result.reasoning
    assert result.top_match_id == 10


async def test_passes_system_prompt_to_llm(sample_candidates):
    """The novelty system prompt is forwarded to the LLM."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_candidates
    reranker = AsyncMock()
    reranker.rerank.return_value = [_ranked(10)]
    llm = AsyncMock()
    llm.call_structured.return_value = NoveltyResponse(
        decision=Decision.SKIP, confidence=0.9, reasoning=""
    )
    detector = _detector(retriever=retriever, reranker=reranker, llm=llm)

    await detector.assess("incoming")

    _, kwargs = llm.call_structured.call_args
    assert kwargs.get("system") is not None
    assert "football news editor" in kwargs["system"]
