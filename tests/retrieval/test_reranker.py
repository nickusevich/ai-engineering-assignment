"""Tests for LLMReranker."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.retrieval.models import RerankerResponse
from src.retrieval.reranker import LLMReranker


async def test_rerank_filters_below_threshold(sample_candidates, mock_async_llm):
    """Only candidates with relevance >= threshold are kept."""
    mock_async_llm.call_structured = AsyncMock(
        side_effect=[
            RerankerResponse(relevance=0.9, reason="match"),
            RerankerResponse(relevance=0.6, reason="match"),
            RerankerResponse(relevance=0.1, reason="off-topic"),  # below 0.5
        ]
    )
    reranker = LLMReranker(llm_client=mock_async_llm)
    reranker.threshold = 0.5

    ranked = await reranker.rerank("query", sample_candidates)

    assert {r.id for r in ranked} == {1, 2}
    assert all(r.relevance_score >= 0.5 for r in ranked)


async def test_rerank_fallback_on_exception_above_threshold(
    sample_candidates, mock_async_llm
):
    """LLM raises and candidate's RRF >= threshold → included with reason=reranker_fallback."""
    mock_async_llm.call_structured = AsyncMock(
        side_effect=[
            RerankerResponse(relevance=0.9, reason="match"),
            RuntimeError("LLM blew up"),
            RerankerResponse(relevance=0.8, reason="match"),
        ]
    )
    reranker = LLMReranker(llm_client=mock_async_llm)
    # Sample candidate[1] has rrf_score=0.04; lower the threshold so it survives.
    reranker.threshold = 0.0

    ranked = await reranker.rerank("query", sample_candidates)
    by_id = {r.id: r for r in ranked}

    assert 2 in by_id
    assert by_id[2].relevance_reason == "reranker_fallback"
    assert by_id[2].relevance_score == pytest.approx(sample_candidates[1].rrf_score)


async def test_rerank_fallback_on_exception_below_threshold_filtered(
    sample_candidates, mock_async_llm
):
    """LLM raises and candidate's RRF < threshold → filtered out, not leaked through."""
    mock_async_llm.call_structured = AsyncMock(
        side_effect=[
            RerankerResponse(relevance=0.9, reason="match"),
            RuntimeError("LLM blew up"),
            RerankerResponse(relevance=0.8, reason="match"),
        ]
    )
    reranker = LLMReranker(llm_client=mock_async_llm)
    reranker.threshold = 0.5  # all sample RRFs are < 0.5

    ranked = await reranker.rerank("query", sample_candidates)
    by_id = {r.id: r for r in ranked}

    # Candidate 2 raised → fallback path → RRF 0.04 < 0.5 → filtered.
    assert 2 not in by_id


async def test_rerank_respects_concurrency_cap(sample_candidates, mock_async_llm):
    """No more than max_concurrent LLM calls are in flight at once."""
    in_flight = 0
    peak = 0

    async def tracking_call(*_args, **_kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return RerankerResponse(relevance=0.9, reason="ok")

    mock_async_llm.call_structured = AsyncMock(side_effect=tracking_call)
    reranker = LLMReranker(llm_client=mock_async_llm)
    reranker.max_concurrent = 2

    # 6 candidates with cap=2 → peak in-flight should be exactly 2
    candidates = sample_candidates * 2
    await reranker.rerank("query", candidates)

    assert peak == 2


async def test_rerank_results_sorted_desc(sample_candidates, mock_async_llm):
    """Results are sorted by relevance_score descending."""
    mock_async_llm.call_structured = AsyncMock(
        side_effect=[
            RerankerResponse(relevance=0.6, reason=""),
            RerankerResponse(relevance=0.9, reason=""),
            RerankerResponse(relevance=0.7, reason=""),
        ]
    )
    reranker = LLMReranker(llm_client=mock_async_llm)

    ranked = await reranker.rerank("query", sample_candidates)
    scores = [r.relevance_score for r in ranked]
    assert scores == sorted(scores, reverse=True)


async def test_rerank_parallel_dispatch(sample_candidates, mock_async_llm):
    """gather() dispatches all candidates, even those filtered out."""
    mock_async_llm.call_structured = AsyncMock(
        return_value=RerankerResponse(relevance=0.0, reason="off-topic"),
    )
    reranker = LLMReranker(llm_client=mock_async_llm)

    ranked = await reranker.rerank("query", sample_candidates)

    # all 3 candidates were scored, all filtered out
    assert mock_async_llm.call_structured.await_count == 3
    assert ranked == []


async def test_rerank_empty_candidates(mock_async_llm):
    """Empty candidates returns [] without calling the LLM."""
    reranker = LLMReranker(llm_client=mock_async_llm)
    assert await reranker.rerank("query", []) == []
    mock_async_llm.call_structured.assert_not_called()
