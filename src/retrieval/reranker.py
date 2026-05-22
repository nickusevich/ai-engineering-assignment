"""
LLM-based reranker.

Filters hybrid search candidates by asking the LLM whether each candidate
is genuinely about the same story as the query. Candidates are scored in
parallel via asyncio.gather, bounded by a semaphore so a large candidate
list doesn't stampede the LLM API.
"""

import asyncio

from src.config.settings import settings
from src.retrieval.models import RetrievalResult, RankedResult, RerankerResponse
from src.retrieval.prompts import RERANKER_PROMPT
from src.services.llm import LLMClient
from src.logger import get_logger

logger = get_logger(__name__)


class LLMReranker:
    def __init__(self, llm_client: LLMClient | None = None):
        self.llm = llm_client or LLMClient()
        self.threshold = settings.reranker_relevance_threshold
        self.max_concurrent = settings.reranker_max_concurrent

    async def rerank(
        self,
        query_text: str,
        candidates: list[RetrievalResult],
    ) -> list[RankedResult]:
        """Score relevance of each candidate in parallel. Returns those above threshold."""
        if not candidates:
            return []

        semaphore = asyncio.Semaphore(self.max_concurrent)
        results = await asyncio.gather(
            *(self._score_one(query_text, c, semaphore) for c in candidates)
        )
        ranked = [r for r in results if r is not None]
        ranked.sort(key=lambda r: r.relevance_score, reverse=True)

        logger.info("reranking_done", input=len(candidates), output=len(ranked))
        return ranked

    async def _score_one(
        self,
        query_text: str,
        candidate: RetrievalResult,
        semaphore: asyncio.Semaphore,
    ) -> RankedResult | None:
        """Score a single candidate. Returns None if below threshold."""
        prompt = RERANKER_PROMPT.format(query=query_text, candidate=candidate.text)

        async with semaphore:
            try:
                response = await self.llm.call_structured(prompt, RerankerResponse)
            except Exception as e:
                # Fallback: use RRF score as the relevance proxy, but still apply
                # the threshold. A low-RRF candidate that fails LLM scoring
                # shouldn't bypass the gate just because the LLM happened to error.
                logger.warning(
                    "reranker_fallback", candidate_id=candidate.id, error=str(e)
                )
                if candidate.rrf_score < self.threshold:
                    return None
                return RankedResult(
                    id=candidate.id,
                    text=candidate.text,
                    rrf_score=candidate.rrf_score,
                    relevance_score=candidate.rrf_score,
                    relevance_reason="reranker_fallback",
                    semantic_rank=candidate.semantic_rank,
                    keyword_rank=candidate.keyword_rank,
                )

        logger.debug(
            "rerank_result", candidate_id=candidate.id, relevance=response.relevance
        )

        if response.relevance < self.threshold:
            return None

        return RankedResult(
            id=candidate.id,
            text=candidate.text,
            rrf_score=candidate.rrf_score,
            relevance_score=response.relevance,
            relevance_reason=response.reason,
            semantic_rank=candidate.semantic_rank,
            keyword_rank=candidate.keyword_rank,
        )
