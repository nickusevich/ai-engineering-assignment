"""Tests for HybridRetriever._fuse_rrf."""

from unittest.mock import MagicMock

from src.db.models import ArticleRecord
from src.retrieval.hybrid import HybridRetriever


def _retriever(rrf_k: int = 60) -> HybridRetriever:
    """A HybridRetriever wired with a mock embedding service (unused by _fuse_rrf)."""
    r = HybridRetriever(embedding_service=MagicMock())
    r.rrf_k = rrf_k
    return r


def _rec(id_: int, score: float = 0.0) -> ArticleRecord:
    return ArticleRecord(id=id_, text=f"text-{id_}", score=score)


def test_fuse_rrf_full_overlap():
    """Same IDs in both lists: both ranks contribute, ordering is correct."""
    r = _retriever()
    semantic = [_rec(1), _rec(2), _rec(3)]
    keyword = [_rec(2), _rec(1), _rec(3)]
    fused = r._fuse_rrf(semantic, keyword, top_k=3)

    ids = [x.id for x in fused]
    # IDs 1 and 2 each have ranks (1,2)/(2,1) → equal score; ID 3 has (3,3) → lowest.
    # 1 and 2 should rank above 3.
    assert ids[2] == 3
    assert set(ids[:2]) == {1, 2}


def test_fuse_rrf_no_overlap():
    """Disjoint lists: each ID gets exactly one contribution."""
    r = _retriever()
    semantic = [_rec(1), _rec(2)]
    keyword = [_rec(3), _rec(4)]
    fused = r._fuse_rrf(semantic, keyword, top_k=10)
    assert {x.id for x in fused} == {1, 2, 3, 4}
    # First rank in either list scores highest; IDs 1 and 3 should outscore 2 and 4.
    assert {fused[0].id, fused[1].id} == {1, 3}


def test_fuse_rrf_respects_top_k():
    r = _retriever()
    semantic = [_rec(i) for i in range(1, 6)]
    keyword = [_rec(i) for i in range(6, 11)]
    fused = r._fuse_rrf(semantic, keyword, top_k=3)
    assert len(fused) == 3


def test_fuse_rrf_empty_inputs():
    r = _retriever()
    assert r._fuse_rrf([], [], top_k=5) == []


def test_fuse_rrf_metadata_preserved():
    """Semantic + keyword ranks and scores are stamped onto the fused result."""
    r = _retriever()
    semantic = [_rec(7, score=0.91), _rec(8, score=0.80)]
    keyword = [_rec(7, score=0.65)]
    fused = r._fuse_rrf(semantic, keyword, top_k=2)
    by_id = {x.id: x for x in fused}
    assert by_id[7].semantic_rank == 1
    assert by_id[7].keyword_rank == 1
    assert by_id[7].semantic_score == 0.91
    assert by_id[7].keyword_score == 0.65
    assert by_id[8].keyword_rank is None
