"""Tests for EmbeddingService."""

from unittest.mock import MagicMock

import pytest

from src.services.embedding import EmbeddingService


def _fake_response(vectors: list[list[float]]):
    """Build a stand-in for openai.embeddings.create(...).data[i].embedding."""
    response = MagicMock()
    response.data = [MagicMock(embedding=v) for v in vectors]
    return response


def _service_with_vectors(*batches: list[list[float]]) -> EmbeddingService:
    """Create an EmbeddingService whose .create returns the given batches in order."""
    service = EmbeddingService()
    service.client.embeddings.create = MagicMock(
        side_effect=[_fake_response(b) for b in batches]
    )
    return service


def test_embed_happy_path():
    service = _service_with_vectors([[0.1] * service_dim()])
    result = service.embed("hello")
    assert len(result) == service.dimension
    assert result == [0.1] * service.dimension


def test_embed_dimension_mismatch_raises():
    service = _service_with_vectors([[0.1, 0.2, 0.3]])  # 3-d, not the configured dim
    with pytest.raises(RuntimeError, match="dimension mismatch"):
        service.embed("hello")


def test_embed_batch_empty_input():
    service = EmbeddingService()
    service.client.embeddings.create = MagicMock()
    result = service.embed_batch([])
    assert result == []
    service.client.embeddings.create.assert_not_called()


def test_embed_batch_splits_on_batch_size():
    """250 items with batch_size=100 → 3 API calls (100 + 100 + 50)."""
    dim = service_dim()
    vec = [0.1] * dim
    service = _service_with_vectors([vec] * 100, [vec] * 100, [vec] * 50)
    result = service.embed_batch(["x"] * 250, batch_size=100)

    assert len(result) == 250
    assert service.client.embeddings.create.call_count == 3


def test_embed_batch_catches_dimension_mismatch_in_any_vector():
    """A bad vector anywhere in the batch should fail, not just the first."""
    dim = service_dim()
    good = [0.1] * dim
    bad = [0.1, 0.2]  # wrong dim
    service = _service_with_vectors([good, good, bad])

    with pytest.raises(RuntimeError, match="dimension mismatch"):
        service.embed_batch(["a", "b", "c"], batch_size=100)


def service_dim() -> int:
    """Resolve the configured embedding dimension at test time."""
    return EmbeddingService().dimension
