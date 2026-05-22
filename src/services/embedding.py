"""Embedding service via OpenRouter (OpenAI-compatible API)."""

from openai import OpenAI

from src.config.settings import settings
from src.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Embeddings via OpenRouter (OpenAI-compatible API)."""

    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            max_retries=3,
        )
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model, input=text, dimensions=self.dimension
        )
        vector = response.data[0].embedding
        self._assert_dim(vector)
        return vector

    def embed_batch(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        logger.info("embedding_batch", count=len(texts))
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.model, input=batch, dimensions=self.dimension
            )
            vectors = [item.embedding for item in response.data]
            for v in vectors:
                self._assert_dim(v)
            all_embeddings.extend(vectors)
        return all_embeddings

    def _assert_dim(self, vector: list[float]) -> None:
        if len(vector) != self.dimension:
            raise RuntimeError(
                f"Embedding dimension mismatch: model {self.model!r} returned "
                f"{len(vector)}-d vector but config says {self.dimension}. "
                f"Check EMBEDDING_DIMENSION against the model's supported sizes."
            )
