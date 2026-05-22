"""Ingestion pipeline: CSV -> embeddings -> Postgres."""

from pathlib import Path

import pandas as pd

from src.config.settings import settings
from src.db.connection import get_session
from src.db.models import ArticleCreate, content_hash, normalize_text
from src.db.repository import ArticleRepository
from src.logger import get_logger
from src.services.embedding import EmbeddingService

logger = get_logger(__name__)


class IngestionPipeline:
    """
    Load articles from CSV, generate embeddings for rows not already in the DB,
    and store them. Idempotent: keyed by sha256(text) so re-runs are no-ops and
    new CSV rows are picked up as deltas.
    """

    def __init__(self, embedding_service: EmbeddingService | None = None):
        self.embedding_service = embedding_service or EmbeddingService()

    def ingest_csv(self, csv_path: str | Path) -> int:
        """Load CSV, embed only what isn't already ingested, store. Returns total row count."""
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        if "text" not in df.columns:
            raise ValueError("CSV must contain a 'text' column")

        texts = [self._clean_text(t) for t in df["text"].dropna().tolist()]
        logger.info("csv_loaded", count=len(texts))

        hashes = [content_hash(t) for t in texts]

        with get_session() as session:
            repo = ArticleRepository(session)
            existing = repo.find_existing_hashes(hashes)
            total_before = repo.count()

        new_pairs = [(h, t) for h, t in zip(hashes, texts) if h not in existing]

        if not new_pairs:
            logger.info("no_new_articles", csv_rows=len(texts), db_count=total_before)
            return total_before

        new_texts = [t for _, t in new_pairs]
        embeddings = self.embedding_service.embed_batch(new_texts)

        articles = [
            ArticleCreate(
                text=t,
                embedding=e,
                embedding_model=settings.embedding_model,
            )
            for t, e in zip(new_texts, embeddings)
        ]

        with get_session() as session:
            repo = ArticleRepository(session)
            repo.insert_batch(articles)
            total_after = repo.count()

        logger.info(
            "new_articles_ingested",
            new=len(new_pairs),
            csv_rows=len(texts),
            db_count=total_after,
        )
        return total_after

    @staticmethod
    def _clean_text(text: str) -> str:
        """Strip CSV-cell wrapping quotes, then apply canonical text normalization."""
        text = text.strip().strip('"').strip()
        return normalize_text(text)
