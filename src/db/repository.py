"""Repository layer: all SQL operations isolated here"""

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.db.models import ArticleCreate, ArticleRecord, DecisionCreate, DecisionRecord
from src.logger import get_logger

logger = get_logger(__name__)


class ArticleRepository:
    """
    Repository for managing article records in the database.
    """

    def __init__(self, session: Session):
        self.session = session

    def insert(self, article: ArticleCreate) -> int | None:
        """Insert a single article. Returns the new id, or None on conflict (already ingested)."""
        result = self.session.execute(
            text(
                "INSERT INTO articles (content_hash, text, embedding, embedding_model) "
                "VALUES (:content_hash, :text, :embedding, :embedding_model) "
                "ON CONFLICT (content_hash) DO NOTHING "
                "RETURNING id"
            ),
            {
                "content_hash": article.content_hash,
                "text": article.text,
                "embedding": str(article.embedding),
                "embedding_model": article.embedding_model,
            },
        )
        row = result.first()
        return row.id if row else None

    def insert_batch(self, articles: list[ArticleCreate]) -> int:
        if not articles:
            return 0
        self.session.execute(
            text(
                "INSERT INTO articles (content_hash, text, embedding, embedding_model) "
                "VALUES (:content_hash, :text, :embedding, :embedding_model) "
                "ON CONFLICT (content_hash) DO NOTHING"
            ),
            [
                {
                    "content_hash": a.content_hash,
                    "text": a.text,
                    "embedding": str(a.embedding),
                    "embedding_model": a.embedding_model,
                }
                for a in articles
            ],
        )
        self.session.flush()
        logger.info("batch_inserted", count=len(articles))
        return len(articles)

    def find_existing_hashes(self, hashes: list[str]) -> set[str]:
        """Return the subset of input hashes that already exist in the database."""
        if not hashes:
            return set()
        result = self.session.execute(
            text("SELECT content_hash FROM articles WHERE content_hash = ANY(:hashes)"),
            {"hashes": hashes},
        )
        return {r.content_hash for r in result}

    def count(self) -> int:
        return self.session.execute(text("SELECT COUNT(*) FROM articles")).scalar_one()

    def search_semantic(
        self, embedding: list[float], limit: int
    ) -> list[ArticleRecord]:
        """Cosine similarity via pgvector."""
        result = self.session.execute(
            text(
                "SELECT id, text, 1 - (embedding <=> :embedding) AS score "
                "FROM articles ORDER BY embedding <=> :embedding LIMIT :limit"
            ),
            {"embedding": str(embedding), "limit": limit},
        )
        return [
            ArticleRecord(id=r.id, text=r.text, score=r.score)
            for r in result.fetchall()
        ]

    def search_keyword(self, query: str, limit: int) -> list[ArticleRecord]:
        """Full-text search via tsvector."""
        result = self.session.execute(
            text(
                "SELECT id, text, ts_rank(tsv, plainto_tsquery('english', :query)) AS score "
                "FROM articles WHERE tsv @@ plainto_tsquery('english', :query) "
                "ORDER BY score DESC LIMIT :limit"
            ),
            {"query": query, "limit": limit},
        )
        return [
            ArticleRecord(id=r.id, text=r.text, score=r.score)
            for r in result.fetchall()
        ]


class DecisionRepository:
    def __init__(self, session: Session):
        self.session = session

    def save(self, record: DecisionCreate) -> int:
        """
        Upsert a decision keyed by hash of the incoming article text.

        Re-running Task 2 on the same article overwrites the existing row (latest
        assessment wins) and advances `updated_at`. `created_at` is preserved.
        """
        result = self.session.execute(
            text(
                "INSERT INTO decisions ("
                "  incoming_text_hash, incoming_text, decision, confidence, reasoning, "
                "  top_match_id, top_match_similarity"
                ") VALUES ("
                "  :incoming_text_hash, :incoming_text, :decision, :confidence, :reasoning, "
                "  :top_match_id, :top_match_similarity"
                ") ON CONFLICT (incoming_text_hash) DO UPDATE SET "
                "  decision = EXCLUDED.decision, "
                "  confidence = EXCLUDED.confidence, "
                "  reasoning = EXCLUDED.reasoning, "
                "  top_match_id = EXCLUDED.top_match_id, "
                "  top_match_similarity = EXCLUDED.top_match_similarity, "
                "  updated_at = now() "
                "RETURNING id"
            ),
            record.model_dump(),
        )
        return result.scalar_one()

    def fetch_all(self) -> list[DecisionRecord]:
        """Retrieve all recorded decisions, most recent first."""
        result = self.session.execute(
            text(
                "SELECT id, incoming_text, decision, confidence, reasoning, "
                "top_match_id, top_match_similarity, created_at, updated_at "
                "FROM decisions ORDER BY updated_at DESC"
            )
        )
        return [
            DecisionRecord(
                id=r.id,
                incoming_text=r.incoming_text,
                decision=r.decision,
                confidence=r.confidence,
                reasoning=r.reasoning,
                top_match_id=r.top_match_id,
                top_match_similarity=r.top_match_similarity,
                created_at=r.created_at,
                updated_at=r.updated_at,
            )
            for r in result.fetchall()
        ]
