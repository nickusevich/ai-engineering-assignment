"""Database session management and schema initialization."""

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from src.config.settings import settings
from src.logger import get_logger

logger = get_logger(__name__)

engine = create_engine(settings.database_url, pool_pre_ping=True, pool_size=5)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.

    :return: Database session generator
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_schema() -> None:
    """
    Create extensions and tables.

    Vector dimension is read from settings. Make sure it matches the embedding provider's output.

    Schema changes use CREATE TABLE IF NOT EXISTS. Existing dev databases
    must wipe their volume (`docker compose down -v`) for column additions
    to take effect. Production would use Alembic for reversible migrations;
    the inline DDL here is the take-home shortcut.
    """
    dim = settings.embedding_dimension
    if not isinstance(dim, int) or not (1 <= dim <= 4096):
        raise ValueError(f"Invalid embedding dimension: {dim}")

    with get_session() as session:
        session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        # f-string is safe here: dim is validated as int above, and DDL doesn't support param binding
        session.execute(text(f"""
            CREATE TABLE IF NOT EXISTS articles (
                id SERIAL PRIMARY KEY,
                content_hash TEXT NOT NULL UNIQUE,
                text TEXT NOT NULL,
                embedding vector({dim}),
                embedding_model TEXT NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
            )
        """))
        session.execute(text("""
            CREATE TABLE IF NOT EXISTS decisions (
                id SERIAL PRIMARY KEY,
                incoming_text_hash TEXT NOT NULL UNIQUE,
                incoming_text TEXT NOT NULL,
                decision TEXT NOT NULL,
                confidence FLOAT NOT NULL,
                reasoning TEXT,
                top_match_id INT REFERENCES articles(id),
                top_match_similarity FLOAT,
                created_at TIMESTAMPTZ DEFAULT now(),
                updated_at TIMESTAMPTZ DEFAULT now()
            )
        """))

    logger.info("schema_initialized", embedding_dimension=dim)


def check_connection() -> bool:
    try:
        with get_session() as session:
            session.execute(text("SELECT 1"))
            session.execute(text("SELECT vector '[1,2,3]'"))
        logger.info("database_ok")
        return True
    except Exception as e:
        logger.error("database_failed", error=str(e))
        return False


def assert_embedding_model_consistent(current_model: str) -> None:
    """
    Refuse to start if the DB has vectors from a different embedding model.

    Mixing vectors from two models in the same space silently corrupts similarity
    search (cosine distance becomes meaningless across embedding spaces). Catch
    the drift at boot, not after a week of bad rankings.
    """
    with get_session() as session:
        rows = session.execute(
            text("SELECT DISTINCT embedding_model FROM articles")
        ).fetchall()

    models = {r.embedding_model for r in rows}
    if not models or models == {current_model}:
        return

    raise RuntimeError(
        f"Embedding model mismatch: DB has vectors from {sorted(models)}, "
        f"config says {current_model!r}. Wipe the DB volume "
        f"(`docker compose down -v`) or revert EMBEDDING_MODEL."
    )
