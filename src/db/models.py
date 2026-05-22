"""Database domain models."""

import hashlib
import re
import unicodedata
from datetime import datetime

from pydantic import BaseModel, Field, computed_field

from src.novelty.models import Decision

_FOOTNOTE_RE = re.compile(r"\[\d+\]")
_EMPHASIS_RE = re.compile(r"\*{1,2}(.+?)\*{1,2}")


def normalize_text(text: str) -> str:
    """Canonical form used for both storage and hashing.

    Unicode NFC, removes footnote markers ([1], [12]), strips markdown
    emphasis (**bold**, *italic*), collapses all whitespace runs to a
    single space, and trims. Applied identically to ingested articles
    and incoming decisions so cosmetic variations across feeds don't
    defeat hash-based dedup.
    """
    text = unicodedata.normalize("NFC", text)
    text = _FOOTNOTE_RE.sub("", text)
    text = _EMPHASIS_RE.sub(r"\1", text)
    return " ".join(text.split())


def content_hash(text: str) -> str:
    """SHA-256 hex digest of the canonically normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


class ArticleCreate(BaseModel):
    """Payload for inserting a new article."""

    text: str = Field(..., min_length=1)
    embedding: list[float] = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        return content_hash(self.text)


class ArticleRecord(BaseModel):
    """An article row returned from the database."""

    id: int
    text: str
    score: float = 0.0

    model_config = {"frozen": True}


class DecisionCreate(BaseModel):
    """Payload for inserting a decision about whether to publish an article or not."""

    incoming_text: str
    decision: Decision
    confidence: float
    reasoning: str
    top_match_id: int | None = None
    top_match_similarity: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def incoming_text_hash(self) -> str:
        return content_hash(self.incoming_text)


class DecisionRecord(BaseModel):
    """A decision row returned from the database."""

    id: int
    incoming_text: str
    decision: Decision
    confidence: float
    reasoning: str
    top_match_id: int | None = None
    top_match_similarity: float | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    model_config = {"frozen": True}
