"""Tests for the content_hash helper and computed Pydantic fields."""

import unicodedata

from src.db.models import (
    ArticleCreate,
    DecisionCreate,
    content_hash,
)
from src.novelty.models import Decision


def test_content_hash_stable():
    """Same input → same hash, every time."""
    h1 = content_hash("hello world")
    h2 = content_hash("hello world")
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex digest


def test_content_hash_whitespace_normalized():
    """Leading/trailing whitespace doesn't change the hash."""
    assert content_hash("foo") == content_hash("  foo  ")
    assert content_hash("foo") == content_hash("foo\n")


def test_content_hash_differs_for_different_text():
    assert content_hash("foo") != content_hash("bar")


def test_content_hash_internal_whitespace_collapsed():
    """Tabs, newlines, and runs of spaces inside the text don't change the hash."""
    assert content_hash("foo bar") == content_hash("foo  bar")
    assert content_hash("foo bar") == content_hash("foo\tbar")
    assert content_hash("foo bar") == content_hash("foo\nbar")


def test_content_hash_footnote_invariant():
    """Wikipedia-style footnote markers don't change the hash."""
    assert content_hash("foo[1] bar") == content_hash("foo bar")
    assert content_hash("foo[12] bar[3]") == content_hash("foo bar")


def test_content_hash_markdown_emphasis_invariant():
    """Bold and italic emphasis around words don't change the hash."""
    assert content_hash("**Tottenham** won") == content_hash("Tottenham won")
    assert content_hash("*Tottenham* won") == content_hash("Tottenham won")


def test_content_hash_unicode_nfc_invariant():
    """Pre-composed and decomposed Unicode forms hash to the same value."""
    base = "café"  # 'cafe' + combining acute accent → NFD form
    nfc = unicodedata.normalize("NFC", base)
    nfd = unicodedata.normalize("NFD", base)
    assert nfc != nfd  # the two normalization forms produce different byte sequences
    assert content_hash(nfc) == content_hash(nfd)


def test_article_create_computed_hash():
    """ArticleCreate.content_hash matches content_hash(text)."""
    a = ArticleCreate(
        text="some news article",
        embedding=[0.1, 0.2, 0.3],
        embedding_model="openai/text-embedding-3-small",
    )
    assert a.content_hash == content_hash("some news article")
    assert a.model_dump()["content_hash"] == a.content_hash


def test_decision_create_computed_hash():
    """DecisionCreate.incoming_text_hash matches content_hash(incoming_text)."""
    d = DecisionCreate(
        incoming_text="an incoming article",
        decision=Decision.PUBLISH,
        confidence=0.8,
        reasoning="new info",
    )
    assert d.incoming_text_hash == content_hash("an incoming article")
    dumped = d.model_dump()
    assert dumped["incoming_text_hash"] == d.incoming_text_hash
    # The dump should include all SQL bind params used by DecisionRepository.save
    expected_keys = {
        "incoming_text_hash",
        "incoming_text",
        "decision",
        "confidence",
        "reasoning",
        "top_match_id",
        "top_match_similarity",
    }
    assert expected_keys.issubset(dumped.keys())
