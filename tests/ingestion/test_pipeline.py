"""Tests for IngestionPipeline._clean_text."""

from src.ingestion.pipeline import IngestionPipeline

clean = IngestionPipeline._clean_text


def test_clean_strips_citations():
    assert clean("Some text[1] with refs[2][3] here.") == "Some text with refs here."


def test_clean_strips_bold():
    assert clean("**Diego Coppola (22)** signed.") == "Diego Coppola (22) signed."


def test_clean_strips_italic():
    assert clean("*Tottenham* won.") == "Tottenham won."


def test_clean_collapses_whitespace():
    assert clean("foo    bar\n\tbaz") == "foo bar baz"


def test_clean_strips_outer_quotes():
    assert clean('"wrapped in quotes"') == "wrapped in quotes"


def test_clean_combined():
    raw = '"  Eintracht **Frankfurt** pursues Lenz[3][1]  this   window. "'
    assert clean(raw) == "Eintracht Frankfurt pursues Lenz this window."
