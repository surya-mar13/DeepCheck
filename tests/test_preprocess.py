"""
test_preprocess.py
-------------------
Unit tests for src/preprocess.py.

Run with:
    python -m pytest tests/ -v
    (from the project root)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text  # noqa: E402


def test_lowercases_text():
    assert clean_text("BREAKING NEWS") == "breaking news"


def test_strips_urls():
    result = clean_text("Read more at https://example.com/article now")
    assert "https" not in result
    assert "example.com" not in result


def test_strips_html_tags():
    result = clean_text("This is <b>bold</b> text")
    assert "<b>" not in result
    assert "bold" in result


def test_removes_punctuation_and_digits():
    result = clean_text("Wow!!! 100% true, allegedly...")
    assert "!" not in result
    assert "100" not in result
    assert "%" not in result


def test_collapses_whitespace():
    result = clean_text("too      many     spaces")
    assert "  " not in result


def test_handles_non_string_input():
    assert clean_text(None) == ""
    assert clean_text(12345) == ""


def test_handles_empty_string():
    assert clean_text("") == ""
