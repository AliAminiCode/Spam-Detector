import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import preprocessing

preprocessing.ensure_nltk_data()


def test_preprocess_removes_stopwords():
    result = preprocessing.preprocess_text("this is a message about the weather")
    assert "is" not in result.split()
    assert "the" not in result.split()


def test_preprocess_stems_words():
    result = preprocessing.preprocess_text("running runner runs")
    words = result.split()
    assert all(word.startswith("run") for word in words)


def test_preprocess_removes_punctuation_tokens():
    result = preprocessing.preprocess_text("free!!! call 12345 now...")
    words = result.split()
    assert "!!!" not in words
    assert "..." not in words
    assert all(word.isalnum() for word in words)


def test_preprocess_lowercases_input():
    result = preprocessing.preprocess_text("FREE MONEY NOW")
    assert result == result.lower()


def test_preprocess_empty_string_returns_empty():
    assert preprocessing.preprocess_text("") == ""