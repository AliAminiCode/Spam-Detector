from spam_detector import preprocessing

preprocessing.ensure_nltk_data()


def test_preprocess_keeps_stopwords():
    assert "me" in preprocessing.preprocess_text("call me now").split()


def test_preprocess_replaces_phone_numbers():
    words = preprocessing.preprocess_text("ring 02073162414 now").split()
    assert "phonenum" in words
    assert "02073162414" not in words


def test_preprocess_replaces_currency_symbols():
    words = preprocessing.preprocess_text("win £250 now").split()
    assert any(w.startswith("currenc") for w in words)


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
