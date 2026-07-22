import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest

import preprocessing
from model_loader import load_resources

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), '..')


@pytest.fixture(scope="module")
def loaded_model():
    preprocessing.ensure_nltk_data()
    model, vectorizer, error_message = load_resources(PROJECT_ROOT)
    assert error_message is None, f"Model failed to load: {error_message}"
    return model, vectorizer


def predict(model, vectorizer, message):
    processed = preprocessing.preprocess_text(message)
    vectorized = vectorizer.transform([processed])
    return model.predict(vectorized)[0]


def test_model_and_vectorizer_load_without_error(loaded_model):
    model, vectorizer = loaded_model
    assert model is not None
    assert vectorizer is not None


def test_obvious_spam_is_classified_as_spam(loaded_model):
    model, vectorizer = loaded_model
    prediction = predict(model, vectorizer, "WINNER!! You have won a free prize, click here now to claim")
    assert prediction == 1


def test_obvious_ham_is_classified_as_ham(loaded_model):
    model, vectorizer = loaded_model
    prediction = predict(model, vectorizer, "Hey, are we still on for lunch tomorrow?")
    assert prediction == 0


def test_load_resources_reports_error_on_missing_model():
    model, vectorizer, error_message = load_resources('/nonexistent/path')
    assert model is None
    assert vectorizer is None
    assert error_message is not None