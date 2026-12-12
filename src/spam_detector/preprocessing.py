# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import functools

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()


def add_nltk_path(path):
    """Register an extra directory where NLTK should look for its data."""
    if path not in nltk.data.path:
        nltk.data.path.append(path)


@functools.lru_cache(maxsize=1)
def get_stop_words():
    """Load the English stopwords once, on first use."""
    return frozenset(stopwords.words('english'))


def ensure_nltk_data():
    """Raise LookupError if the required NLTK data is not installed."""
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt_tab')
    get_stop_words()


def download_nltk_data():
    nltk.download('stopwords')
    nltk.download('punkt_tab')
    get_stop_words.cache_clear()
    get_stop_words()


def preprocess_text(text):
    stop_words = get_stop_words()
    words = nltk.word_tokenize(text.lower())
    words = [stemmer.stem(word) for word in words if word.isalnum() and word not in stop_words]
    return ' '.join(words)
