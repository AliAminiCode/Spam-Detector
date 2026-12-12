# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import functools
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

# Order matters: long digit runs first, then pence prices, then 5-digit short codes.
PHONE_RE = re.compile(r'\b\d{7,}\b')
PENCE_RE = re.compile(r'\b\d+(?:\.\d+)?p(?:pmsg|pm|/(?:msg|min|txt|text|sms))?\b')
SHORTCODE_RE = re.compile(r'\b\d{5}\b')
CURRENCY_RE = re.compile(r'å£|[£$€]')
TOKEN_RE = re.compile(r'[a-z0-9]+')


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
    """Lowercase, normalize numbers/prices/currency into placeholder tokens, tokenize and stem.

    Stopwords are kept on purpose: words like "me" and "you" are a strong ham signal.
    """
    text = text.lower().replace("'", "")
    text = PHONE_RE.sub(' phonenum ', text)
    text = PENCE_RE.sub(' pencetoken ', text)
    text = SHORTCODE_RE.sub(' shortcode ', text)
    text = CURRENCY_RE.sub(' currency ', text)
    return ' '.join(stemmer.stem(word) for word in TOKEN_RE.findall(text))