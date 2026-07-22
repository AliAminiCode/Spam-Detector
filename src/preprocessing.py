# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
stop_words = None


def ensure_nltk_data():
    global stop_words
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt_tab')
    stop_words = set(stopwords.words('english'))


def download_nltk_data():
    global stop_words
    nltk.download('stopwords')
    nltk.download('punkt_tab')
    stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    words = nltk.word_tokenize(text.lower())
    words = [stemmer.stem(word) for word in words if word.isalnum() and word not in stop_words]
    return ' '.join(words)