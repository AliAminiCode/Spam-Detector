# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import os

import joblib

from spam_detector import preprocessing


def load_resources(base_path):
    model = None
    vectorizer = None
    error_message = None

    try:
        model = joblib.load(os.path.join(base_path, 'models', 'spam_model.pkl'))
        vectorizer = joblib.load(os.path.join(base_path, 'models', 'vectorizer.pkl'))
    except Exception as e:
        error_message = f"Error: {str(e)}"
        return model, vectorizer, error_message

    try:
        preprocessing.ensure_nltk_data()
    except LookupError:
        try:
            preprocessing.download_nltk_data()
        except Exception as download_err:
            error_message = (
                f"Failed to download NLTK data: {str(download_err)}. "
                "Please connect to the internet and restart the app."
            )
    except Exception as e:
        error_message = f"Error: {str(e)}"

    return model, vectorizer, error_message