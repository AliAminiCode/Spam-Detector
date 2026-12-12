# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import argparse
import os
import sys

from spam_detector import preprocessing
from spam_detector.model_loader import load_resources

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def classify(message, model, vectorizer):
    """Return (label, score, processed_text) for one message. A positive score means spam."""
    processed = preprocessing.preprocess_text(message)
    features = vectorizer.transform([processed])
    label = "SPAM" if model.predict(features)[0] == 1 else "HAM"
    score = float(model.decision_function(features)[0]) if hasattr(model, "decision_function") else None
    return label, score, processed


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spam-check", description="Classify an SMS message as spam or ham.")
    parser.add_argument("message", nargs="+", help="the message text (quotes are optional)")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="also show the preprocessed text and the SVM score"
    )
    args = parser.parse_args(argv)

    model, vectorizer, error_message = load_resources(PROJECT_ROOT)
    if error_message:
        print(error_message, file=sys.stderr)
        return 1

    label, score, processed = classify(" ".join(args.message), model, vectorizer)
    print(label)
    if args.verbose:
        print(f"processed: {processed}")
        if score is not None:
            print(f"score: {score:+.3f} (positive = spam)")
    return 0


if __name__ == "__main__":
    sys.exit(main())