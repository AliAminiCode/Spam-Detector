# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from spam_detector import preprocessing

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'sms_spam_collection.csv')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'spam_model.pkl')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'vectorizer.pkl')

MODELS = {
    'SVM': lambda: SVC(kernel='linear', class_weight='balanced'),
    'Naive Bayes': lambda: MultinomialNB(),
    'Random Forest': lambda: RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    'XGBoost': lambda: XGBClassifier(eval_metric='logloss', random_state=42),
    'KNN': lambda: KNeighborsClassifier(n_neighbors=5),
    'Logistic Regression': lambda: LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
}

PRODUCTION_MODEL = 'SVM'
VECTORIZER_PARAMS = {'max_features': 5000, 'ngram_range': (1, 2)}
RANDOM_STATE = 42
N_JOBS = -1

# Cross-validation options: k-fold with k in {4, 5, 10, 20}, or leave-one-out.
CV_CHOICES = ['4', '5', '10', '20', 'loo']
DEFAULT_CV = '5'
# These two would take hours under leave-one-out (one fit per sample), so they are skipped there.
SLOW_FOR_LOOCV = {'Random Forest', 'XGBoost'}

METRIC_LABELS = {'accuracy': 'Accuracy', 'precision': 'Precision', 'recall': 'Recall', 'f1': 'F1 Score'}
CV_SCORING = {
    'accuracy': make_scorer(accuracy_score),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'f1': make_scorer(f1_score, zero_division=0),
}


def build_vectorizer():
    return TfidfVectorizer(**VECTORIZER_PARAMS)


def load_dataset():
    data = pd.read_csv(DATA_PATH, encoding='latin-1')
    data = data[['label', 'message']]
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})
    data['processed_message'] = data['message'].apply(preprocessing.preprocess_text)
    return data


def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(y_test, predictions),
        'recall': recall_score(y_test, predictions),
        'f1': f1_score(y_test, predictions),
        'confusion_matrix': confusion_matrix(y_test, predictions),
    }


def print_metrics(name, metrics):
    print(f"\n{name}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    tn, fp, fn, tp = metrics['confusion_matrix'].ravel()
    print(f"Confusion Matrix: [[TN={tn} FP={fp}] [FN={fn} TP={tp}]]")


def print_comparison_table(metrics_by_model):
    print(f"\n{'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1 Score':>10}")
    for name, metrics in metrics_by_model.items():
        print(f"{name:<20}{metrics['accuracy']:>10.4f}{metrics['precision']:>11.4f}{metrics['recall']:>9.4f}{metrics['f1']:>10.4f}")


# ---------------------------------------------------------------------------
# Cross-validation (leak-free)
#
# Two sources of leakage are controlled here:
#   1. TF-IDF is part of a Pipeline, so in every fold the vocabulary and IDF
#      weights are learned from that fold's training rows only.
#   2. Messages whose preprocessed text is identical are treated as one group and
#      never split between train and test (the SMS dataset contains many repeats).
# ---------------------------------------------------------------------------

def cv_label(cv):
    return 'LOOCV' if cv == 'loo' else f'{cv}-fold'


def build_pipeline(name):
    return Pipeline([('tfidf', build_vectorizer()), ('model', MODELS[name]())])


def build_splitter(cv):
    if cv == 'loo':
        return LeaveOneGroupOut()
    return StratifiedGroupKFold(n_splits=int(cv), shuffle=True, random_state=RANDOM_STATE)


def models_for_cv(cv):
    return [name for name in MODELS if not (cv == 'loo' and name in SLOW_FOR_LOOCV)]


def cross_validate_model(name, texts, y, groups, cv):
    n_groups = len(set(groups))
    if cv != 'loo' and int(cv) > n_groups:
        raise ValueError(f"Cannot run {cv}-fold cross-validation: only {n_groups} distinct message groups.")

    pipeline = build_pipeline(name)
    splitter = build_splitter(cv)

    if cv == 'loo':
        # A single held-out sample has no meaningful F1, so pool every prediction
        # and compute each metric once over the whole dataset.
        predictions = cross_val_predict(pipeline, texts, y, groups=groups, cv=splitter, n_jobs=N_JOBS)
        return {
            'mean': {
                'accuracy': accuracy_score(y, predictions),
                'precision': precision_score(y, predictions, zero_division=0),
                'recall': recall_score(y, predictions, zero_division=0),
                'f1': f1_score(y, predictions, zero_division=0),
            },
            'std': None,
            'confusion_matrix': confusion_matrix(y, predictions),
        }

    scores = cross_validate(pipeline, texts, y, groups=groups, cv=splitter, scoring=CV_SCORING, n_jobs=N_JOBS)
    return {
        'mean': {key: scores[f'test_{key}'].mean() for key in METRIC_LABELS},
        'std': {key: scores[f'test_{key}'].std() for key in METRIC_LABELS},
        'confusion_matrix': None,
    }


def print_cv_metrics(name, cv, result):
    print(f"\n{name} - {cv_label(cv)} cross-validation")
    for key, label in METRIC_LABELS.items():
        line = f"{label + ':':<11}{result['mean'][key]:.4f}"
        if result['std'] is not None:
            line += f" (+/- {result['std'][key]:.4f})"
        print(line)
    if result['confusion_matrix'] is not None:
        tn, fp, fn, tp = result['confusion_matrix'].ravel()
        print(f"Confusion Matrix: [[TN={tn} FP={fp}] [FN={fn} TP={tp}]]")


def run_production(X_train, X_test, y_train, y_test, vectorizer, texts, y, groups, cv):
    model = MODELS[PRODUCTION_MODEL]()
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print_metrics(PRODUCTION_MODEL, metrics)

    if cv == 'loo':
        print("\nLOOCV fits one model per message group and can take a long time...")
    print_cv_metrics(PRODUCTION_MODEL, cv, cross_validate_model(PRODUCTION_MODEL, texts, y, groups, cv))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f'\n{PRODUCTION_MODEL} and vectorizer saved to models/')


def run_exploration(X_train, X_test, y_train, y_test):
    results = {}
    for name, build_model in MODELS.items():
        model = build_model()
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        print_metrics(name, results[name])

    print_comparison_table(results)

    best_name = max(results, key=lambda name: results[name]['f1'])
    print(f"\nBest performing model: {best_name} (F1 = {results[best_name]['f1']:.4f})")
    print("No model artifacts were saved (exploration mode).")


def run_exploration_cv(texts, y, groups, cv):
    if cv == 'loo':
        skipped = sorted(SLOW_FOR_LOOCV)
        print(
            "LOOCV fits one model per message group and can take a long time. "
            f"Skipping {', '.join(skipped)}; use a k-fold value for those."
        )

    results = {}
    for name in models_for_cv(cv):
        result = cross_validate_model(name, texts, y, groups, cv)
        print_cv_metrics(name, cv, result)
        results[name] = result['mean']

    print_comparison_table(results)

    best_name = max(results, key=lambda name: results[name]['f1'])
    print(f"\nBest performing model: {best_name} ({cv_label(cv)} mean F1 = {results[best_name]['f1']:.4f})")
    print("No model artifacts were saved (exploration mode).")


def main():
    parser = argparse.ArgumentParser(description="Train and/or compare spam classification models.")
    parser.add_argument(
        '--mode',
        choices=['production', 'exploration'],
        default='production',
        help="production: train and save only the selected model. exploration: compare all models, save nothing."
    )
    parser.add_argument(
        '--cv',
        choices=CV_CHOICES,
        default=None,
        metavar='{4,5,10,20,loo}',
        help="cross-validation: 4/5/10/20-fold or loo (leave-one-out). "
             "exploration: compare all models with this CV instead of a single train/test split. "
             f"production: CV used for the report on the saved model (default: {DEFAULT_CV}-fold)."
    )
    args = parser.parse_args()

    try:
        preprocessing.download_nltk_data()
    except Exception as download_err:
        raise RuntimeError(
            f"Failed to download NLTK data: {str(download_err)}. "
            "Please connect to the internet and run the script again."
        )
    else:
        print("NLTK data downloaded successfully.")

    data = load_dataset()
    texts = data['processed_message']
    y = data['label']
    groups = pd.factorize(texts)[0]

    if args.mode == 'exploration' and args.cv is not None:
        run_exploration_cv(texts, y, groups, args.cv)
        return

    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    if args.mode == 'production':
        run_production(X_train, X_test, y_train, y_test, vectorizer, texts, y, groups, args.cv or DEFAULT_CV)
    else:
        run_exploration(X_train, X_test, y_train, y_test)


if __name__ == '__main__':
    main()
