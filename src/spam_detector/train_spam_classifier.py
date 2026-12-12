# Author: Ali Amini |----> GitHub: https://github.com/AliAminiCode

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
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


def run_production(X_train, X_test, y_train, y_test, vectorizer):
    model = MODELS[PRODUCTION_MODEL]()
    model.fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    print_metrics(PRODUCTION_MODEL, metrics)

    cv_scores = cross_val_score(MODELS[PRODUCTION_MODEL](), X_train, y_train, cv=5, scoring='f1')
    print(f"\n5-Fold CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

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

    print(f"\n{'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1 Score':>10}")
    for name, metrics in results.items():
        print(f"{name:<20}{metrics['accuracy']:>10.4f}{metrics['precision']:>11.4f}{metrics['recall']:>9.4f}{metrics['f1']:>10.4f}")

    best_name = max(results, key=lambda name: results[name]['f1'])
    print(f"\nBest performing model: {best_name} (F1 = {results[best_name]['f1']:.4f})")
    print("No model artifacts were saved (exploration mode).")


def main():
    parser = argparse.ArgumentParser(description="Train and/or compare spam classification models.")
    parser.add_argument(
        '--mode',
        choices=['production', 'exploration'],
        default='production',
        help="production: train and save only the selected model. exploration: compare all models, save nothing."
    )
    args = parser.parse_args()

    try:
        preprocessing.download_nltk_data()
    except Exception as download_err:
        raise RuntimeError(f"Failed to download NLTK data: {str(download_err)}. Please connect to the internet and run the script again.")
    else:
        print("NLTK data downloaded successfully.")

    data = load_dataset()
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(data['processed_message'])
    y = data['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if args.mode == 'production':
        run_production(X_train, X_test, y_train, y_test, vectorizer)
    else:
        run_exploration(X_train, X_test, y_train, y_test)


if __name__ == '__main__':
    main()
