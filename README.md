# Spam-Detector

🇬🇧 English · [🇮🇷 فارسی](README.fa.md)

[![CI](https://github.com/AliAminiCode/Spam-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/AliAminiCode/Spam-Detector/actions/workflows/ci.yml)

A lightweight Python-based SMS spam detector using NLP, SVM, and Flet for spam/ham classification.

## Overview
Spam-Detector classifies SMS messages as spam or ham using **Natural Language Processing (NLP)** for text preprocessing, a **Support Vector Machine (SVM)** for machine learning-based classification, and a **Flet** GUI for user interaction. It offers a simple interface with theme switching and a standalone executable for offline use. Key features:
- **NLP**: Tokenization, stemming, and normalization of phone numbers, prices, and currency symbols for message preprocessing.
- **SVM**: Accurate spam/ham classification using a trained model.
- **Flet GUI**: User-friendly interface for instant predictions with light/dark theme support.
- Offline support with bundled models and NLTK data.
- Error handling displayed in the GUI.

## Installation
This project uses [uv](https://docs.astral.sh/uv/) for dependency management and requires Python 3.12 or newer (uv can install it for you).

1. Install uv by following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository:
   ```bash
   git clone https://github.com/AliAminiCode/Spam-Detector.git
   cd Spam-Detector
   ```
3. Install dependencies (creates a local `.venv` automatically):
   ```bash
   uv sync
   ```
4. Download NLTK data:
   ```bash
   uv run python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"
   ```

## Usage
Run the GUI:
```bash
uv run spam-detector
```
Enter a message (e.g., "Win a free iPhone!" for spam) to see predictions.

To classify a single message from the command line:
```bash
uv run spam-check "Win a free iPhone!"
```
It prints `SPAM` or `HAM`; add `--verbose` to also see the preprocessed text and the SVM score. The same check is available on GitHub under **Actions → Classify message → Run workflow**.

To train the production model (trains SVM and saves it to `models/`):
```bash
uv run python -m spam_detector.train_spam_classifier
```

To compare all supported models (SVM, Naive Bayes, Random Forest, XGBoost, KNN, Logistic Regression) without saving any artifacts:
```bash
uv run python -m spam_detector.train_spam_classifier --mode exploration
```

To compare all models with cross-validation instead of a single train/test split, add `--cv` (`4`, `5`, `10`, `20`, or `loo` for leave-one-out):
```bash
uv run python -m spam_detector.train_spam_classifier --mode exploration --cv 10
```
Cross-validation is grouped: TF-IDF is fitted only on each fold's training data, and identical messages always stay in the same fold, so none appears in both train and test. `loo` fits one model per message and skips Random Forest and XGBoost because they would take hours. In production mode, `--cv` (default `5`) controls the cross-validation report printed for the saved model.

To run the test suite:
```bash
uv run pytest
```

To check code style with [Ruff](https://docs.astral.sh/ruff/):
```bash
uv run ruff check .
```

## Dataset
Trained on the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida & Gómez Hidalgo, 2011): 5,572 English SMS messages (747 spam, 4,825 ham), downloaded from the [Kaggle mirror](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the code under MIT. The messages are mostly UK and Singapore SMS from the 2000s, so the model may not generalize to modern messaging styles.

Citation: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

## Model Performance
Several models were trained and compared on the same TF-IDF features (unigrams + bigrams). SVM had the best F1 score and is used as the production model.

The metrics below are the **mean of 10-fold grouped cross-validation** (`--mode exploration --cv 10`): TF-IDF is fitted only on each fold's training data, and identical messages are grouped so they never appear in both train and test. Near-duplicate messages are not grouped and the preprocessing was tuned on the same folds, so real-world performance may be slightly lower.

<div align="center">

| Model               | Accuracy | Precision | Recall | F1 Score |
|---------------------|----------|-----------|--------|----------|
| SVM                 | 0.9883   | 0.9732    | 0.9387 | 0.9555   |
| Naive Bayes         | 0.9800   | 0.9955    | 0.8541 | 0.9182   |
| Random Forest       | 0.9847   | 0.9940    | 0.8922 | 0.9399   |
| XGBoost             | 0.9842   | 0.9794    | 0.9008 | 0.9380   |
| KNN                 | 0.9198   | 1.0000    | 0.4015 | 0.5700   |
| Logistic Regression | 0.9876   | 0.9657    | 0.9417 | 0.9534   |

</div>

SVM has the best mean F1, although its margin over Logistic Regression (0.9555 vs 0.9534) is well within the fold-to-fold variation (about ±0.02). Results from a single 80/20 split tend to be slightly more optimistic than cross-validated numbers because they do not account for duplicate messages shared between train and test.

## Screenshots
Check out Spam-Detector in action:

- **Ham Prediction(Dark Mode)**:

<div align="center">
  <img src="screenshots/ham_prediction.png" alt="Ham Prediction(Dark Mode)">
</div>

- **Spam Prediction(Light Mode)**:

<div align="center">
  <img src="screenshots/spam_prediction.png" alt="Spam Prediction(Light Mode)">
</div>

## Building the Executable
The standalone executable is built with `flet pack` (Windows). It bundles the models and a local copy of the NLTK data:

```powershell
uv run python -c "import nltk; nltk.download('stopwords', download_dir='nltk_data'); nltk.download('punkt_tab', download_dir='nltk_data')"
uv run flet pack src/spam_detector/__main__.py --name SpamDetector --icon assets/icon.ico --add-data "models;models" --add-data "nltk_data;nltk_data"
```
The result is `dist/SpamDetector.exe`.

## Download Executable

Try the standalone executable, which runs completely offline without needing an internet connection: 

[![Download Exe](https://img.shields.io/badge/Download-Exe-blue?style=for-the-badge&logo=windows)](https://github.com/AliAminiCode/Spam-Detector/releases/tag/exe-v1.2)

## Contribute
Found a bug? Report it at [https://github.com/AliAminiCode/Spam-Detector/issues](https://github.com/AliAminiCode/Spam-Detector/issues).  
Developed by [Ali Amini](mailto:aliamini9728@gmail.com).  
Licensed under the [MIT License](https://github.com/AliAminiCode/Spam-Detector/blob/main/LICENSE).