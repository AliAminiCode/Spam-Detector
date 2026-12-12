# Spam-Detector

🇬🇧 English · [🇮🇷 فارسی](README.fa.md)

A lightweight Python-based SMS spam detector using NLP, SVM, and Flet for spam/ham classification.

## Overview
Spam-Detector classifies SMS messages as spam or ham using **Natural Language Processing (NLP)** for text preprocessing, a **Support Vector Machine (SVM)** for machine learning-based classification, and a **Flet** GUI for user interaction. It offers a simple interface with theme switching and a standalone executable for offline use. Key features:
- **NLP**: Tokenization, stemming, and stopword removal for message preprocessing.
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
Cross-validation is leak-free: TF-IDF is fitted inside every fold, and identical messages are never split between train and test. `loo` fits one model per message and skips Random Forest and XGBoost because they would take hours. In production mode, `--cv` (default `5`) controls the cross-validation report printed for the saved model.

To run the test suite:
```bash
uv run pytest
```

## Model Performance
Several models were trained and compared on the same TF-IDF features (unigrams + bigrams). SVM had the best F1 score and is used as the production model.

The metrics below are the **mean of 10-fold leak-free cross-validation** (`--mode exploration --cv 10`): TF-IDF is fitted inside each fold, and identical messages are grouped so they never appear in both train and test.

<div align="center">

| Model               | Accuracy | Precision | Recall | F1 Score |
|---------------------|----------|-----------|--------|----------|
| SVM                 | 0.9779   | 0.9222    | 0.9136 | 0.9174   |
| Naive Bayes         | 0.9678   | 0.9958    | 0.7636 | 0.8631   |
| Random Forest       | 0.9733   | 0.9951    | 0.8059 | 0.8898   |
| XGBoost             | 0.9716   | 0.9548    | 0.8292 | 0.8864   |
| KNN                 | 0.9160   | 0.9943    | 0.3763 | 0.5429   |
| Logistic Regression | 0.9732   | 0.8868    | 0.9198 | 0.9023   |

</div>

SVM ranks first in F1 for every tested fold count (4, 5, 10 and 20). Results from a single 80/20 split are slightly more optimistic than these numbers because they do not account for duplicate messages shared between train and test.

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

[![Download Exe](https://img.shields.io/badge/Download-Exe-blue?style=for-the-badge&logo=windows)](https://github.com/AliAminiCode/Spam-Detector/releases/tag/exe-v1.1)

## Contribute
Found a bug? Report it at [https://github.com/AliAminiCode/Spam-Detector/issues](https://github.com/AliAminiCode/Spam-Detector/issues).  
Developed by [Ali Amini](mailto:aliamini9728@gmail.com).  
Licensed under the [MIT License](https://github.com/AliAminiCode/Spam-Detector/blob/main/LICENSE).