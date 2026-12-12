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

To run the test suite:
```bash
uv run pytest
```

## Model Performance
Several models were trained and compared on the same TF-IDF features (unigrams + bigrams). SVM had the best F1 score and is used as the production model:

<div align="center">

| Model               | Accuracy | Precision | Recall | F1 Score |
|---------------------|----------|-----------|--------|----------|
| SVM                 | 0.9839   | 0.9645    | 0.9128 | 0.9379   |
| Naive Bayes         | 0.9713   | 0.9916    | 0.7919 | 0.8806   |
| Random Forest       | 0.9794   | 1.0000    | 0.8456 | 0.9164   |
| XGBoost             | 0.9758   | 0.9485    | 0.8658 | 0.9053   |
| KNN                 | 0.9139   | 1.0000    | 0.3557 | 0.5248   |
| Logistic Regression | 0.9776   | 0.9189    | 0.9128 | 0.9158   |

</div>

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
