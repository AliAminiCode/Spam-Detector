# Spam-Detector

[🇬🇧 English](README.md) · 🇮🇷 فارسی

یک ابزار سبک تشخیص اسپم پیامک با پایتون که از NLP، SVM و Flet برای دسته‌بندی پیام‌ها به اسپم یا غیراسپم (ham) استفاده می‌کند.

## معرفی
Spam-Detector پیام‌های SMS را با استفاده از **پردازش زبان طبیعی (NLP)** برای پیش‌پردازش متن، **ماشین بردار پشتیبان (SVM)** برای دسته‌بندی مبتنی بر یادگیری ماشین، و رابط کاربری **Flet** برای تعامل با کاربر، به اسپم یا ham دسته‌بندی می‌کند. این پروژه یک رابط کاربری ساده با قابلیت تغییر تم و یک فایل اجرایی مستقل برای استفاده آفلاین ارائه می‌دهد. ویژگی‌های کلیدی:
- **NLP**: توکن‌سازی (tokenization)، ریشه‌یابی (stemming) و حذف کلمات ایست (stopword) برای پیش‌پردازش پیام‌ها.
- **SVM**: دسته‌بندی دقیق اسپم/ham با استفاده از یک مدل آموزش‌دیده.
- **رابط کاربری Flet**: رابطی کاربرپسند برای پیش‌بینی آنی با پشتیبانی از تم روشن/تاریک.
- پشتیبانی آفلاین با مدل‌ها و داده‌های NLTK همراه با برنامه.
- نمایش خطاها در رابط کاربری.

## نصب
این پروژه برای مدیریت وابستگی‌ها از [uv](https://docs.astral.sh/uv/) استفاده می‌کند و به پایتون ۳.۱۲ یا بالاتر نیاز دارد (uv می‌تواند آن را برای شما نصب کند).

۱. uv را طبق [راهنمای رسمی](https://docs.astral.sh/uv/getting-started/installation/) نصب کنید.
۲. کلون کردن مخزن:
   ```bash
   git clone https://github.com/AliAminiCode/Spam-Detector.git
   cd Spam-Detector
   ```
۳. نصب وابستگی‌ها (پوشه `.venv` به‌طور خودکار ساخته می‌شود):
   ```bash
   uv sync
   ```
۴. دانلود داده‌های NLTK:
   ```bash
   uv run python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt_tab')"
   ```

## استفاده
اجرای رابط کاربری:
```bash
uv run spam-detector
```
یک پیام وارد کنید (مثلاً "Win a free iPhone!" برای اسپم) تا پیش‌بینی را ببینید.

برای آموزش مدل نهایی (Production) (آموزش SVM و ذخیره در `models/`):
```bash
uv run python -m spam_detector.train_spam_classifier
```

برای مقایسه تمام مدل‌های پشتیبانی‌شده (SVM، Naive Bayes، Random Forest، XGBoost، KNN، Logistic Regression) بدون ذخیرهٔ هیچ خروجی‌ای:
```bash
uv run python -m spam_detector.train_spam_classifier --mode exploration
```

برای اجرای مجموعه تست‌ها:
```bash
uv run pytest
```

## عملکرد مدل‌ها
چند مدل مختلف با استفاده از ویژگی‌های یکسان TF-IDF (تک‌واژه‌ها + دوواژه‌ها) آموزش داده و مقایسه شدند. مدل SVM بهترین امتیاز F1 را داشت و به‌عنوان مدل نهایی (production) مورد استفاده قرار می‌گیرد:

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

## تصاویر
Spam-Detector را در عمل ببینید:

- **پیش‌بینی Ham (حالت تاریک)**:

<div align="center">
  <img src="screenshots/ham_prediction.png" alt="Ham Prediction(Dark Mode)">
</div>

- **پیش‌بینی Spam (حالت روشن)**:

<div align="center">
  <img src="screenshots/spam_prediction.png" alt="Spam Prediction(Light Mode)">
</div>

## ساخت فایل اجرایی
فایل اجرایی مستقل با `flet pack` ساخته می‌شود (ویندوز) و مدل‌ها و یک نسخه محلی از داده‌های NLTK را در خود دارد:

```powershell
uv run python -c "import nltk; nltk.download('stopwords', download_dir='nltk_data'); nltk.download('punkt_tab', download_dir='nltk_data')"
uv run flet pack src/spam_detector/__main__.py --name SpamDetector --icon assets/icon.ico --add-data "models;models" --add-data "nltk_data;nltk_data"
```
خروجی در `dist/SpamDetector.exe` قرار می‌گیرد.

## دانلود فایل اجرایی

فایل اجرایی مستقل را امتحان کنید که کاملاً آفلاین و بدون نیاز به اتصال اینترنت اجرا می‌شود:

[![Download Exe](https://img.shields.io/badge/Download-Exe-blue?style=for-the-badge&logo=windows)](https://github.com/AliAminiCode/Spam-Detector/releases/tag/exe-v1.1)

## مشارکت
باگی پیدا کردید؟ آن را در [https://github.com/AliAminiCode/Spam-Detector/issues](https://github.com/AliAminiCode/Spam-Detector/issues) گزارش دهید.
توسعه‌دهنده: [Ali Amini](mailto:aliamini9728@gmail.com).
تحت مجوز [MIT License](https://github.com/AliAminiCode/Spam-Detector/blob/main/LICENSE).
