# Spam-Detector

[🇬🇧 English](README.md) · 🇮🇷 فارسی

[![CI](https://github.com/AliAminiCode/Spam-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/AliAminiCode/Spam-Detector/actions/workflows/ci.yml)

یک ابزار سبک تشخیص اسپم پیامک با پایتون که از NLP، SVM و Flet برای دسته‌بندی پیام‌ها به اسپم یا غیراسپم (ham) استفاده می‌کند.

## معرفی
Spam-Detector پیام‌های SMS را با استفاده از **پردازش زبان طبیعی (NLP)** برای پیش‌پردازش متن، **ماشین بردار پشتیبان (SVM)** برای دسته‌بندی مبتنی بر یادگیری ماشین، و رابط کاربری **Flet** برای تعامل با کاربر، به اسپم یا ham دسته‌بندی می‌کند. این پروژه یک رابط کاربری ساده با قابلیت تغییر تم و یک فایل اجرایی مستقل برای استفاده آفلاین ارائه می‌دهد. ویژگی‌های کلیدی:
- **NLP**: توکن‌سازی (tokenization)، ریشه‌یابی (stemming) و یکسان‌سازی شماره‌تلفن، قیمت‌ها و نمادهای ارز برای پیش‌پردازش پیام‌ها.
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

برای دسته‌بندی یک پیام از خط فرمان:
```bash
uv run spam-check "Win a free iPhone!"
```
خروجی `SPAM` یا `HAM` است؛ با `--verbose` متن پیش‌پردازش‌شده و امتیاز SVM هم نمایش داده می‌شود. همین بررسی در GitHub از مسیر **Actions ← Classify message ← Run workflow** هم در دسترس است.

برای آموزش مدل نهایی (Production) (آموزش SVM و ذخیره در `models/`):
```bash
uv run python -m spam_detector.train_spam_classifier
```

برای مقایسه تمام مدل‌های پشتیبانی‌شده (SVM، Naive Bayes، Random Forest، XGBoost، KNN، Logistic Regression) بدون ذخیرهٔ هیچ خروجی‌ای:
```bash
uv run python -m spam_detector.train_spam_classifier --mode exploration
```

برای مقایسه همه مدل‌ها با اعتبارسنجی متقاطع (cross-validation) به‌جای یک تقسیم train/test، گزینه `--cv` را اضافه کنید (`4`، `5`، `10`، `20` یا `loo` برای leave-one-out):
```bash
uv run python -m spam_detector.train_spam_classifier --mode exploration --cv 10
```
این اعتبارسنجی گروه‌بندی‌شده است: TF-IDF فقط روی داده‌های آموزشی هر fold آموزش می‌بیند و پیام‌های یکسان همیشه در یک fold می‌مانند، پس هیچ پیامی هم در train و هم در test نمی‌آید. گزینه `loo` برای هر پیام یک مدل آموزش می‌دهد و Random Forest و XGBoost را (به‌خاطر زمان چند ساعته) کنار می‌گذارد. در حالت production، گزینه `--cv` (پیش‌فرض `5`) گزارش اعتبارسنجی مدل ذخیره‌شده را مشخص می‌کند.

برای اجرای مجموعه تست‌ها:
```bash
uv run pytest
```

برای بررسی سبک کد با [Ruff](https://docs.astral.sh/ruff/):
```bash
uv run ruff check .
```

## دیتاست
مدل روی [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida و Gómez Hidalgo، ۲۰۱۱) آموزش داده شده است: ۵٬۵۷۲ پیامک انگلیسی (۷۴۷ اسپم و ۴٬۸۲۵ ham) که از [آینهٔ Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) دانلود شده. مجوز دیتاست [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) و مجوز کد MIT است. پیام‌ها بیشتر پیامک‌های بریتانیایی و سنگاپوری دههٔ ۲۰۰۰ هستند، پس مدل ممکن است روی سبک پیام‌رسانی امروز خوب تعمیم پیدا نکند.

ارجاع: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

## عملکرد مدل‌ها
چند مدل مختلف با استفاده از ویژگی‌های یکسان TF-IDF (تک‌واژه‌ها + دوواژه‌ها) آموزش داده و مقایسه شدند. مدل SVM بهترین امتیاز F1 را داشت و به‌عنوان مدل نهایی (production) مورد استفاده قرار می‌گیرد.

معیارهای زیر **میانگین نتایج اعتبارسنجی متقاطع گروه‌بندی‌شدهٔ ۱۰-fold** هستند (`--mode exploration --cv 10`): TF-IDF فقط روی داده‌های آموزشی هر fold آموزش می‌بیند و پیام‌های یکسان در یک گروه قرار می‌گیرند تا هرگز هم در train و هم در test ظاهر نشوند. پیام‌های تقریباً مشابه گروه‌بندی نمی‌شوند و پیش‌پردازش هم روی همین foldها تنظیم شده است، پس عملکرد واقعی ممکن است کمی پایین‌تر باشد.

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

مدل SVM بهترین میانگین F1 را دارد، ولی فاصلهٔ آن با Logistic Regression (۰٫۹۵۵۵ در برابر ۰٫۹۵۳۴) از نوسان بین foldها (حدود ±۰٫۰۲) کوچک‌تر است. نتایج یک تقسیم ساده ۸۰/۲۰ معمولاً کمی خوش‌بینانه‌تر از اعداد اعتبارسنجی متقاطع هستند، چون پیام‌های تکراری بین train و test را در نظر نمی‌گیرند.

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

[![Download Exe](https://img.shields.io/badge/Download-Exe-blue?style=for-the-badge&logo=windows)](https://github.com/AliAminiCode/Spam-Detector/releases/tag/exe-v1.2)

## مشارکت
باگی پیدا کردید؟ آن را در [https://github.com/AliAminiCode/Spam-Detector/issues](https://github.com/AliAminiCode/Spam-Detector/issues) گزارش دهید.
توسعه‌دهنده: [Ali Amini](mailto:aliamini9728@gmail.com).
تحت مجوز [MIT License](https://github.com/AliAminiCode/Spam-Detector/blob/main/LICENSE).