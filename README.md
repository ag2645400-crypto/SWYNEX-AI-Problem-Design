# SMS Spam Detection Using Machine Learning and NLP

**SWYNEX Technologies – AI/ML Internship (Task 1: AI Problem Design)**

An end-to-end, industry-structured machine learning and Natural Language Processing (NLP) system that automatically classifies SMS messages as **Ham** (genuine/legitimate) or **Spam** (unwanted, promotional, or fraudulent), complete with programmatic UCI dataset ingestion, exploratory data analysis, leakage-free Scikit-learn pipelines, Joblib serialization, CLI prediction, and a Streamlit web interface.

---

## Problem Statement

Unwanted SMS messages—including promotional blasts, fake lottery claims, and bank/OTP phishing scams—are a major security and productivity hazard. Static keyword filters fail against spelling variations, abbreviations, and obfuscated links, while overly aggressive rules risk blocking critical genuine messages such as banking OTPs or personal alerts. This project builds an automated, probabilistic NLP classifier that accurately separates **Spam** from **Ham** while minimizing false positives.

---

## Key Features

- **Programmatic Dataset Acquisition:** Automatically downloads and validates the official UCI SMS Spam Collection dataset.
- **Leakage-Free ML Pipelines:** Combines custom text preprocessing (`TextPreprocessor`), TF-IDF feature extraction (`TfidfVectorizer`), and classification inside Scikit-learn `Pipeline` objects.
- **Data-Driven Preprocessing & Feature Selection:** Uses 5-fold stratified cross-validation strictly on the training split to compare stop-word removal, lemmatization, word n-grams, and character n-grams (`char_wb`, 3–5).
- **Model Comparison & Selection:** Trains and compares **Multinomial Naive Bayes** and **Logistic Regression** on a stratified 80:20 split (`random_state=42`) and selects the winner by **Spam-class F1-score**.
- **Saved Model & Inference Ready:** Persists the winning pipeline with Joblib (`models/best_spam_classifier.joblib`) and provides both a CLI prediction script (`src/predict.py`) and an interactive **Streamlit** web UI (`app/app.py`).

---

## Technologies Used

- **Language:** Python 3
- **Data & Numerics:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **NLP & Machine Learning:** Scikit-learn (`TfidfVectorizer`, `Pipeline`, `MultinomialNB`, `LogisticRegression`), NLTK
- **Serialization & UI:** Joblib, Jupyter Notebook, Streamlit

---

## System Architecture

```mermaid
flowchart LR
    A["SMS Input"] --> B["Data Cleaning"]
    B --> C["Text Preprocessing"]
    C --> D["TF-IDF Feature Extraction (char_wb 3-5)"]
    D --> E["ML Classifier (Multinomial NB / Logistic Regression)"]
    E --> F["Spam / Ham Prediction + Probability"]
    F --> G["CLI / Streamlit Display"]
```

---

## Dataset Source & Attribution

- **Dataset:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Creators:** Tiago A. Almeida and José María Gómez Hidalgo (CC BY 4.0)
- **Raw Records:** 5,572 messages (`4,825` Ham / `86.59%`, `747` Spam / `13.41%`, `0` missing values, `403` duplicates)
- **Cleaned Records:** 5,169 unique messages (`4,516` Ham / `87.37%`, `653` Spam / `12.63%`)

---

## Project Structure

```text
SWYNEX-AI-Problem-Design/
├── data/
│   ├── README.md
│   └── sample_sms.csv
├── notebooks/
│   └── SMS_Spam_Detection.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
├── app/
│   └── app.py
├── models/
│   └── best_spam_classifier.joblib
├── reports/
│   ├── metrics.json
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── eda_class_distribution.png
│   ├── eda_message_length.png
│   └── eda_top_words.png
├── docs/
│   └── PROJECT_REPORT.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation & Setup (Windows / VS Code)

1. **Open the repository folder** in VS Code (`SWYNEX-AI-Problem-Design/`).
2. **Create and activate a virtual environment** in PowerShell:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

---

## Execution Commands

Run all commands from the `SWYNEX-AI-Problem-Design/` root directory:

1. **Download and inspect the dataset:**
   ```powershell
   python -m src.data_loader
   ```

2. **Train, compare models, and generate reports & saved model:**
   ```powershell
   python -m src.train
   ```

3. **Run predictions on the 5 built-in sample SMS messages:**
   ```powershell
   python -m src.predict
   ```

4. **Predict a custom SMS message from the CLI:**
   ```powershell
   python -m src.predict --message "Congratulations! You won a free gift card. Click http://bit.ly/claim"
   ```

5. **Launch the Streamlit web application:**
   ```powershell
   streamlit run app/app.py
   ```

6. **Explore the Jupyter Notebook:**
   Open `notebooks/SMS_Spam_Detection.ipynb` in VS Code or Jupyter Lab.

---

## Evaluation Metrics (Held-Out 20% Stratified Test Set, `n = 1,034`)

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-Score | FP (`Ham->Spam`) | FN (`Spam->Ham`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | **0.9865** | **0.9535** | **0.9389** | **0.9462** | **6** | **8** |
| Logistic Regression | 0.9845 | 0.9389 | 0.9389 | 0.9389 | 8 | 8 |

- **Selected Best Model:** `Multinomial Naive Bayes` (highest Spam-class F1-score = `0.9462`).

---

## Sample Predictions (`python -m src.predict`)

| # | Sample SMS Message | Prediction | Confidence |
| --- | --- | --- | ---: |
| 1 | *"Hey, are we still meeting outside the college library at 4:30 PM?"* | `HAM` | 100.00% |
| 2 | *"CONGRATULATIONS! You have won a FREE Rs.50,000 gift voucher. Click http://bit.ly/win-now to claim!"* | `SPAM` | 100.00% |
| 3 | *"URGENT! Your bank KYC is suspended. Reply with your OTP or call 1800-111-2222 immediately."* | `SPAM` | 99.94% |
| 4 | *"Can you share today's Python lab assignment notes on WhatsApp?"* | `HAM` | 99.87% |
| 5 | *"Win a brand new iPhone! Text WIN to 80888 now. Standard SMS charges apply."* | `SPAM` | 99.99% |

---

## Visualizations & Screenshots

Generated evaluation and EDA charts are saved in `reports/`:
- Confusion Matrix Comparison: [confusion_matrix.png](reports/confusion_matrix.png)
- Class Distribution: [eda_class_distribution.png](reports/eda_class_distribution.png)
- Message Length Comparison: [eda_message_length.png](reports/eda_message_length.png)
- Top Words (Ham vs. Spam): [eda_top_words.png](reports/eda_top_words.png)

*(Add your own local Streamlit UI screenshots here after running `streamlit run app/app.py`.)*

---

## Limitations & Future Improvements

- **Limitations:** Trained on English SMS messages from the UCI collection (historical UK/Singapore phrasing); text-only classification without sender/carrier metadata.
- **Future Scope:** Support multilingual/Hinglish SMS, evaluate lightweight transformer models (DistilBERT), expose a FastAPI inference endpoint, and add configurable decision thresholds.

---

## Author

- **Name:** Aditya Gupta
- **Program:** BCA (Specialization in Artificial Intelligence & Machine Learning)
- **Internship:** SWYNEX Technologies – AI/ML Internship (Task 1)
- **GitHub:** https://github.com/ag2645400-crypto
