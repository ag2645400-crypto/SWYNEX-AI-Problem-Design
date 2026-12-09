# SMS Spam Detection Using Machine Learning and Natural Language Processing (NLP)

**SWYNEX Technologies – AI/ML Internship (Task 1: AI Problem Design)**

---

## 1. Introduction

Short Message Service (SMS) remains one of the most widely used communication channels globally for personal messaging, banking alerts, One-Time Passwords (OTPs), appointment reminders, and delivery notifications. However, the low cost of bulk SMS gateways and automated messaging tools has enabled spammers and cybercriminals to flood mobile networks with unsolicited promotional advertisements, phishing links, fake prize claims, and credential-harvesting scams.

This project designs and implements an end-to-end, automated **SMS Spam Detection** system using **Natural Language Processing (NLP)** and **supervised Machine Learning (ML)**. Given an incoming SMS text message, the system preprocesses the text, extracts numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**, and predicts whether the message is **Spam** (unwanted, promotional, or fraudulent) or **Ham** (genuine and legitimate), along with calibrated class probabilities.

---

## 2. Problem Statement

Manual filtering or static keyword-based blacklists cannot keep pace with modern SMS spam. Spammers routinely bypass rule-based filters by altering spellings, embedding URLs, mixing numbers with text, or rotating promotional templates. At the same time, overly aggressive static filters risk blocking critical legitimate messages such as bank OTPs, college announcements, or medical reminders.

### Core Problem Definition

- **Problem Statement:** Automatically classify unstructured SMS messages into binary categories—`ham` (legitimate) or `spam` (unwanted/fraudulent)—with high precision and recall despite class imbalance and noisy short-text language.
- **Target Users:** Mobile network operators, messaging app developers, cybersecurity teams, enterprise customer-support gateways, and everyday smartphone users.
- **Proposed AI Solution:** A leakage-free Scikit-learn pipeline combining deterministic text normalization, TF-IDF vectorization over character n-grams (`char_wb`, 3–5), and a trained supervised classifier selected via Spam-class F1-score.
- **Input and Output:**
  - *Input:* A raw SMS string (e.g., `"URGENT! Your bank KYC is suspended..."`).
  - *Output:* Predicted class label (`ham` or `spam`) and associated class probabilities (`P(ham)`, `P(spam)`).
- **Project Scope:** Programmatic ingestion of the official UCI SMS Spam Collection dataset, data cleaning, exploratory data analysis, NLP preprocessing experiments, model comparison (Multinomial Naive Bayes vs. Logistic Regression), Joblib serialization, CLI inference, and an interactive Streamlit web application.
- **Business Value:** Reduces user exposure to SMS phishing (smishing) and financial fraud, lowers customer complaints for telecom carriers, and preserves trust in legitimate transactional SMS alerts.
- **Expected Outcomes:** A reproducible, modular GitHub-ready ML repository achieving strong Spam F1-score and low false-positive rates on unseen test messages.

---

## 3. Objectives

1. Acquire and inspect the official UCI SMS Spam Collection dataset programmatically.
2. Clean the corpus by checking missing values and removing exact duplicate messages to prevent train-test leakage.
3. Perform Exploratory Data Analysis (EDA) to uncover class imbalance, message length differences, and discriminative vocabulary patterns.
4. Implement clean, modular NLP text preprocessing and empirically test stop-word removal and lemmatization via cross-validation.
5. Extract numerical features using TF-IDF inside Scikit-learn pipelines to prevent data leakage.
6. Train and compare **Multinomial Naive Bayes** and **Logistic Regression** on a stratified 80:20 train-test split (`random_state=42`).
7. Evaluate both models using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and Classification Report, analyzing false positives and false negatives.
8. Save the best model pipeline with Joblib and expose predictions through both a Python CLI module (`src/predict.py`) and a Streamlit web app (`app/app.py`).

---

## 4. Literature / Background

Text classification is a foundational task in NLP. Early spam filters relied on hand-crafted regular expressions and keyword blocklists, which were brittle against obfuscation. Probabilistic text classification—most notably **Naive Bayes**—became widely adopted after Sahami et al. (1998) demonstrated strong spam filtering performance using bag-of-words features.

Almeida, Hidalgo, and Yamakami (2011) introduced the **SMS Spam Collection** dataset to address the unique challenges of SMS compared to email: SMS messages are significantly shorter (traditionally capped around 160 characters), rich in abbreviations (`ur`, `txt`, `pls`), slang, numeric shortcodes, and informal punctuation. Subsequent research has shown that combining **TF-IDF** weighting with subword/character n-grams and linear or probabilistic classifiers (**Multinomial Naive Bayes**, **Logistic Regression**, **Support Vector Machines**) provides fast, interpretable, and highly accurate baselines suitable for real-time mobile and server-side deployment.

---

## 5. Dataset Description

This project uses the official **UCI SMS Spam Collection** dataset:

- **Source URL:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Archive URL:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- **Creators:** Tiago A. Almeida and José María Gómez Hidalgo

### Structural Summary

The raw file (`SMSSpamCollection`) is a UTF-8 tab-separated file without headers containing two columns:
1. `label`: Ground-truth class (`ham` or `spam`).
2. `message`: Raw SMS text content.

| Metric | Raw Dataset | Cleaned Dataset (After Deduplication) |
| --- | ---: | ---: |
| Total Records | 5,572 | 5,169 |
| Missing Values (`label` / `message`) | 0 / 0 | 0 / 0 |
| Empty Messages | 0 | 0 |
| Duplicate Records | 403 | 0 |
| Ham Messages (`%`) | 4,825 (86.59%) | 4,516 (87.37%) |
| Spam Messages (`%`) | 747 (13.41%) | 653 (12.63%) |

Removing the 403 duplicate records ensures that identical messages do not leak across training and testing sets.

---

## 6. Technologies Used

| Technology / Library | Purpose in This Project |
| --- | --- |
| **Python 3** | Primary programming language for modular ML development |
| **Pandas** | Loading tab-separated SMS data, deduplication, and tabular summaries |
| **NumPy** | Numerical array operations and metric aggregations |
| **Matplotlib** | Creating figure layouts and saving evaluation/EDA plots |
| **Seaborn** | High-level statistical visualizations (bar plots, KDE histograms, heatmaps) |
| **Scikit-learn** | Stratified train-test split, cross-validation, `TfidfVectorizer`, `Pipeline`, `MultinomialNB`, `LogisticRegression`, and evaluation metrics |
| **NLTK** | English stop-word corpus and `WordNetLemmatizer` for controlled preprocessing experiments and EDA word filtering |
| **Joblib** | Saving and loading the trained end-to-end Scikit-learn pipeline |
| **Jupyter Notebook** | Interactive step-by-step experimentation, visualization, and storytelling |
| **Streamlit** | Lightweight web UI consuming the saved `.joblib` pipeline for live inference |

---

## 7. System Architecture

The end-to-end architecture ensures identical preprocessing during training and inference by wrapping `TextPreprocessor`, `TfidfVectorizer`, and the classifier inside a single Scikit-learn `Pipeline`.

```mermaid
flowchart LR
    A["SMS Input"] --> B["Data Cleaning (Null & Duplicate Check)"]
    B --> C["Text Preprocessing (Lowercase, URL/Email Tokens, Whitespace)"]
    C --> D["TF-IDF Feature Extraction (char_wb 3-5 n-grams)"]
    D --> E["ML Classifier (Multinomial NB / Logistic Regression)"]
    E --> F["Spam / Ham Prediction & Probability"]
    F --> G["Result Display (CLI / Streamlit UI)"]
```

---

## 8. Data Preprocessing

Text preprocessing is implemented in `src/preprocessing.py` via `preprocess_text` and the Scikit-learn compatible `TextPreprocessor` transformer:

1. **Lowercasing:** Converts all characters to lowercase so `"FREE"`, `"Free"`, and `"free"` map to the same representation.
2. **URL & Email Normalization:** Replaces `http://...`, `https://...`, and `www....` links with `urltoken`, and email addresses with `emailtoken`, allowing the model to generalize across unseen phishing domains.
3. **Punctuation & Special Character Handling:** Replaces non-alphanumeric characters (`[^a-z0-9\s]`) with spaces rather than deleting them outright, preventing adjacent tokens separated by slashes or hyphens (e.g., `call/text`) from merging.
4. **Whitespace Normalization:** Collapses consecutive spaces, tabs, and newlines into single spaces and trims leading/trailing whitespace.
5. **Conditional Stop-word Removal & Lemmatization:** Implemented as configurable options and benchmarked using 5-fold stratified cross-validation on the training set only.

### Experimental Justification (5-Fold Stratified CV on Training Set)

| Preprocessing & N-Gram Configuration | NB CV Spam F1 | LR CV Spam F1 |
| --- | ---: | ---: |
| Word `(1, 2)`, keep stopwords, no lemmatization | 0.9331 | 0.9384 |
| Word `(1, 2)`, remove stopwords, no lemmatization | 0.9216 | 0.9218 |
| Word `(1, 2)`, remove stopwords + lemmatization | 0.9149 | 0.9174 |
| Word `(1, 1)` unigrams only, keep stopwords | 0.9257 | 0.9238 |
| **Character `char_wb (3, 5)` n-grams, keep stopwords** | **0.9433** | **0.9551** |

**Key Insight:** Removing stop words and lemmatizing slightly **reduced** Spam F1 in short SMS messages because words such as *"to"*, *"your"*, *"call"*, and *"now"* form important sequential cues in promotional and urgent spam phrasing. Therefore, stop-word removal and lemmatization were kept disabled in the final training pipeline (stop words were only filtered during EDA word-frequency plotting for readability).

---

## 9. Exploratory Data Analysis (EDA)

EDA scripts and notebook cells generated three primary visual artifacts in `reports/`:

1. **Class Distribution (`reports/eda_class_distribution.png`):** Shows `4,516` Ham (`87.37%`) vs. `653` Spam (`12.63%`) messages. Because the dataset is imbalanced (~7:1), Accuracy alone is insufficient and Spam-class Precision, Recall, and F1-score are prioritized.
2. **Message Length Distribution & Comparison (`reports/eda_message_length.png`):**
   - **Ham:** Mean = `70.91` characters (median = `53.0`), mean = `14.24` words.
   - **Spam:** Mean = `137.70` characters (median = `148.0`), mean = `23.74` words.
   - Spam messages are nearly twice as long on average, often packing promotional offers, shortcodes, and links close to the 160-character SMS boundary.
3. **Top Frequent Words (`reports/eda_top_words.png`):**
   - **Spam Top Words:** `call`, `free`, `txt`, `ur`, `stop`, `mobile`, `text`, `claim`, `reply`, `urltoken`, `prize`, `cash`, `150p`.
   - **Ham Top Words:** Conversational terms such as `get`, `ok`, `go`, `got`, `know`, `like`, `good`, `come`, `love`, `day` (alongside dataset-specific HTML entity tokens `gt` and `lt` from `&lt;#&gt;` placeholders in the raw UCI corpus).

---

## 10. Feature Extraction

Machine learning algorithms require fixed-length numerical feature vectors rather than variable-length text strings. **TF-IDF (Term Frequency–Inverse Document Frequency)** converts each message into a sparse numerical weight vector:

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1$$

- **Term Frequency (TF):** Measures how often a token or n-gram $t$ appears in message $d$ (with `sublinear_tf=True` applying $1 + \log(\text{tf})$ dampening).
- **Inverse Document Frequency (IDF):** Down-weights tokens appearing across many messages and boosts discriminative terms concentrated in specific classes.
- **Character N-grams (`char_wb`, range 3–5):** Extracts character substrings inside word boundaries (e.g., `"win"`, `"free"`, `"808"`, `"150p"`), capturing SMS slang, currency/numeric codes, and minor spelling variations.
- **Data Leakage Prevention:** `TfidfVectorizer` is placed inside a Scikit-learn `Pipeline` and fitted exclusively on the 80% training split (`4,135` messages).

---

## 11. Model Development

Using `train_test_split(..., test_size=0.20, stratify=y, random_state=42)`:
- **Training Split:** `4,135` messages (`3,613` Ham, `522` Spam)
- **Test Split:** `1,034` messages (`903` Ham, `131` Spam)

Two algorithms were trained and compared:

1. **Multinomial Naive Bayes (`MultinomialNB(alpha=0.1)`):** A fast probabilistic generative model applying Bayes' theorem with conditional feature independence across TF-IDF n-gram weights and Laplace/Lidstone smoothing (`alpha=0.1`).
2. **Logistic Regression (`LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced", random_state=42)`):** A discriminative linear classifier that models log-odds using a sigmoid function and adjusts class weights inversely proportional to class frequencies to counter the 87:13 imbalance.

---

## 12. Model Comparison

Evaluated on the held-out 20% stratified test set (`1,034` messages):

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1-Score |
| --- | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | **0.9865** | **0.9535** | **0.9389** | **0.9462** |
| Logistic Regression | 0.9845 | 0.9389 | 0.9389 | 0.9389 |

**Winner Selected (by Spam-class F1-score):** **Multinomial Naive Bayes** (`0.9462` Spam F1).

---

## 13. Performance Evaluation

### Metric Definitions

- **Accuracy:** Overall proportion of correct predictions $\frac{TP + TN}{TP + TN + FP + FN}$.
- **Precision (Spam):** $\frac{TP}{TP + FP}$ — Of all messages flagged as Spam, how many were truly Spam.
- **Recall (Spam):** $\frac{TP}{TP + FN}$ — Of all actual Spam messages, how many were caught.
- **F1-Score (Spam):** Harmonic mean of Spam Precision and Recall, balancing missed spam against false alarms.
- **Confusion Matrix:** Summarizes True Negatives (`Ham -> Ham`), False Positives (`Ham -> Spam`), False Negatives (`Spam -> Ham`), and True Positives (`Spam -> Spam`).

### Confusion Matrix Breakdown (`reports/confusion_matrix.png`)

| Model | TN (`Ham -> Ham`) | FP (`Ham -> Spam`) | FN (`Spam -> Ham`) | TP (`Spam -> Spam`) |
| --- | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | 897 | **6** | 8 | 123 |
| Logistic Regression | 895 | 8 | 8 | 123 |

### Error Analysis: False Positives vs. False Negatives

- **False Positives (FP — Genuine Ham flagged as Spam):** Multinomial Naive Bayes produced only **6** false positives out of 903 Ham messages (Ham Recall = `99.34%`). Minimizing false positives is critical in production SMS filtering because blocking a legitimate bank OTP, delivery PIN, medical appointment, or emergency message causes severe user frustration and business risk.
- **False Negatives (FN — Spam slipping through as Ham):** Both models missed **8** out of 131 Spam messages (Spam Recall = `93.89%`). False negatives allow nuisance or phishing texts into the inbox, which is why high Spam Recall must be paired with high Spam Precision.

---

## 14. Results and Discussion

Both models exceeded `98.4%` test accuracy and `93.8%` Spam F1-score. Character-level TF-IDF n-grams (`char_wb`, 3–5) proved particularly effective on SMS text because spammers frequently rely on compact codes, phone numbers, URLs, and abbreviations rather than formal grammar. Multinomial Naive Bayes outperformed balanced Logistic Regression slightly on Spam Precision (`0.9535` vs. `0.9389`) and Spam F1 (`0.9462` vs. `0.9389`) while also having fewer false positives (`6` vs. `8`), making it the ideal choice to export as `models/best_spam_classifier.joblib`.

Verification on 5 unseen sample messages via `src/predict.py`:
- Legitimate library meeting SMS → `HAM` (`100.00%`)
- Prize voucher phishing link SMS → `SPAM` (`100.00%`)
- Bank KYC/OTP scam SMS → `SPAM` (`99.94%`)
- Python lab assignment WhatsApp request → `HAM` (`99.87%`)
- Promotional iPhone shortcode SMS → `SPAM` (`99.99%`)

---

## 15. Limitations

1. **Historical & Geographic Bias:** The UCI dataset (collected around 2011–2012, largely UK/Singapore English SMS) contains region-specific pricing tokens (e.g., `150p`, `£`) and older spam styles, though URL/KYC/OTP generalization still works well.
2. **English-Only Scope:** Non-English or code-mixed SMS (e.g., Hinglish) are not represented in the training data.
3. **Evolving Adversarial Spam:** Modern smishing campaigns using subtle conversational social engineering without promotional keywords or links may evade bag-of-n-grams models.
4. **No Sender Metadata:** The classifier inspects message text only and does not incorporate carrier reputation, sender ID, or behavioral velocity signals.

---

## 16. Future Scope

- Incorporate multilingual and Hinglish SMS corpora for broader regional coverage.
- Fine-tune compact pretrained transformer encoders (e.g., DistilBERT or MobileBERT) for deeper semantic context detection.
- Add threshold tuning controls so organizations can trade off Spam Recall vs. False Positive tolerance based on domain risk.
- Wrap the Joblib pipeline in a REST API (FastAPI) with automated feedback loops for continuous retraining against emerging spam templates.

---

## 17. Conclusion

This project successfully designed, implemented, evaluated, and deployed an intermediate-level **SMS Spam Detection** system for **SWYNEX Technologies Internship – Task 1**. By combining clean modular Python engineering (`src/`), leakage-free Scikit-learn pipelines, empirical cross-validation for preprocessing/feature design, and transparent evaluation on the official UCI dataset, the final **Multinomial Naive Bayes** pipeline achieved **98.65% accuracy**, **95.35% Spam precision**, **93.89% Spam recall**, and **0.9462 Spam F1-score**, exported via Joblib and served through both a CLI predictor and a Streamlit web app.

---

## 18. References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11).
2. UCI Machine Learning Repository: *SMS Spam Collection Data Set*. https://archive.ics.uci.edu/dataset/228/sms+spam+collection
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
4. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
5. Sahami, M., Dumais, S., Heckerman, D., & Horvitz, E. (1998). *A Bayesian Approach to Filtering Junk E-Mail*. AAAI Workshop on Learning for Text Categorization.
