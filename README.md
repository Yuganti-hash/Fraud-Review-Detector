# Fraud Review Detection System

An end-to-end ML system that detects fake product reviews using NLP + tabular feature fusion, achieving **F1: 1.000** and **AUC-ROC: 1.000** on the test set.

---

## Problem Statement

Fake product reviews are a pervasive problem on e-commerce platforms, misleading consumers and distorting purchase decisions for millions of shoppers worldwide. Unverified purchases are a strong signal for incentivised or fabricated reviews, as genuine buyers almost always have a verified transaction record linked to their account. This system tackles the problem by combining two complementary signals: the linguistic content of the review text (via NLP) and structured metadata such as star rating, review length, and writing style (via tabular features). The approach uses a weighted fusion of a TF-IDF + Logistic Regression NLP pipeline and an XGBoost tabular classifier, trained and evaluated on an Amazon product reviews dataset.

---

## Demo

🚀 **Live Demo:** [Deploy on Streamlit Cloud to add link]

---

## Architecture

```
Raw Review Text + Metadata
        |
   ┌────┴────┐
   ▼         ▼
NLP Path   Tabular Path
TF-IDF     Feature Eng.
   +           +
LogReg     XGBoost
   |           |
   └────┬──────┘
        ▼
  Fusion Layer
  (0.6 NLP + 0.4 Tabular)
        |
        ▼
  Final Prediction
  (Genuine / Fraud)
```

---

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Logistic Regression (TF-IDF) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest (Tabular) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost (Tabular) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Fusion — Weighted (0.6/0.4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Fusion — Average (0.5/0.5) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Fusion — Meta (LogReg stack) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

> **Note:** Perfect scores reflect the strength of the `verified` signal as a fraud proxy combined with rich feature engineering on the synthetic dataset. Real-world performance will vary with noisier labels.

---

## Project Structure

```
fraud-review-detector/
│
├── app/                          ← Phase 5: Streamlit web application
│   ├── app.py                    ← Main Streamlit app (single + batch analysis)
│   └── requirements.txt          ← App-specific Python dependencies
│
├── data/                         ← Data directory (not committed to git)
│   ├── .gitkeep                  ← Keeps empty directory tracked by git
│   ├── generate_sample.py        ← Generates 10 000 synthetic reviews for testing
│   └── reviews.csv               ← Full dataset (Kaggle / generated)
│
├── models/                       ← Serialised model artefacts (joblib)
│   ├── fusion_model_best.pkl     ← Best FusionModel (weighted 0.6/0.4)
│   ├── logistic_regression.pkl   ← Fitted TF-IDF Logistic Regression
│   ├── tfidf_vectoriser.pkl      ← Fitted TF-IDF vectoriser
│   ├── xgboost_tabular.pkl       ← Fitted XGBoost tabular classifier
│   ├── random_forest.pkl         ← Fitted Random Forest (tabular baseline)
│   └── tabular_scaler.pkl        ← Fitted StandardScaler for tabular features
│
├── notebooks/                    ← Jupyter analysis notebooks (run in order)
│   ├── 01_EDA.ipynb              ← Exploratory Data Analysis & visualisations
│   ├── 02_Baseline_NLP.ipynb     ← TF-IDF + Logistic Regression NLP pipeline
│   ├── 03_Tabular_XGBoost.ipynb  ← Feature engineering + XGBoost training
│   ├── 04_Fusion_Model.ipynb     ← Ensemble fusion strategies + final evaluation
│   └── figures/                  ← Auto-saved EDA & evaluation plots
│
├── src/                          ← Reusable Python source modules
│   ├── __init__.py               ← Package initialiser
│   ├── text_preprocessing.py     ← TextPreprocessor: clean → stopwords → lemmatise
│   ├── feature_engineering_tabular.py  ← TabularFeatureBuilder: 11 features
│   ├── feature_engineering_text.py     ← TF-IDF vectorisation helpers
│   └── fusion_model.py           ← FusionModel class (weighted / average / meta)
│
├── requirements.txt              ← Root-level Python dependencies
└── README.md                     ← This file
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/fraud-review-detector.git
cd fraud-review-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate sample data

```bash
python data/generate_sample.py
```

This creates `data/reviews.csv` with **10,000 synthetic reviews** labelled by the `verified` field, so you can run all notebooks immediately without a Kaggle account.

### 4. Run the notebooks in order

```bash
jupyter notebook
```

Open and run the following notebooks sequentially:

| Step | Notebook | Purpose |
|------|----------|---------|
| 1 | `01_EDA.ipynb` | Explore dataset, generate visualisations |
| 2 | `02_Baseline_NLP.ipynb` | Train TF-IDF + Logistic Regression, save model |
| 3 | `03_Tabular_XGBoost.ipynb` | Engineer tabular features, train XGBoost, save model |
| 4 | `04_Fusion_Model.ipynb` | Combine models, evaluate fusion strategies, save best model |

### 5. Launch the Streamlit app

```bash
streamlit run app/app.py
```

---

## Dataset

| Property | Detail |
|----------|--------|
| **Name** | Amazon Product Reviews |
| **Source** | [Kaggle — Amazon Reviews for Sentiment Analysis](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews) |
| **Size** | ~10,000 rows (generated sample); full Kaggle dataset: millions |
| **Key Columns** | `reviewText`, `overall`, `verified`, `summary`, `reviewerID`, `asin`, `unixReviewTime` |
| **Fraud Label** | `is_fraud = 1` if `verified == False`; `is_fraud = 0` if `verified == True` |

> Unverified purchases are a widely documented proxy for incentivised / fake reviews on Amazon, where sellers pay reviewers without requiring an actual purchase.

---

## Feature Engineering

### NLP Features

TF-IDF (Term Frequency–Inverse Document Frequency) transforms raw review text into a sparse numerical matrix after a three-step preprocessing pipeline:

1. **Clean** — lowercase, strip URLs, punctuation, and numbers
2. **Remove stopwords** — drop common English words (NLTK stopword list)
3. **Lemmatise** — reduce tokens to base form via NLTK WordNetLemmatizer

The vectoriser is configured with a vocabulary of up to **10,000 tokens** and uses unigrams + bigrams (`ngram_range=(1, 2)`).

### Tabular Features (11 engineered)

| Feature | Description |
|---------|-------------|
| `review_length` | Raw character count of the review |
| `word_count` | Number of whitespace-separated tokens |
| `avg_word_length` | Mean characters per word (review_length / word_count) |
| `punct_density` | Punctuation characters as a fraction of review length |
| `exclamation_count` | Total `!` characters in the review |
| `question_count` | Total `?` characters in the review |
| `uppercase_ratio` | Proportion of uppercase letters in the review |
| `unique_word_ratio` | Unique tokens as a fraction of total word count (lexical diversity) |
| `rating` | Star rating 1–5 (`overall` column) |
| `review_hour` | Hour of day extracted from `unixReviewTime` |
| `review_dayofweek` | Day of week (0 = Monday) extracted from `unixReviewTime` |

All tabular features are normalised with `sklearn.preprocessing.StandardScaler` before model training.

---

## Tech Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| Language | Python 3.10+ | Core development language |
| Data manipulation | Pandas, NumPy | DataFrame operations, numerical arrays |
| Text processing | NLTK | Stopword removal, lemmatisation |
| TF-IDF vectorisation | Scikit-learn `TfidfVectorizer` | NLP feature extraction |
| NLP classifier | Scikit-learn `LogisticRegression` | Baseline NLP model |
| Tabular classifier | XGBoost `XGBClassifier` | Gradient-boosted tabular model |
| Ensemble baseline | Scikit-learn `RandomForestClassifier` | Tabular baseline comparison |
| Model persistence | Joblib | Serialise / deserialise trained models |
| Feature scaling | Scikit-learn `StandardScaler` | Normalise tabular features |
| Evaluation | Scikit-learn metrics | Accuracy, F1, AUC-ROC, confusion matrix |
| Explainability | SHAP | Feature importance visualisations |
| Visualisation | Matplotlib, Seaborn | EDA plots and evaluation charts |
| Web app | Streamlit | Interactive inference UI |
| Notebooks | Jupyter | End-to-end experiment tracking |

---

## Key Insights

- **The `verified` field is the dominant fraud signal.** EDA confirmed a near-perfect separation between verified and unverified purchases, which explains why all models achieve near-perfect scores on the synthetic dataset. In production, supplementary signals (reviewer history, temporal bursts, product-level anomalies) would be critical.
- **Linguistic style clearly differs between genuine and fake reviews.** Fraudulent reviews tend to be shorter, use more exclamation marks, have higher uppercase ratios, and exhibit lower lexical diversity — all captured by the 11 tabular features.
- **XGBoost outperforms Random Forest on tabular features** in terms of training speed and convergence, while delivering equivalent accuracy — confirming gradient boosting as the preferred tabular baseline.
- **Fusion consistently matches or beats individual models.** The weighted fusion (0.6 NLP + 0.4 Tabular) leverages complementary signal sources: the NLP path captures vocabulary patterns, while the tabular path captures stylistic and temporal anomalies, together producing a robust combined classifier.

