# Sentiment Analysis Using Natural Language Processing and Machine Learning

**Internship:** OASIS INFOBYTE (`OIBSIP`) — Data Analytics Level 1  
**Task:** Task 4 — Sentiment Analysis  

---

## 1. Task 4 Objective

Design and implement an end-to-end, reproducible **three-class Sentiment Analysis** pipeline capable of classifying social media text into **Positive**, **Negative**, and **Neutral** sentiments using Natural Language Processing (NLP), TF-IDF feature extraction, and supervised Machine Learning classifiers, complete with exploratory analysis, model evaluation, WordCloud visualizations, error analysis, and an inference helper.

---

## 2. Project Overview

Customer sentiment on social platforms provides immediate feedback on service quality, operational disruptions, and brand perception. In this project, we analyze **14,640** real tweets directed at major US airlines, build a negation-aware NLTK preprocessing pipeline, transform text into unigram/bigram TF-IDF vectors without data leakage, compare **Multinomial Naive Bayes** and **Logistic Regression** on a stratified 80/20 split, inspect model errors, and provide a reusable `predict_sentiment(text)` function.

---

## 3. Dataset Source and Description

- **Dataset:** Twitter US Airline Sentiment (`Tweets.csv`), preserved untouched in [`dataset/original_sentiment_dataset.csv`](dataset/original_sentiment_dataset.csv).
- **Original Source:** CrowdFlower / Kaggle — Twitter US Airline Sentiment (February 2015 tweets across six US airlines).
- **Download URL:** `https://raw.githubusercontent.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/master/Tweets.csv`
- **Raw Dimensions:** `14,640` rows × `15` columns.
- **Key Columns:**
  - `text` — Raw tweet content (0 missing values).
  - `airline_sentiment` — Human-labelled target sentiment (`negative`, `neutral`, `positive`; 0 missing values).
  - Auxiliary metadata: `tweet_id`, `airline_sentiment_confidence`, `negativereason`, `negativereason_confidence`, `airline`, `retweet_count`, `tweet_created`, `tweet_location`, `user_timezone`, etc.
- **Data Quality Findings:**
  - `36` exact full-row duplicates and `213` duplicate `text` records exist in the raw CSV export. To prevent identical tweets from leaking across training and testing splits, the raw file is preserved intact and `text` duplicates are removed prior to modeling (`14,427` unique tweets).
- **Original Class Distribution (`N = 14,640`):**
  - **Negative:** `9,178` (`62.69%`)
  - **Neutral:** `3,099` (`21.17%`)
  - **Positive:** `2,363` (`16.14%`)

![Sentiment Class Distribution](screenshots/01_sentiment_distribution.png)

---

## 4. Technologies Used

- **Language:** Python 3.12
- **Data Manipulation:** Pandas, NumPy
- **Natural Language Processing:** NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`)
- **Machine Learning & Feature Extraction:** Scikit-learn (`TfidfVectorizer`, `train_test_split`, `MultinomialNB`, `LogisticRegression`, `classification_report`, `confusion_matrix`)
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Interactive Environment:** Jupyter Notebook (`ipywidgets`, `nbconvert`)

---

## 5. NLP Preprocessing Pipeline

Implemented in `preprocess_text(text)` inside both [`src/sentiment_analysis.py`](src/sentiment_analysis.py) and [`notebooks/Sentiment_Analysis.ipynb`](notebooks/Sentiment_Analysis.ipynb):

1. **Missing-Value Safety:** Gracefully converts `NaN`, `None`, or non-string inputs into `""`.
2. **HTML & Quote Normalization:** Unescapes HTML entities (`&amp;` → `&`) and normalizes curly quotes.
3. **Lowercasing:** Converts all characters to lowercase.
4. **URL & Mention Removal:** Strips URLs (`http...`, `www...`) and Twitter `@handles` prior to punctuation removal.
5. **Negation-Aware Contraction Expansion:** Expands contractions (`won't` → `will not`, `can't` → `cannot`, `ain't` → `is not`, `n't` → ` not`) before punctuation is stripped.
6. **Punctuation, Special Character & Number Removal:** Retains lowercase alphabetic tokens and collapses extra whitespace.
7. **Tokenization:** Splits text into word tokens using NLTK `word_tokenize` (with safe fallback).
8. **Stopword Removal with Negation Preservation:** Filters standard NLTK English stopwords while **preserving** critical negation words (`no`, `not`, `nor`, `never`, `neither`, `none`, `nothing`, `nowhere`, `hardly`, `barely`, `scarcely`, `against`, `without`).
9. **Lemmatization:** Normalizes inflected forms to their base dictionary lemma via NLTK `WordNetLemmatizer`.

---

## 6. TF-IDF Feature Extraction

Machine learning algorithms require numerical inputs rather than raw text strings. **TF-IDF (Term Frequency – Inverse Document Frequency)** converts each preprocessed tweet into a sparse numerical vector by balancing local term frequency against corpus-wide rarity:

- **Configuration:** `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)`.
- **Leakage Prevention:** The vectorizer is **fitted strictly on the training split** (`fit_transform(X_train)`) and applied to the test split via `.transform(X_test)` only, resulting in feature matrices of shape `(11541, 10000)` for training and `(2886, 10000)` for testing.

---

## 7. Train / Test Split

The deduplicated modeling dataset (`14,427` tweets) is split using `train_test_split` with `test_size=0.20`, `random_state=42`, and `stratify=y`:

- **Training Set (80%):** `11,541` tweets (`Negative`: `7,264` / `62.94%`, `Neutral`: `2,445` / `21.19%`, `Positive`: `1,832` / `15.87%`)
- **Testing Set (20%):** `2,886` tweets (`Negative`: `1,816` / `62.92%`, `Neutral`: `612` / `21.21%`, `Positive`: `458` / `15.87%`)

---

## 8. Machine Learning Algorithms & Evaluation Methodology

Two supervised text classifiers were trained and evaluated on the identical TF-IDF representation without tuning on the test set:

1. **Multinomial Naive Bayes (`MultinomialNB(alpha=1.0)`):** Fast probabilistic baseline suited for sparse count/TF-IDF text vectors.
2. **Logistic Regression (`LogisticRegression(max_iter=1000, random_state=42)`):** Discriminative linear classifier optimizing multinomial cross-entropy with L2 regularization.

Both models were evaluated on the held-out test set (`N = 2,886`) using **Accuracy**, **Macro-averaged Precision**, **Macro-averaged Recall**, **Macro-averaged F1-Score**, **Weighted F1-Score**, per-class `classification_report`, and **Confusion Matrices**. Macro-averaged metrics ensure fair comparison across imbalanced Positive, Neutral, and Negative classes.

---

## 9. Actual Model Performance Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 0.7211 | 0.7900 | 0.5135 | 0.5500 | 0.6677 |
| **Logistic Regression** | **0.7911** | **0.7693** | **0.6782** | **0.7116** | **0.7783** |

**Best-Performing Model:** **Logistic Regression** (`Accuracy = 0.7911`, `Macro F1-Score = 0.7116`).  
While Naive Bayes achieves high precision on minority classes by predicting `Negative` very aggressively (`98.79%` Negative recall, `22.06%` Neutral recall, `33.19%` Positive recall), Logistic Regression delivers substantially better recall and F1 balance across all three sentiments (`Negative F1 = 0.8705`, `Neutral F1 = 0.5600`, `Positive F1 = 0.7043`).

![Model Performance Comparison](screenshots/07_model_comparison.png)

### Confusion Matrices

| Multinomial Naive Bayes | Logistic Regression |
| :---: | :---: |
| ![Naive Bayes Confusion Matrix](screenshots/05_confusion_matrix_naive_bayes.png) | ![Logistic Regression Confusion Matrix](screenshots/06_confusion_matrix_logistic_regression.png) |

---

## 10. WordCloud Visualizations

Class-specific WordClouds highlight dominant vocabulary per sentiment: **Positive** tweets emphasize gratitude and quality (*thank*, *great*, *love*, *service*, *awesome*, *best*), **Negative** tweets feature operational disruptions (*flight*, *cancelled*, *delay*, *hour*, *bag*, *wait*), and **Neutral** tweets center on inquiries and flight logistics (*flight*, *need*, *tomorrow*, *help*, *fleet*, *fleek*).

| Positive Sentiment | Negative Sentiment | Neutral Sentiment |
| :---: | :---: | :---: |
| ![Positive WordCloud](screenshots/02_wordcloud_positive.png) | ![Negative WordCloud](screenshots/03_wordcloud_negative.png) | ![Neutral WordCloud](screenshots/04_wordcloud_neutral.png) |

---

## 11. Error Analysis

On the held-out test set (`2,886` tweets), Logistic Regression misclassified **603** records (`20.89%`). Below are **five actual misclassified examples** from the test split:

| Original Tweet | Actual Sentiment | Predicted Sentiment | Likely Cause |
| :--- | :---: | :---: | :--- |
| `@united I forgot that Intl flights out of LAX don't go from Intl Terminal! Easiest re-check in ever! woo!` | Positive | Negative | Mixed sentiment & negation (`don't`, `forgot`, `re-check`) outweighing `"easiest"` and `"woo"`. |
| `@united all set. Figured it out at the baggage office!` | Neutral | Negative | Topic-sentiment conflation: `"baggage"` strongly correlates with complaints in training data. |
| `@JetBlue I have someone driving me, it's best to get a wheelchair once I get inside?` | Neutral | Negative | Ambiguous logistical question without explicit polarity nudged toward majority Negative class. |
| `@JetBlue don't worry, I'm gonna share with my row! 😁` | Neutral | Negative | Negation (`don't` → `not`) + `"worry"` paired with stripped emoji (`😁`) loses friendly tone. |
| `@united 877 from amsterdam to ewr, 02.27.2015, 737-300.` | Neutral | Negative | Sparse flight-log text after digit removal lacks sentiment cues, defaulting to majority prior. |

More broadly across the dataset, **sarcasm** (e.g., `"You guys are the best :)"` on complaint tweets) also challenges linear TF-IDF models because literal positive tokens reverse meaning in context.

---

## 12. Sample Sentiment Predictions

Using `predict_sentiment(text)` backed by `Logistic Regression`:

| Input Text | Predicted Sentiment |
| :--- | :---: |
| `"The flight was super smooth and the cabin crew was wonderfully helpful!"` | **Positive** |
| `"My flight was delayed by 4 hours and nobody at the gate gave us any update."` | **Negative** |
| `"What is the baggage allowance for an economy ticket to Chicago?"` | **Neutral** |
| `"Not bad at all, arrived on time with no issues at baggage claim."` | **Negative** |
| `"Worst airline experience ever, never flying with them again!"` | **Negative** |
| `"Boarding starts at gate B12 at 3:30 PM."` | **Negative** |

*(Note: Sentences containing domain complaint terms such as `baggage`, `issue`, `bad`, or `boarding`/`gate` illustrate how domain priors in the airline corpus influence linear TF-IDF scoring.)*

---

## 13. Installation & How to Run

### Installation

```bash
cd OIBSIP/DataAnalytics-L1-Task4-SentimentAnalysis
pip install -r requirements.txt
```

### Run the Jupyter Notebook

```bash
jupyter notebook notebooks/Sentiment_Analysis.ipynb
```

Or execute the notebook end-to-end from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Sentiment_Analysis.ipynb
```

### Run the Standalone Python Script

```bash
python src/sentiment_analysis.py
```

---

## 14. Project Folder Structure

```text
DataAnalytics-L1-Task4-SentimentAnalysis/
├── dataset/
│   └── original_sentiment_dataset.csv
├── notebooks/
│   └── Sentiment_Analysis.ipynb
├── src/
│   └── sentiment_analysis.py
├── reports/
│   └── model_evaluation_report.csv
├── screenshots/
│   ├── 01_sentiment_distribution.png
│   ├── 02_wordcloud_positive.png
│   ├── 03_wordcloud_negative.png
│   ├── 04_wordcloud_neutral.png
│   ├── 05_confusion_matrix_naive_bayes.png
│   ├── 06_confusion_matrix_logistic_regression.png
│   └── 07_model_comparison.png
├── output/
│   └── sentiment_predictions.csv
├── README.md
└── requirements.txt
```

---

## 15. Conclusion

This project delivers a complete, leakage-free, reproducible three-class NLP Sentiment Analysis pipeline. **Logistic Regression** paired with negation-preserving NLTK preprocessing and unigram/bigram TF-IDF features achieved **79.11% Accuracy** and **0.7116 Macro F1-Score**, outperforming **Multinomial Naive Bayes** (**72.11% Accuracy**, **0.5500 Macro F1-Score**). Future enhancements could incorporate class-weighted loss or resampling to boost Neutral/Positive recall and contextual transformer encoders to resolve sarcasm and nuanced pragmatics.
