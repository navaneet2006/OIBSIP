"""
Sentiment Analysis Using Natural Language Processing and Machine Learning
OASIS INFOBYTE Internship - Task 4 (Sentiment Analysis)

Reusable NLP preprocessing, TF-IDF vectorization, model training, evaluation,
visualization, error analysis, and prediction pipeline.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from wordcloud import WordCloud

SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_PALETTE = {
    "Negative": "#D9534F",
    "Neutral": "#F0AD4E",
    "Positive": "#2E8B57",
}
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
    "against",
    "without",
}

_STOP_WORDS_CACHE: set[str] | None = None
_LEMMATIZER_CACHE: WordNetLemmatizer | None = None
_NLTK_INITIALIZED: bool = False


def ensure_nltk_resources() -> dict[str, bool]:
    """
    Safely verify availability of required NLTK corpora/tokenizers and attempt
    download only if missing. Checks both unzipped folders and .zip archives.
    Returns availability status per resource.
    """
    resources = {
        "punkt": ("tokenizers/punkt", "tokenizers/punkt.zip"),
        "punkt_tab": ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"),
        "stopwords": ("corpora/stopwords", "corpora/stopwords.zip"),
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    }
    status: dict[str, bool] = {}
    for pkg, candidate_paths in resources.items():
        found = False
        for resource_path in candidate_paths:
            try:
                nltk.data.find(resource_path)
                found = True
                break
            except LookupError:
                continue
        if not found:
            try:
                found = bool(nltk.download(pkg, quiet=True))
            except Exception:
                found = False
        status[pkg] = found
    return status


def _get_nlp_tools() -> tuple[set[str], WordNetLemmatizer | None]:
    """Return cached stopword set (preserving negations) and lemmatizer."""
    global _STOP_WORDS_CACHE, _LEMMATIZER_CACHE, _NLTK_INITIALIZED
    if not _NLTK_INITIALIZED:
        ensure_nltk_resources()
        _NLTK_INITIALIZED = True

    if _STOP_WORDS_CACHE is None:
        try:
            base_stops = set(stopwords.words("english"))
        except LookupError:
            base_stops = set()
        _STOP_WORDS_CACHE = base_stops - NEGATION_WORDS

    if _LEMMATIZER_CACHE is None:
        try:
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("tests")
            _LEMMATIZER_CACHE = lemmatizer
        except LookupError:
            _LEMMATIZER_CACHE = None

    return _STOP_WORDS_CACHE, _LEMMATIZER_CACHE


def preprocess_text(text: Any) -> str:
    """
    Clean and normalize raw social media text for sentiment classification:
    1. Handle missing / non-string inputs safely.
    2. Unescape HTML entities and normalize curly quotes.
    3. Convert text to lowercase.
    4. Remove URLs and user @mentions.
    5. Expand common negation contractions before punctuation removal.
    6. Remove punctuation, special characters, and unnecessary numbers.
    7. Normalize whitespace and tokenize via NLTK word_tokenize.
    8. Remove English stopwords while preserving negation words.
    9. Apply WordNet lemmatization.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)) or not isinstance(text, str):
        return ""

    stop_words, lemmatizer = _get_nlp_tools()

    cleaned = html.unescape(text)
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    cleaned = cleaned.lower()

    # Remove URLs and Twitter handles before stripping punctuation
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"@\w+", " ", cleaned)

    # Expand negation contractions so negation cues survive punctuation removal
    cleaned = re.sub(r"\bwon't\b", "will not", cleaned)
    cleaned = re.sub(r"\bcan't\b", "cannot", cleaned)
    cleaned = re.sub(r"\bain't\b", "is not", cleaned)
    cleaned = re.sub(r"n't\b", " not", cleaned)

    # Remove punctuation, special characters, and digits
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return ""

    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = cleaned.split()

    processed_tokens: list[str] = []
    for token in tokens:
        if token in stop_words:
            continue
        if len(token) <= 1 and token != "no":
            continue
        lemma = lemmatizer.lemmatize(token) if lemmatizer is not None else token
        processed_tokens.append(lemma)

    return " ".join(processed_tokens)


def load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load the original labelled sentiment CSV dataset."""
    return pd.read_csv(dataset_path)


def summarize_dataset(df: pd.DataFrame, text_col: str = "text", label_col: str = "airline_sentiment") -> dict[str, Any]:
    """Compute exploratory statistics on the raw dataset."""
    counts = df[label_col].value_counts()
    percentages = (df[label_col].value_counts(normalize=True) * 100).round(2)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "exact_duplicates": int(df.duplicated().sum()),
        "text_duplicates": int(df.duplicated(subset=[text_col]).sum()),
        "class_counts": counts.to_dict(),
        "class_percentages": percentages.to_dict(),
    }


def prepare_modeling_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "airline_sentiment",
) -> pd.DataFrame:
    """
    Prepare a deduplicated DataFrame with standardized sentiment labels
    ('Negative', 'Neutral', 'Positive') and preprocessed text.
    """
    clean_df = df.copy()
    clean_df[text_col] = clean_df[text_col].fillna("").astype(str)
    clean_df["sentiment"] = clean_df[label_col].astype(str).str.strip().str.capitalize()
    clean_df = clean_df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    clean_df["cleaned_text"] = clean_df[text_col].apply(preprocess_text)
    return clean_df


def build_tfidf_vectorizer(
    max_features: int = 10000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create a configured Scikit-learn TfidfVectorizer instance."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )


def evaluate_classifier(
    model_name: str,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Calculate Accuracy, Macro Precision/Recall/F1, Weighted F1, report, and confusion matrix."""
    target_labels = labels or SENTIMENT_LABELS
    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report_dict = classification_report(
        y_true, y_pred, labels=target_labels, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=target_labels, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=target_labels)
    return {
        "model_name": model_name,
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm,
    }


def save_sentiment_distribution_chart(
    df: pd.DataFrame,
    output_path: str | Path,
    label_col: str = "sentiment",
) -> None:
    """Plot and save the sentiment class distribution bar chart."""
    order = [lbl for lbl in SENTIMENT_LABELS if lbl in df[label_col].unique()]
    counts = df[label_col].value_counts().reindex(order)
    total = counts.sum()

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=[SENTIMENT_PALETTE[lbl] for lbl in order],
        legend=False,
    )
    for idx, val in enumerate(counts.values):
        pct = (val / total) * 100 if total else 0.0
        ax.text(idx, val + total * 0.015, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_title("Sentiment Class Distribution in Dataset", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Sentiment Class", fontsize=11)
    ax.set_ylabel("Number of Tweets", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.18)
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_confusion_matrix_chart(
    cm: np.ndarray,
    model_name: str,
    output_path: str | Path,
    labels: list[str] | None = None,
    cmap: str = "Blues",
) -> None:
    """Plot and save a Seaborn heatmap for a model's confusion matrix."""
    target_labels = labels or SENTIMENT_LABELS
    plt.figure(figsize=(6.8, 5.4))
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=target_labels,
        yticklabels=target_labels,
        cbar=True,
        linewidths=0.5,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Sentiment", fontsize=11)
    ax.set_ylabel("Actual Sentiment", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_model_comparison_chart(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Plot and save a grouped bar chart comparing model evaluation metrics."""
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(9, 5.2))
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette="viridis")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Evaluation Metric", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(title="Classifier", loc="upper right", frameon=True)
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_sentiment_wordcloud(
    texts: pd.Series,
    sentiment_label: str,
    output_path: str | Path,
    colormap: str = "viridis",
) -> bool:
    """
    Generate and save a WordCloud image for a specific sentiment class.
    Returns True if generated, False if insufficient text exists.
    """
    combined_text = " ".join(t for t in texts.dropna().astype(str) if t.strip())
    if len(combined_text.split()) < 2:
        plt.figure(figsize=(8, 4.5))
        plt.text(
            0.5,
            0.5,
            f"Insufficient text available for {sentiment_label} WordCloud",
            ha="center",
            va="center",
            fontsize=12,
        )
        plt.axis("off")
        plt.title(f"{sentiment_label} Sentiment WordCloud", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close()
        return False

    wc = WordCloud(
        width=1000,
        height=550,
        background_color="white",
        colormap=colormap,
        max_words=150,
        collocations=False,
        random_state=42,
    ).generate(combined_text)

    plt.figure(figsize=(9.5, 5.2))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Most Frequent Words - {sentiment_label} Sentiment", fontsize=14, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return True


def make_sentiment_predictor(
    vectorizer: TfidfVectorizer,
    model: Any,
    preprocessor: Callable[[str], str] = preprocess_text,
) -> Callable[[str], str]:
    """Create a reusable predict_sentiment(text) callable bound to a fitted vectorizer and model."""

    def predict_sentiment(text: str) -> str:
        cleaned = preprocessor(text)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        return str(prediction)

    return predict_sentiment


def run_pipeline(project_root: str | Path) -> dict[str, Any]:
    """Execute the complete Sentiment Analysis workflow and save reports, outputs, and charts."""
    root = Path(project_root)
    dataset_path = root / "dataset" / "original_sentiment_dataset.csv"
    screenshots_dir = root / "screenshots"
    reports_dir = root / "reports"
    output_dir = root / "output"
    for folder in (screenshots_dir, reports_dir, output_dir):
        folder.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(dataset_path)
    raw_summary = summarize_dataset(raw_df)
    model_df = prepare_modeling_dataframe(raw_df)

    # Save sentiment class distribution chart (on full raw dataset labels)
    raw_plot_df = raw_df.copy()
    raw_plot_df["sentiment"] = raw_plot_df["airline_sentiment"].str.capitalize()
    save_sentiment_distribution_chart(
        raw_plot_df, screenshots_dir / "01_sentiment_distribution.png"
    )

    # 80/20 stratified train/test split on deduplicated tweets
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        model_df["cleaned_text"],
        model_df["sentiment"],
        model_df.index,
        test_size=0.20,
        random_state=42,
        stratify=model_df["sentiment"],
    )

    # Fit TF-IDF strictly on training data to prevent data leakage
    vectorizer = build_tfidf_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train models
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred = lr_model.predict(X_test_tfidf)

    nb_eval = evaluate_classifier("Multinomial Naive Bayes", y_test, nb_pred)
    lr_eval = evaluate_classifier("Logistic Regression", y_test, lr_pred)

    comparison_df = pd.DataFrame(
        [
            {
                "Model": nb_eval["model_name"],
                "Accuracy": round(nb_eval["accuracy"], 4),
                "Macro Precision": round(nb_eval["macro_precision"], 4),
                "Macro Recall": round(nb_eval["macro_recall"], 4),
                "Macro F1-Score": round(nb_eval["macro_f1"], 4),
                "Weighted F1-Score": round(nb_eval["weighted_f1"], 4),
            },
            {
                "Model": lr_eval["model_name"],
                "Accuracy": round(lr_eval["accuracy"], 4),
                "Macro Precision": round(lr_eval["macro_precision"], 4),
                "Macro Recall": round(lr_eval["macro_recall"], 4),
                "Macro F1-Score": round(lr_eval["macro_f1"], 4),
                "Weighted F1-Score": round(lr_eval["weighted_f1"], 4),
            },
        ]
    )
    comparison_df.to_csv(reports_dir / "model_evaluation_report.csv", index=False)

    # Best model selected dynamically by Macro F1-Score (tie-breaker: Accuracy)
    best_eval, best_model, best_pred = (
        (lr_eval, lr_model, lr_pred)
        if (lr_eval["macro_f1"], lr_eval["accuracy"]) >= (nb_eval["macro_f1"], nb_eval["accuracy"])
        else (nb_eval, nb_model, nb_pred)
    )

    # Save confusion matrices & model comparison chart
    save_confusion_matrix_chart(
        nb_eval["confusion_matrix"],
        "Multinomial Naive Bayes",
        screenshots_dir / "05_confusion_matrix_naive_bayes.png",
        cmap="Blues",
    )
    save_confusion_matrix_chart(
        lr_eval["confusion_matrix"],
        "Logistic Regression",
        screenshots_dir / "06_confusion_matrix_logistic_regression.png",
        cmap="Greens",
    )
    save_model_comparison_chart(
        comparison_df, screenshots_dir / "07_model_comparison.png"
    )

    # WordClouds per sentiment class
    wc_configs = [
        ("Positive", "Greens", "02_wordcloud_positive.png"),
        ("Negative", "Reds", "03_wordcloud_negative.png"),
        ("Neutral", "YlOrBr", "04_wordcloud_neutral.png"),
    ]
    for label, cmap, fname in wc_configs:
        class_texts = model_df.loc[model_df["sentiment"] == label, "cleaned_text"]
        save_sentiment_wordcloud(class_texts, label, screenshots_dir / fname, colormap=cmap)

    # Save test predictions & extract misclassified examples
    predictions_df = pd.DataFrame(
        {
            "Original_Text": model_df.loc[idx_test, "text"].values,
            "Cleaned_Text": X_test.values,
            "Actual_Sentiment": y_test.values,
            "Naive_Bayes_Predicted": nb_pred,
            "Logistic_Regression_Predicted": lr_pred,
            "Best_Model_Predicted": best_pred,
            "Is_Correct": (y_test.values == best_pred),
        }
    )
    predictions_df.to_csv(output_dir / "sentiment_predictions.csv", index=False)

    misclassified_df = predictions_df[~predictions_df["Is_Correct"]].copy()
    error_table = misclassified_df[
        ["Original_Text", "Actual_Sentiment", "Best_Model_Predicted"]
    ].rename(columns={"Best_Model_Predicted": "Predicted_Sentiment"})

    predict_sentiment = make_sentiment_predictor(vectorizer, best_model)

    return {
        "raw_summary": raw_summary,
        "modeling_rows": int(len(model_df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "tfidf_features": int(X_train_tfidf.shape[1]),
        "comparison_df": comparison_df,
        "nb_eval": nb_eval,
        "lr_eval": lr_eval,
        "best_model_name": best_eval["model_name"],
        "total_misclassified": int(len(misclassified_df)),
        "error_examples": error_table.head(5),
        "predict_sentiment": predict_sentiment,
    }


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_dir)
    print("=== Pipeline Execution Summary ===")
    print(f"Raw Dataset Rows: {results['raw_summary']['rows']}")
    print(f"Deduplicated Modeling Rows: {results['modeling_rows']}")
    print(f"Train / Test Split: {results['train_size']} / {results['test_size']}")
    print(f"TF-IDF Features: {results['tfidf_features']}")
    print("\nModel Comparison:")
    print(results["comparison_df"].to_string(index=False))
    print(f"\nBest Performing Model: {results['best_model_name']}")
    print(f"Total Misclassified Test Examples: {results['total_misclassified']}")
