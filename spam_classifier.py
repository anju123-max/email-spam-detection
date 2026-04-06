"""
Email Spam Classifier - Core ML Pipeline
Covers: Data Loading, Preprocessing, Feature Engineering, Training, Evaluation
"""

import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.pipeline import Pipeline

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

warnings.filterwarnings("ignore")

# ─── Download NLTK data ──────────────────────────────────────────────────────
def download_nltk_resources():
    resources = ["stopwords", "wordnet", "punkt", "punkt_tab", "omw-1.4"]
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass

download_nltk_resources()


# ─── 1. Data Loading ─────────────────────────────────────────────────────────
def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the SMS/Email Spam dataset.
    If no filepath given, downloads the UCI SMS Spam Collection automatically.
    """
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath, encoding="latin-1")
    else:
        print("📥 Downloading SMS Spam Collection dataset...")
        url = (
            "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
            "master/data/sms.tsv"
        )
        try:
            df = pd.read_csv(url, sep="\t", header=None, names=["label", "text"])
        except Exception:
            # Fallback: generate a tiny synthetic dataset so the script still runs offline
            print("⚠️  Network unavailable – using built-in sample data.")
            samples = [
                ("ham",  "Hey, are we still on for lunch tomorrow?"),
                ("spam", "WINNER!! You have been selected for a $1000 prize. Call now!"),
                ("ham",  "Can you send me the meeting notes?"),
                ("spam", "Congratulations! You've won a free iPhone. Click here to claim."),
                ("ham",  "I'll be late to the office today."),
                ("spam", "FREE entry in 2 a weekly competition to win FA Cup Final tkts!"),
                ("ham",  "Let's catch up over coffee this week."),
                ("spam", "You have been awarded a SIM card. Call 09061743810 to claim."),
                ("ham",  "Did you finish the report?"),
                ("spam", "URGENT: Your account has been suspended. Verify now to restore."),
            ] * 50
            df = pd.DataFrame(samples, columns=["label", "text"])

    # Normalise column names
    if "v1" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "text"})
    df = df[["label", "text"]].dropna()
    df["label"] = df["label"].str.strip().str.lower()
    return df


# ─── 2. EDA ───────────────────────────────────────────────────────────────────
def explore_data(df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  📊  EXPLORATORY DATA ANALYSIS")
    print("=" * 55)
    print(f"Total samples   : {len(df):,}")
    print(f"Spam emails     : {(df['label']=='spam').sum():,}")
    print(f"Ham  emails     : {(df['label']=='ham').sum():,}")
    print(f"Spam ratio      : {(df['label']=='spam').mean()*100:.1f}%")
    df["text_length"] = df["text"].str.len()
    print(f"\nAvg length (spam): {df[df['label']=='spam']['text_length'].mean():.0f} chars")
    print(f"Avg length (ham) : {df[df['label']=='ham']['text_length'].mean():.0f} chars")


# ─── 3. Text Preprocessing ───────────────────────────────────────────────────
_lemmatizer = WordNetLemmatizer()
try:
    _stop_words = set(stopwords.words("english"))
except Exception:
    _stop_words = set()

def preprocess_text(text: str) -> str:
    """Full NLP preprocessing pipeline."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)   # URLs
    text = re.sub(r"\S+@\S+", " email ", text)         # email addresses
    text = re.sub(r"\b\d+\b", " num ", text)           # numbers
    text = re.sub(r"[^a-z\s]", " ", text)              # special chars
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [_lemmatizer.lemmatize(t) for t in tokens if t not in _stop_words and len(t) > 2]
    return " ".join(tokens)


# ─── 4. Feature Engineering + Model Pipelines ────────────────────────────────
def build_pipelines() -> dict:
    vectorizer = TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    return {
        "Logistic Regression": Pipeline([
            ("tfidf", vectorizer),
            ("clf",   LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")),
        ]),
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf",   MultinomialNB(alpha=0.1)),
        ]),
        "SVM (LinearSVC)": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("clf",   LinearSVC(C=1.0, max_iter=2000)),
        ]),
    }


# ─── 5. Training & Evaluation ────────────────────────────────────────────────
def train_and_evaluate(df: pd.DataFrame) -> dict:
    df["clean_text"] = df["text"].apply(preprocess_text)
    X, y = df["clean_text"], (df["label"] == "spam").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipelines = build_pipelines()
    results = {}

    print("\n" + "=" * 55)
    print("  🤖  MODEL TRAINING & EVALUATION")
    print("=" * 55)

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        results[name] = {
            "pipeline":  pipeline,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "y_test":    y_test,
            "y_pred":    y_pred,
        }

        print(f"\n  ▶  {name}")
        print(f"     Accuracy : {results[name]['accuracy']*100:.2f}%")
        print(f"     Precision: {results[name]['precision']*100:.2f}%")
        print(f"     Recall   : {results[name]['recall']*100:.2f}%")
        print(f"     F1-Score : {results[name]['f1']*100:.2f}%")

    return results, X_test, y_test


# ─── 6. Visualisations ───────────────────────────────────────────────────────
def plot_results(results: dict, save_dir: str = "plots"):
    os.makedirs(save_dir, exist_ok=True)

    # ── Metrics bar chart ──
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    x       = np.arange(len(names))
    width   = 0.2

    fig, ax = plt.subplots(figsize=(11, 5))
    colors  = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
    for i, m in enumerate(metrics):
        vals = [results[n][m] * 100 for n in names]
        bars = ax.bar(x + i * width, vals, width, label=m.capitalize(), color=colors[i])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison – Spam Classifier")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "model_comparison.png"), dpi=150)
    plt.close()
    print(f"\n📈 Saved: {save_dir}/model_comparison.png")

    # ── Confusion matrices ──
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(res["y_test"], res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrices.png"), dpi=150)
    plt.close()
    print(f"📈 Saved: {save_dir}/confusion_matrices.png")


# ─── 7. Save Best Model ──────────────────────────────────────────────────────
def save_best_model(results: dict, path: str = "model/spam_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_pipe = results[best_name]["pipeline"]
    with open(path, "wb") as f:
        pickle.dump(best_pipe, f)
    print(f"\n✅ Best model saved: {best_name}  →  {path}")
    return best_name, best_pipe


# ─── 8. Predict helper ───────────────────────────────────────────────────────
def predict(text: str, model_path: str = "model/spam_model.pkl") -> dict:
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)
    clean = preprocess_text(text)
    label = pipeline.predict([clean])[0]
    try:
        proba = pipeline.predict_proba([clean])[0][1]
    except AttributeError:
        proba = float(label)
    return {
        "label": "spam" if label == 1 else "ham",
        "spam_probability": round(float(proba), 4),
    }


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    explore_data(df)
    results, X_test, y_test = train_and_evaluate(df)
    plot_results(results)
    best_name, _ = save_best_model(results)

    # Quick demo
    print("\n" + "=" * 55)
    print("  🔍  QUICK PREDICTION DEMO")
    print("=" * 55)
    test_emails = [
        "Hey, are we meeting for lunch tomorrow at 1 PM?",
        "WINNER!! Claim your FREE prize now! Call 09876543210",
        "Please review the attached quarterly report.",
        "Congratulations! You've been selected for a cash reward of $5000.",
    ]
    for email in test_emails:
        result = predict(email)
        icon = "🚨" if result["label"] == "spam" else "✅"
        print(f"\n  {icon} [{result['label'].upper():4s}] ({result['spam_probability']*100:.1f}% spam)")
        print(f"     \"{email[:70]}\"")
