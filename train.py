"""
train.py — Train the fake news classifier on the ISOT dataset.
Run this ONCE before launching the app:  python train.py

Downloads nothing automatically — you need to place the CSVs first.
See README.md → "Getting the Dataset" for the free download link.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# ── Paths ──────────────────────────────────────────────────────────────────────
REAL_CSV  = os.path.join("data", "True.csv")
FAKE_CSV  = os.path.join("data", "Fake.csv")
MODEL_OUT = "model.pkl"

# ── 1. Check dataset exists ────────────────────────────────────────────────────
def check_data():
    missing = [p for p in [REAL_CSV, FAKE_CSV] if not os.path.exists(p)]
    if missing:
        print("\n❌  Dataset files not found:")
        for m in missing:
            print(f"    {m}")
        print("\n👉  Please follow the instructions in README.md")
        print("    → 'Getting the Dataset' section")
        print("    Download from: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        sys.exit(1)

# ── 2. Load + label ────────────────────────────────────────────────────────────
def load_data():
    print("📂  Loading dataset...")
    real = pd.read_csv(REAL_CSV)
    fake = pd.read_csv(FAKE_CSV)

    real["label"] = 1   # 1 = Real
    fake["label"] = 0   # 0 = Fake

    df = pd.concat([real, fake], ignore_index=True)

    # Combine title + text for richer signal
    df["content"] = (
        df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
        + " "
        + df.get("text", pd.Series([""] * len(df))).fillna("").astype(str)
    )
    df = df[df["content"].str.strip().str.len() > 20].reset_index(drop=True)

    print(f"    Real articles : {(df['label']==1).sum():,}")
    print(f"    Fake articles : {(df['label']==0).sum():,}")
    print(f"    Total         : {len(df):,}")
    return df

# ── 3. Build & train pipeline ─────────────────────────────────────────────────
def train(df):
    X = df["content"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n🏋️  Training model (TF-IDF + Logistic Regression)...")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=100_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n✅  Accuracy: {acc*100:.2f}%")
    print("\n📊  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    cm = confusion_matrix(y_test, y_pred)
    print("📉  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"         Fake   Real")
    print(f"  Fake   {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"  Real   {cm[1][0]:5d}  {cm[1][1]:5d}")

    return pipeline, acc

# ── 4. Save model ─────────────────────────────────────────────────────────────
def save_model(pipeline, acc):
    with open(MODEL_OUT, "wb") as f:
        pickle.dump({"pipeline": pipeline, "accuracy": acc}, f)
    size_mb = os.path.getsize(MODEL_OUT) / 1_000_000
    print(f"\n💾  Model saved → {MODEL_OUT}  ({size_mb:.1f} MB)")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    check_data()
    df       = load_data()
    pipeline, acc = train(df)
    save_model(pipeline, acc)
    print("\n🚀  Done! Now run:  streamlit run app.py")
