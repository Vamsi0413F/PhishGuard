"""
PhishGuard Message, SMS & Email Phishing Detection — Training Script

Datasets:
1. UCI SMS Spam Collection (Almeida & Hidalgo, 2011)
   Source: https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
   Labels: ham -> 0 (legitimate), spam -> 1 (phishing/spam)
2. Phishing Email Dataset (zefang-liu/phishing-email-dataset)
   Source: https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
   Labels: 'Safe Email' -> 0 (legitimate), 'Phishing Email' -> 1 (phishing)

Label Harmonization:
   0 = Legitimate / Ham
   1 = Phishing / Spam

Deduplication is performed on normalized text before the stratified train/test
split to prevent data leakage.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
MODEL_DIR = SCRIPT_DIR / "models"
REPORT_DIR = SCRIPT_DIR / "reports"

SMS_CSV = DATA_DIR / "uci_sms_spam.csv"
EMAIL_CSV = DATA_DIR / "phishing_email_raw.csv"
RANDOM_SEED = 42


def load_combined_dataset() -> pd.DataFrame:
    """Load, harmonize, and deduplicate SMS and Email datasets."""
    if not SMS_CSV.exists() or not EMAIL_CSV.exists():
        raise FileNotFoundError(
            f"Required datasets not found in {DATA_DIR}. "
            "Expected uci_sms_spam.csv and phishing_email_raw.csv."
        )

    sms_df = pd.read_csv(SMS_CSV)
    sms_clean = pd.DataFrame({
        "text": sms_df["text"].astype(str),
        "label": sms_df["label"].astype(int),
        "source": "uci_sms_spam",
    })

    email_df = pd.read_csv(EMAIL_CSV)
    email_df = email_df.dropna(subset=["Email Text", "Email Type"])
    email_clean = pd.DataFrame({
        "text": email_df["Email Text"].astype(str),
        "label": (email_df["Email Type"] == "Phishing Email").astype(int),
        "source": "hf_phishing_email",
    })

    combined = pd.concat([sms_clean, email_clean], ignore_index=True)
    combined["text_norm"] = combined["text"].str.strip()
    combined = combined[combined["text_norm"].str.len() > 0].copy()

    before_dedup = len(combined)
    # Drop exact duplicates (keeping first) to prevent train/test leakage
    combined = combined.drop_duplicates(subset=["text_norm"]).reset_index(drop=True)
    print(f"Combined records: {before_dedup} -> after deduplication: {len(combined)}")
    print("Label distribution (0=legit, 1=phishing/spam):")
    print(combined["label"].value_counts().to_dict())
    print("By source:")
    print(combined.groupby(["source", "label"]).size().to_dict())

    return combined


def evaluate_model(pipeline, X_test, y_test, model_name: str) -> dict:
    """Compute classification metrics on the test set."""
    y_pred = pipeline.predict(X_test)
    try:
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_proba))
    except Exception:
        roc_auc = None

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }


def main():
    df = load_combined_dataset()

    # Stratify by (source, label) so both SMS and Email proportions are preserved
    strat_key = df["source"] + "_" + df["label"].astype(str)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, test_idx = next(sss.split(df, strat_key))

    X_train = df.iloc[train_idx]["text_norm"].values
    y_train = df.iloc[train_idx]["label"].values
    X_test = df.iloc[test_idx]["text_norm"].values
    y_test = df.iloc[test_idx]["label"].values
    test_sources = df.iloc[test_idx]["source"].values

    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    candidates = {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=40000,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("clf", LogisticRegression(
                C=2.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )),
        ]),
        "calibrated_linear_svc": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=40000,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_SEED),
                cv=3,
                method="sigmoid",
            )),
        ]),
        "complement_nb": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=40000,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
    }

    trained = {}
    all_metrics = {}

    for name, pipe in candidates.items():
        print(f"\nTraining {name}...")
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test, name)

        # Also evaluate per-source (SMS vs Email)
        per_source = {}
        for src in ("uci_sms_spam", "hf_phishing_email"):
            mask = test_sources == src
            if mask.any():
                per_source[src] = evaluate_model(pipe, X_test[mask], y_test[mask], f"{name}_{src}")
        metrics["per_source"] = per_source

        trained[name] = pipe
        all_metrics[name] = metrics
        print(
            f"  Acc={metrics['accuracy']:.4f}  Prec={metrics['precision']:.4f}  "
            f"Rec={metrics['recall']:.4f}  F1={metrics['f1_score']:.4f}  "
            f"AUC={metrics['roc_auc']:.4f}  FPR={metrics['false_positive_rate']:.4f}  "
            f"FNR={metrics['false_negative_rate']:.4f}"
        )

    best_name = max(all_metrics, key=lambda k: all_metrics[k]["f1_score"])
    best_pipe = trained[best_name]
    best_metrics = all_metrics[best_name]
    print(f"\n=== Best Message Model: {best_name} (F1={best_metrics['f1_score']:.4f}) ===")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "message_phishing_model.joblib"
    joblib.dump(best_pipe, model_path)
    print(f"Saved model to {model_path}")

    meta = {
        "model_name": best_name,
        "datasets": [
            {
                "name": "UCI SMS Spam Collection",
                "url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
                "label_mapping": {"ham": 0, "spam": 1},
            },
            {
                "name": "Phishing Email Dataset (zefang-liu/phishing-email-dataset)",
                "url": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset",
                "label_mapping": {"Safe Email": 0, "Phishing Email": 1},
            },
        ],
        "total_deduplicated_records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "random_seed": RANDOM_SEED,
        "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "best_f1": best_metrics["f1_score"],
        "best_roc_auc": best_metrics["roc_auc"],
    }
    with open(MODEL_DIR / "message_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    report = {
        "evaluation_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "best_model": best_name,
        "models": all_metrics,
    }
    with open(REPORT_DIR / "message_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary_lines = [
        "PhishGuard Message/Email ML Model — Evaluation Summary",
        "=" * 55,
        f"Date: {meta['training_date']}",
        f"Total deduplicated records: {len(df)} (Train: {len(X_train)}, Test: {len(X_test)})",
        f"Label mapping: 0=legitimate/ham, 1=phishing/spam",
        "",
    ]
    for name, m in all_metrics.items():
        cm = m["confusion_matrix"]
        summary_lines.extend([
            f"--- {name} ---",
            f"  Accuracy:   {m['accuracy']:.4f}",
            f"  Precision:  {m['precision']:.4f}",
            f"  Recall:     {m['recall']:.4f}",
            f"  F1 Score:   {m['f1_score']:.4f}",
            f"  ROC-AUC:    {m['roc_auc']:.4f}" if m["roc_auc"] is not None else "  ROC-AUC:    N/A",
            f"  FPR:        {m['false_positive_rate']:.4f}",
            f"  FNR:        {m['false_negative_rate']:.4f}",
            f"  Confusion:  TN={cm['true_negative']} FP={cm['false_positive']} FN={cm['false_negative']} TP={cm['true_positive']}",
            "",
        ])
    summary_lines.append(f"Best model: {best_name} (F1={best_metrics['f1_score']:.4f})")
    with open(REPORT_DIR / "message_evaluation_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("Training and evaluation complete.")


if __name__ == "__main__":
    main()
