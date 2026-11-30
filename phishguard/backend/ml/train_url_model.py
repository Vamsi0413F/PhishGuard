"""
PhishGuard URL Phishing Detection — Model Training Script

Dataset: PhiUSIIL Phishing URL (Website), UCI ML Repository ID 967
Paper:   Prasad & Chandra, "PhiUSIIL: A diverse security profile empowered
         phishing URL detection framework based on similarity index and
         incremental learning", Computers & Security, 2023.
         DOI: 10.1016/j.cose.2023.103545

Label mapping (verified from the original publication and UCI metadata):
    0 → Phishing
    1 → Legitimate

Selected features (19 URL-string-only features):
    URLLength, DomainLength, IsDomainIP, TLD, TLDLength, NoOfSubDomain,
    HasObfuscation, NoOfObfuscatedChar, ObfuscationRatio, NoOfLettersInURL,
    LetterRatioInURL, NoOfDegitsInURL, DegitRatioInURL, NoOfEqualsInURL,
    NoOfQMarkInURL, NoOfAmpersandInURL, NoOfOtherSpecialCharsInURL,
    SpacialCharRatioInURL, IsHTTPS

These features are all extractable from the URL string alone without
visiting the target website, making them suitable for real-time inference
in PhishGuard's URL agent.

Usage:
    cd phishguard/backend
    python -m ml.train_url_model          # uses cached dataset if available
    python -m ml.train_url_model --fetch  # re-download dataset from UCI
"""

import argparse
import json
import os
import sys
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
MODEL_DIR = SCRIPT_DIR / "models"
REPORT_DIR = SCRIPT_DIR / "reports"

DATASET_CSV = DATA_DIR / "phiusiil_dataset.csv"
METADATA_JSON = DATA_DIR / "dataset_metadata.json"

RANDOM_SEED = 42

# The 19 URL-string-only features (column names match PhiUSIIL exactly).
SELECTED_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

NUMERIC_FEATURES = [f for f in SELECTED_FEATURES if f != "TLD"]
CATEGORICAL_FEATURES = ["TLD"]

# Column used to group by domain for split (if present).
DOMAIN_COL = "Domain"


# ---------------------------------------------------------------------------
# Step 1: Fetch / Load dataset
# ---------------------------------------------------------------------------
def fetch_and_save_dataset(force: bool = False) -> pd.DataFrame:
    """Fetch PhiUSIIL from UCI and cache a local CSV copy."""
    if DATASET_CSV.exists() and not force:
        print(f"Loading cached dataset from {DATASET_CSV}")
        df = pd.read_csv(DATASET_CSV, low_memory=False)
        return df

    print("Fetching PhiUSIIL dataset from UCI (id=967)...")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=967)

    features = ds.data.features.copy()
    targets = ds.data.targets.copy()
    df = pd.concat([features, targets], axis=1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_CSV, index=False)
    print(f"Saved {len(df)} rows to {DATASET_CSV}")

    # Save metadata
    meta = {
        "dataset_name": "PhiUSIIL Phishing URL (Website)",
        "uci_id": 967,
        "source_paper": "Prasad & Chandra, Computers & Security, 2023, DOI:10.1016/j.cose.2023.103545",
        "retrieval_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_records": len(df),
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "feature_count": len(ds.data.features.columns),
        "selected_features": SELECTED_FEATURES,
        "feature_justification": "All 19 features are extractable from the URL string alone without visiting the website.",
        "class_distribution": df["label"].value_counts().to_dict(),
    }
    with open(METADATA_JSON, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Saved metadata to {METADATA_JSON}")

    return df


# ---------------------------------------------------------------------------
# Step 2: Data validation
# ---------------------------------------------------------------------------
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check duplicates, class balance, missing values, potential leakage."""
    print("\n=== Data Validation ===")
    print(f"Total records: {len(df)}")

    # Check for required columns
    missing_cols = [c for c in ["URL", "label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Recompute the 19 URL features using ml.url_features.extract_url_features
    # so training and inference use the exact same feature extraction logic.
    print("Extracting URL features via ml.url_features.extract_url_features...")
    from ml.url_features import extract_url_features
    extracted_df = pd.DataFrame([extract_url_features(u) for u in df["URL"].fillna("")])
    for col in SELECTED_FEATURES:
        df[col] = extracted_df[col].values

    # Class distribution
    class_dist = df["label"].value_counts()
    print(f"Class distribution:\n{class_dist}")
    print(f"Class ratio (legitimate/phishing): {class_dist.get(1, 0) / max(class_dist.get(0, 1), 1):.2f}")

    # Duplicates (on selected features + label)
    dup_count = df[SELECTED_FEATURES + ["label"]].duplicated().sum()
    print(f"Duplicate rows (on selected features + label): {dup_count}")

    # Missing values in selected features
    missing = df[SELECTED_FEATURES].isnull().sum()
    has_missing = missing[missing > 0]
    if len(has_missing) > 0:
        print(f"Features with missing values:\n{has_missing}")
    else:
        print("No missing values in selected features.")

    # Check for potential leakage: TLD should not perfectly predict label
    if "TLD" in df.columns:
        tld_label_nunique = df.groupby("TLD")["label"].nunique()
        pct_single = (tld_label_nunique == 1).mean() * 100
        print(f"TLDs appearing in only one class: {pct_single:.1f}%")

    return df


# ---------------------------------------------------------------------------
# Step 3: Domain-grouped split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """
    Split into train/test sets.

    Attempts a domain-grouped split first so that URLs from the same domain
    do not leak between train and test. Falls back to stratified random
    split if domain grouping is not feasible (e.g., most domains appear only
    once, or one split ends up with only one class).
    """
    X = df[SELECTED_FEATURES].copy()
    y = df["label"].values

    split_method = "stratified"

    # Try domain-grouped split if Domain column exists
    if DOMAIN_COL in df.columns:
        groups = df[DOMAIN_COL].fillna("unknown")
        unique_domains = groups.nunique()
        print(f"\nUnique domains for grouping: {unique_domains}")

        try:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
            train_idx, test_idx = next(gss.split(X, y, groups=groups))

            y_train_check = y[train_idx]
            y_test_check = y[test_idx]

            # Verify both classes present in both splits
            if len(np.unique(y_train_check)) >= 2 and len(np.unique(y_test_check)) >= 2:
                split_method = "domain_grouped"
                print(f"Using domain-grouped split.")
                print(f"  Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")
                print(f"  Train class distribution: {dict(zip(*np.unique(y_train_check, return_counts=True)))}")
                print(f"  Test class distribution:  {dict(zip(*np.unique(y_test_check, return_counts=True)))}")
                return X.iloc[train_idx], X.iloc[test_idx], y_train_check, y_test_check, split_method
            else:
                print("Domain-grouped split produced a single-class split; falling back.")
        except Exception as e:
            print(f"Domain-grouped split failed ({e}); falling back to stratified.")

    # Fallback: stratified split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
    train_idx, test_idx = next(sss.split(X, y))
    print(f"Using stratified split.")
    print(f"  Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")

    return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx], split_method


# ---------------------------------------------------------------------------
# Step 4: Preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocessor():
    """
    Build a ColumnTransformer that:
    - Passes numeric features through (they are already numeric).
    - Ordinal-encodes the TLD feature (handles unknown TLDs at inference).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


# ---------------------------------------------------------------------------
# Step 5: Model training & evaluation
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Evaluate a trained model and return a metrics dictionary."""
    y_pred = model.predict(X_test)

    # For AUC, get probability estimates
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = None

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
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

    return metrics


def print_metrics(metrics: dict):
    """Pretty-print evaluation metrics."""
    print(f"\n--- {metrics['model']} ---")
    print(f"  Accuracy:            {metrics['accuracy']:.4f}")
    print(f"  Precision:           {metrics['precision']:.4f}")
    print(f"  Recall:              {metrics['recall']:.4f}")
    print(f"  F1 Score:            {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:             {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "  ROC-AUC:             N/A")
    print(f"  False Positive Rate: {metrics['false_positive_rate']:.4f}")
    print(f"  False Negative Rate: {metrics['false_negative_rate']:.4f}")
    cm = metrics["confusion_matrix"]
    print(f"  Confusion Matrix:    TN={cm['true_negative']}  FP={cm['false_positive']}")
    print(f"                       FN={cm['false_negative']}  TP={cm['true_positive']}")


def train_models(X_train, X_test, y_train, y_test):
    """Train XGBoost and LightGBM, evaluate both, return results."""
    preprocessor = build_preprocessor()

    # Compute class weight ratio for imbalanced data
    n_phishing = (y_train == 0).sum()
    n_legit = (y_train == 1).sum()
    scale_pos_weight = n_phishing / max(n_legit, 1)
    # For XGBoost/LightGBM, positive class = 1 (legitimate), so we
    # invert: if more legitimate samples, scale down.
    # Actually: scale_pos_weight = n_negative / n_positive
    # In our case label 1 = legitimate (positive), label 0 = phishing (negative)
    scale_pos_weight_xgb = n_phishing / max(n_legit, 1)

    models = {}
    all_metrics = {}

    # --- XGBoost ---
    print("\nTraining XGBoost...")
    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight_xgb,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            n_jobs=-1,
            enable_categorical=False,
        )),
    ])
    xgb_pipeline.fit(X_train, y_train)
    models["xgboost"] = xgb_pipeline
    all_metrics["xgboost"] = evaluate_model(xgb_pipeline, X_test, y_test, "XGBoost")
    print_metrics(all_metrics["xgboost"])

    # --- LightGBM ---
    print("\nTraining LightGBM...")
    lgbm_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LGBMClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight_xgb,
            random_state=RANDOM_SEED,
            verbose=-1,
            n_jobs=-1,
        )),
    ])
    lgbm_pipeline.fit(X_train, y_train)
    models["lightgbm"] = lgbm_pipeline
    all_metrics["lightgbm"] = evaluate_model(lgbm_pipeline, X_test, y_test, "LightGBM")
    print_metrics(all_metrics["lightgbm"])

    return models, all_metrics


# ---------------------------------------------------------------------------
# Step 6: Feature importance (permutation + native)
# ---------------------------------------------------------------------------
def compute_feature_importance(models, X_test, y_test):
    """Compute feature importance using permutation and native methods."""
    from sklearn.inspection import permutation_importance

    importance_results = {}

    for name, pipeline in models.items():
        print(f"\nComputing feature importance for {name}...")

        # Permutation importance on the full pipeline
        perm_result = permutation_importance(
            pipeline, X_test, y_test,
            n_repeats=10,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            scoring="f1",
        )

        # Map to feature names.
        # The preprocessor re-orders: numeric features first, then categorical.
        feature_order = NUMERIC_FEATURES + CATEGORICAL_FEATURES

        perm_importance = {
            feat: {
                "mean": float(perm_result.importances_mean[i]),
                "std": float(perm_result.importances_std[i]),
            }
            for i, feat in enumerate(feature_order)
            if i < len(perm_result.importances_mean)
        }

        # Native feature importance from the tree model
        classifier = pipeline.named_steps["classifier"]
        native_importance = {}
        try:
            fi = classifier.feature_importances_
            for i, feat in enumerate(feature_order):
                if i < len(fi):
                    native_importance[feat] = float(fi[i])
        except Exception:
            pass

        importance_results[name] = {
            "permutation_importance": perm_importance,
            "native_feature_importance": native_importance,
        }

        # Print top features
        sorted_perm = sorted(perm_importance.items(), key=lambda x: x[1]["mean"], reverse=True)
        print(f"  Top features (permutation importance, F1 scoring):")
        for feat, vals in sorted_perm[:10]:
            print(f"    {feat:30s}  mean={vals['mean']:.4f}  std={vals['std']:.4f}")

    return importance_results


# ---------------------------------------------------------------------------
# Step 7: Select best model and save
# ---------------------------------------------------------------------------
def select_and_save(models, all_metrics, importance_results, split_method):
    """Pick the best model (by F1), save it and all reports."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Select best by F1 score (balances precision and recall)
    best_name = max(all_metrics, key=lambda k: all_metrics[k]["f1_score"])
    best_pipeline = models[best_name]
    best_metrics = all_metrics[best_name]

    print(f"\n=== Best Model: {best_name} (F1={best_metrics['f1_score']:.4f}) ===")

    # Save the best model pipeline
    model_path = MODEL_DIR / "url_phishing_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"Saved model pipeline to {model_path}")

    # Save model metadata (for the inference module)
    model_meta = {
        "model_name": best_name,
        "features": SELECTED_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "label_mapping": {"0": "phishing", "1": "legitimate"},
        "training_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split_method": split_method,
        "random_seed": RANDOM_SEED,
        "best_f1": best_metrics["f1_score"],
        "best_roc_auc": best_metrics["roc_auc"],
    }
    model_meta_path = MODEL_DIR / "model_metadata.json"
    with open(model_meta_path, "w") as f:
        json.dump(model_meta, f, indent=2)
    print(f"Saved model metadata to {model_meta_path}")

    # Save evaluation report (all models)
    eval_report = {
        "evaluation_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split_method": split_method,
        "random_seed": RANDOM_SEED,
        "best_model": best_name,
        "models": all_metrics,
    }
    eval_path = REPORT_DIR / "evaluation_report.json"
    with open(eval_path, "w") as f:
        json.dump(eval_report, f, indent=2, default=str)
    print(f"Saved evaluation report to {eval_path}")

    # Save feature importance
    importance_path = REPORT_DIR / "feature_importance.json"
    with open(importance_path, "w") as f:
        json.dump(importance_results, f, indent=2)
    print(f"Saved feature importance to {importance_path}")

    # Save a human-readable summary
    summary_lines = [
        "PhishGuard URL ML Model — Evaluation Summary",
        "=" * 50,
        f"Date: {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        f"Dataset: PhiUSIIL (UCI id=967), DOI:10.1016/j.cose.2023.103545",
        f"Label mapping: 0=phishing, 1=legitimate",
        f"Selected features: {len(SELECTED_FEATURES)} URL-string-only features",
        f"Split method: {split_method}",
        f"Random seed: {RANDOM_SEED}",
        "",
    ]
    for name, metrics in all_metrics.items():
        summary_lines.append(f"--- {name} ---")
        summary_lines.append(f"  Accuracy:   {metrics['accuracy']:.4f}")
        summary_lines.append(f"  Precision:  {metrics['precision']:.4f}")
        summary_lines.append(f"  Recall:     {metrics['recall']:.4f}")
        summary_lines.append(f"  F1 Score:   {metrics['f1_score']:.4f}")
        summary_lines.append(f"  ROC-AUC:    {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "  ROC-AUC:    N/A")
        summary_lines.append(f"  FPR:        {metrics['false_positive_rate']:.4f}")
        summary_lines.append(f"  FNR:        {metrics['false_negative_rate']:.4f}")
        cm = metrics["confusion_matrix"]
        summary_lines.append(f"  Confusion:  TN={cm['true_negative']}  FP={cm['false_positive']}")
        summary_lines.append(f"              FN={cm['false_negative']}  TP={cm['true_positive']}")
        summary_lines.append("")

    summary_lines.append(f"Best model: {best_name} (selected by F1 score)")
    summary_lines.append("")

    # Feature importance for best model
    if best_name in importance_results:
        summary_lines.append("Feature importance (permutation, F1 scoring):")
        perm = importance_results[best_name]["permutation_importance"]
        sorted_perm = sorted(perm.items(), key=lambda x: x[1]["mean"], reverse=True)
        for feat, vals in sorted_perm:
            summary_lines.append(f"  {feat:30s}  mean={vals['mean']:.4f}  std={vals['std']:.4f}")
        summary_lines.append("")
        summary_lines.append("How to use feature importance for user explanations:")
        summary_lines.append("  When PhishGuard flags a URL, the top features from this list")
        summary_lines.append("  indicate *which URL characteristics* contributed most to the")
        summary_lines.append("  classification. For example, if URLLength and IsDomainIP rank")
        summary_lines.append("  highly, the system can tell the user: 'This URL is unusually")
        summary_lines.append("  long and uses a raw IP address instead of a domain name.'")

    summary_path = REPORT_DIR / "evaluation_summary.txt"
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"Saved summary to {summary_path}")

    return best_name, best_pipeline


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train PhishGuard URL phishing detection models")
    parser.add_argument("--fetch", action="store_true", help="Force re-download of the dataset")
    args = parser.parse_args()

    # Step 1: Fetch/load dataset
    df = fetch_and_save_dataset(force=args.fetch)

    # Step 2: Validate
    df = validate_data(df)

    # Step 3: Split
    X_train, X_test, y_train, y_test, split_method = split_data(df)

    # Step 4 & 5: Train and evaluate models
    models, all_metrics = train_models(X_train, X_test, y_train, y_test)

    # Step 6: Feature importance
    importance_results = compute_feature_importance(models, X_test, y_test)

    # Step 7: Select best and save
    best_name, best_pipeline = select_and_save(models, all_metrics, importance_results, split_method)

    print(f"\n✓ Training complete. Best model: {best_name}")
    print(f"  Model saved to: {MODEL_DIR / 'url_phishing_model.joblib'}")


if __name__ == "__main__":
    main()
