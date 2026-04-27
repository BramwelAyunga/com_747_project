"""
05_churn_model.py
Binary churn prediction using Logistic Regression and Random Forest
on RFM log-transformed features.
Churn = 1 if Recency > 90 days, else 0.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.join(os.path.dirname(__file__), "..")
RFM_PATH     = os.path.join(BASE_DIR, "data", "processed", "rfm_clustered.csv")
RES_DIR      = os.path.join(BASE_DIR, "outputs", "results")
FIG_DIR      = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

FEATURES     = ["F_log", "M_log"]
FEATURE_NAMES = ["Frequency", "Monetary"]
RANDOM_STATE = 42
CHURN_THRESHOLD = 90


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load rfm_clustered.csv."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows.\n")
    return df


# ── 2. Define churn label ──────────────────────────────────────────────────────
def add_churn_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add binary churn column: 1 if Recency > 90 days, else 0.
    Prints class distribution and churn rate.
    """
    df["churn"] = (df["Recency"] > CHURN_THRESHOLD).astype(int)
    counts   = df["churn"].value_counts().sort_index()
    churn_rt = df["churn"].mean() * 100
    print("=" * 40)
    print(" CHURN LABEL DISTRIBUTION")
    print("=" * 40)
    print(f"  Active (0) : {counts[0]:>5,}  ({100 - churn_rt:.1f}%)")
    print(f"  Churned(1) : {counts[1]:>5,}  ({churn_rt:.1f}%)")
    print(f"  Churn rate : {churn_rt:.2f}%\n")
    return df


# ── 3. Train / test split ──────────────────────────────────────────────────────
def split_data(df: pd.DataFrame) -> tuple:
    """Stratified 80/20 split on log-transformed RFM features."""
    X = df[FEATURES].values
    y = df["churn"].values
    return train_test_split(X, y, test_size=0.2,
                            stratify=y, random_state=RANDOM_STATE)


# ── 4. Logistic Regression ─────────────────────────────────────────────────────
def fit_logistic(X_train: np.ndarray, X_test: np.ndarray,
                 y_train: np.ndarray) -> tuple:
    """
    Fit Logistic Regression with StandardScaler pre-processing.
    Returns (y_pred, y_proba, scaler, model).
    """
    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_tr_sc, y_train)

    y_pred  = lr.predict(X_te_sc)
    y_proba = lr.predict_proba(X_te_sc)[:, 1]
    return y_pred, y_proba, scaler, lr


# ── 5. Random Forest ───────────────────────────────────────────────────────────
def fit_random_forest(X_train: np.ndarray, X_test: np.ndarray,
                      y_train: np.ndarray) -> tuple:
    """
    Fit Random Forest (no scaling required).
    Returns (y_pred, y_proba, model).
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)

    y_pred  = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]
    return y_pred, y_proba, rf


# ── 6. Metrics ─────────────────────────────────────────────────────────────────
def compute_metrics(y_test: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray) -> dict:
    """Return dict of Accuracy, Precision, Recall, F1, ROC-AUC."""
    return {
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall"   : recall_score(y_test, y_pred),
        "F1"       : f1_score(y_test, y_pred),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
    }


def save_metrics(lr_metrics: dict, rf_metrics: dict, out_path: str) -> None:
    """Save both models' metrics to CSV."""
    rows = []
    for metric in lr_metrics:
        rows.append({
            "Metric" : metric,
            "Logistic Regression": round(lr_metrics[metric], 4),
            "Random Forest"      : round(rf_metrics[metric], 4),
        })
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}")


# ── 7. Confusion matrices ──────────────────────────────────────────────────────
def plot_confusion_matrices(y_test: np.ndarray,
                            lr_pred: np.ndarray, rf_pred: np.ndarray,
                            out_path: str) -> None:
    """Save side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y_pred, title in zip(
        axes,
        [lr_pred, rf_pred],
        ["Logistic Regression", "Random Forest"]
    ):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Active", "Churned"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(title, fontsize=12)

    plt.suptitle("Confusion Matrices", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 8. ROC curves ─────────────────────────────────────────────────────────────
def plot_roc_curves(y_test: np.ndarray,
                    lr_proba: np.ndarray, lr_auc: float,
                    rf_proba: np.ndarray, rf_auc: float,
                    out_path: str) -> None:
    """Save both models' ROC curves on the same axes."""
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_proba)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(lr_fpr, lr_tpr, color="steelblue", linewidth=2,
            label=f"Logistic Regression  (AUC = {lr_auc:.4f})")
    ax.plot(rf_fpr, rf_tpr, color="seagreen",  linewidth=2,
            label=f"Random Forest        (AUC = {rf_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random baseline")
    ax.set_title("ROC Curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 9. Feature importance ──────────────────────────────────────────────────────
def plot_feature_importance(rf_model: RandomForestClassifier,
                            out_path: str) -> None:
    """Save Random Forest feature importance bar chart with human-readable labels."""
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    sorted_names = [FEATURE_NAMES[i] for i in indices]
    sorted_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(sorted_names, sorted_vals,
                  color=["steelblue", "seagreen", "mediumpurple"])
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in sorted_vals],
                 padding=3, fontsize=9)
    ax.set_title("Random Forest Feature Importance")
    ax.set_ylabel("Importance")
    ax.set_ylim(0, sorted_vals.max() * 1.15)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 10. Comparison table ───────────────────────────────────────────────────────
def print_comparison(lr_metrics: dict, rf_metrics: dict) -> None:
    """Print a formatted side-by-side metric comparison table."""
    print("\n" + "=" * 55)
    print(f"  {'Metric':<12} {'Logistic Regression':>20} {'Random Forest':>15}")
    print("-" * 55)
    for metric in lr_metrics:
        print(f"  {metric:<12} {lr_metrics[metric]:>20.4f} {rf_metrics[metric]:>15.4f}")
    print("=" * 55 + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    df = load_data(RFM_PATH)

    # 2. Churn label
    df = add_churn_label(df)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    # 4. Logistic Regression
    print("Fitting Logistic Regression...")
    lr_pred, lr_proba, _, lr_model = fit_logistic(X_train, X_test, y_train)
    lr_metrics = compute_metrics(y_test, lr_pred, lr_proba)

    # 5. Random Forest
    print("Fitting Random Forest...")
    rf_pred, rf_proba, rf_model = fit_random_forest(X_train, X_test, y_train)
    rf_metrics = compute_metrics(y_test, rf_pred, rf_proba)

    # 6. Save metrics CSV
    print("\nSaving metrics...")
    save_metrics(lr_metrics, rf_metrics,
                 os.path.join(RES_DIR, "model_metrics.csv"))

    # 7. Confusion matrices
    print("Saving confusion matrices...")
    plot_confusion_matrices(y_test, lr_pred, rf_pred,
                            os.path.join(FIG_DIR, "confusion_matrices.png"))

    # 8. ROC curves
    print("Saving ROC curves...")
    plot_roc_curves(y_test, lr_proba, lr_metrics["ROC-AUC"],
                    rf_proba, rf_metrics["ROC-AUC"],
                    os.path.join(FIG_DIR, "roc_curves.png"))

    # 9. Feature importance
    print("Saving feature importance...")
    plot_feature_importance(rf_model,
                            os.path.join(FIG_DIR, "feature_importance.png"))

    # 10. Comparison
    print_comparison(lr_metrics, rf_metrics)

    print("Done.")
