"""
Evaluation and Metrics Computation Module for Flight Delay Prediction.

Calculates:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrices (Raw and Normalized)
- ROC and Precision-Recall Curves
- Feature Importance (Random Forest Impurity & Logistic Regression Weights)
- Exports metrics to JSON and figures to disk
"""
import json
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

from src.config import (
    MODELS_DIR,
    FIGURES_DIR,
)


def evaluate_single_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_name: str,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics for a single model.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred).tolist()
    clf_rep = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "classification_report": clf_rep,
    }
    return metrics


def plot_confusion_matrices(
    metrics_dict: Dict[str, Dict[str, Any]],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Generate and save confusion matrix plots for each model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_key, metrics in metrics_dict.items():
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["On-Time (0)", "Delayed (1)"],
            yticklabels=["On-Time (0)", "Delayed (1)"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix - {metrics['model_name']}", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        plt.tight_layout()
        save_path = output_dir / f"confusion_matrix_{model_key}.png"
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Evaluation] Saved confusion matrix -> {save_path}")


def plot_roc_curves(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot overlaid ROC curves for all models."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {
        "logistic_regression": "#2b5c8f",
        "random_forest": "#2e7d32",
        "xgboost": "#d97706",
        "lightgbm": "#9333ea",
    }
    names = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost Classifier",
        "lightgbm": "LightGBM Classifier",
    }

    for key, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(
            fpr,
            tpr,
            label=f"{names.get(key, key)} (AUC = {auc:.3f})",
            color=colors.get(key, None),
            linewidth=2.2,
        )

    ax.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.500)", alpha=0.7)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    save_path = output_dir / "roc_curves.png"
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[Evaluation] Saved ROC curves -> {save_path}")


def plot_precision_recall_curves(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot overlaid Precision-Recall curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {
        "logistic_regression": "#2b5c8f",
        "random_forest": "#2e7d32",
        "xgboost": "#d97706",
        "lightgbm": "#9333ea",
    }
    names = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost Classifier",
        "lightgbm": "LightGBM Classifier",
    }

    for key, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(
            rec,
            prec,
            label=f"{names.get(key, key)} (Avg Prec = {ap:.3f})",
            color=colors.get(key, None),
            linewidth=2.2,
        )

    baseline = np.mean(y_test)
    ax.axhline(baseline, color="gray", linestyle="--", label=f"Baseline Prevalance ({baseline:.2f})")
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    save_path = output_dir / "precision_recall_curves.png"
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[Evaluation] Saved Precision-Recall curves -> {save_path}")


def plot_feature_importances(
    rf_model: Any,
    feature_names: List[str],
    top_n: int = 15,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot top N feature importances from the Random Forest model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    importances = rf_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:top_n]

    top_features = [feature_names[i] for i in sorted_idx]
    top_scores = importances[sorted_idx]

    # Clean display names
    clean_names = [
        f.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        for f in top_features
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(len(clean_names))
    ax.barh(y_pos, top_scores[::-1], color="#1976d2", align="center", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_names[::-1], fontsize=10)
    ax.set_xlabel("Gini Feature Importance (MDI)", fontsize=11)
    ax.set_title(f"Top {top_n} Predictors of Flight Delays (Random Forest)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()

    save_path = output_dir / "feature_importance_random_forest.png"
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[Evaluation] Saved feature importances -> {save_path}")


def evaluate_and_report_all(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    save_json: bool = True,
) -> Dict[str, Any]:
    """
    Run complete evaluation pipeline, save metrics to JSON, and generate diagnostic plots.
    """
    all_metrics = {}
    display_names = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest Classifier",
        "xgboost": "XGBoost Classifier",
        "lightgbm": "LightGBM Classifier",
    }

    for key, model in models.items():
        name = display_names.get(key, key)
        all_metrics[key] = evaluate_single_model(model, X_test, y_test, name)

    # Generate plots
    plot_confusion_matrices(all_metrics)
    plot_roc_curves(models, X_test, y_test)
    plot_precision_recall_curves(models, X_test, y_test)
    
    if "random_forest" in models:
        plot_feature_importances(models["random_forest"], list(X_test.columns))

    if save_json:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_file = MODELS_DIR / "model_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(all_metrics, f, indent=4)
        print(f"[Evaluation] Metrics successfully exported to {metrics_file}")

    return all_metrics
