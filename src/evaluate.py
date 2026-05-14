"""
evaluate.py
All evaluation metrics, confusion matrix plotting, ROC/PR curve plotting,
and summary table generation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
STYLE = "seaborn-v0_8-whitegrid"


def compute_metrics(y_true, y_pred, y_prob, model_name: str = "") -> dict:
    return {
        'model':           model_name,
        'precision':       round(precision_score(y_true, y_pred, zero_division=0), 4),
        'recall':          round(recall_score(y_true, y_pred, zero_division=0), 4),
        'f1':              round(f1_score(y_true, y_pred, zero_division=0), 4),
        'roc_auc':         round(roc_auc_score(y_true, y_prob), 4),
        'avg_precision':   round(average_precision_score(y_true, y_prob), 4),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
    }


def evaluate_all_models(fitted_models: dict, X_test, y_test):
    rows = []
    cm_dict = {}
    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob, model_name=name)
        cm_dict[name] = metrics.pop('confusion_matrix')
        rows.append(metrics)
    df = pd.DataFrame(rows).sort_values('avg_precision', ascending=False).reset_index(drop=True)
    return df, cm_dict


def plot_confusion_matrices(cm_dict: dict, save_path=None) -> None:
    if save_path is None:
        save_path = OUTPUTS_DIR / "confusion_matrices.png"
    save_path = Path(save_path)

    plt.style.use(STYLE)
    n = len(cm_dict)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5 * rows))
    axes = axes.flatten()

    for idx, (name, cm) in enumerate(cm_dict.items()):
        total = cm.sum()
        annot = np.array([
            [f"{cm[i,j]}\n({cm[i,j]/total*100:.2f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            cm, annot=annot, fmt='', cmap='Blues',
            xticklabels=['Predicted\nLegitimate', 'Predicted\nFraud'],
            yticklabels=['Actual\nLegitimate', 'Actual\nFraud'],
            ax=axes[idx], cbar=False
        )
        axes[idx].set_title(name, fontsize=13, fontweight='bold')

    for idx in range(len(cm_dict), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_roc_curves(fitted_models: dict, X_test, y_test, save_path=None) -> None:
    if save_path is None:
        save_path = OUTPUTS_DIR / "roc_curves.png"
    save_path = Path(save_path)

    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab10.colors

    for idx, (name, model) in enumerate(fitted_models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=colors[idx], lw=2, label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_precision_recall_curves(fitted_models: dict, X_test, y_test, save_path=None) -> None:
    if save_path is None:
        save_path = OUTPUTS_DIR / "pr_curves.png"
    save_path = Path(save_path)

    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(8, 6))
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='k', linestyle='--', lw=1,
               label=f'No Skill (baseline = {baseline:.4f})')

    colors = plt.cm.tab10.colors
    for idx, (name, model) in enumerate(fitted_models.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, color=colors[idx], lw=2,
                label=f"{name} (AP = {ap:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def plot_feature_importance(model, feature_names: list, model_name: str,
                            top_n: int = 20, save_path=None) -> None:
    if save_path is None:
        save_path = OUTPUTS_DIR / f"feature_importance_{model_name.replace(' ', '_').lower()}.png"
    save_path = Path(save_path)

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        print(f"Feature importance not available for {model_name}")
        return

    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, top_n))
    ax.barh(range(top_n), top_importances[::-1], color=colors[::-1])
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], fontsize=10)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def print_summary_table(results_df: pd.DataFrame) -> None:
    print("\n" + "=" * 65)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 65)
    display_cols = ['model', 'precision', 'recall', 'f1', 'roc_auc', 'avg_precision']
    print(results_df[display_cols].to_string(index=False))
    print("=" * 65)
    best_f1 = results_df.loc[results_df['f1'].idxmax(), 'model']
    best_ap = results_df.loc[results_df['avg_precision'].idxmax(), 'model']
    print(f"Best F1 Score:          {best_f1}")
    print(f"Best PR-AUC (Avg Prec): {best_ap}")
    print("=" * 65 + "\n")
