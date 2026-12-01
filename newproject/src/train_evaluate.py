"""
Model Training and Evaluation Pipeline.
Performs 5-fold Stratified Cross-Validation, benchmarks against the baseline heuristic,
computes Warning Lead Time, Sensitivity, Specificity, and ROC-AUC, and persists model artifacts.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)

# Add parent dir to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_DATA_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    TARGET_BINARY,
    TARGET_CATEGORICAL,
    TARGET_CONTINUOUS,
    configure_matplotlib,
)
from src.baseline_detector import BaselineHeuristicDetector
from src.models import get_classification_models, get_regression_models

configure_matplotlib()

def train_and_evaluate_all():
    """
    Executes end-to-end model training, cross-validation, baseline comparison,
    metric computation, and visual plot generation.
    """
    df = pd.read_csv(RAW_DATA_PATH)
    X = df[NUMERIC_FEATURES]
    y_binary = df[TARGET_BINARY]
    y_multi = df[TARGET_CATEGORICAL]
    y_reg = df[TARGET_CONTINUOUS]

    print(f"Loaded {len(df)} samples for training and validation.")

    # 1. Benchmark: Fixed-Threshold Baseline Heuristic
    baseline = BaselineHeuristicDetector()
    baseline_metrics = baseline.evaluate(df, true_col=TARGET_BINARY)
    print("\n--- BASELINE HEURISTIC DETECTOR RESULTS ---")
    print(f"  Detection Rate (Recall) : {baseline_metrics['recall']*100:.2f}%")
    print(f"  Precision               : {baseline_metrics['precision']*100:.2f}%")
    print(f"  F1-Score                : {baseline_metrics['f1_score']:.3f}")
    print(f"  False Alarm Rate (FPR)  : {baseline_metrics['false_alarm_rate_pct']:.2f}%")
    print(f"  Warning Lead Time       : {baseline_metrics['avg_lead_time_days']} days in advance")

    # Train/Test Split (80/20 Stratified)
    X_train, X_test, y_train_bin, y_test_bin, y_train_reg, y_test_reg, y_train_mul, y_test_mul, lead_train, lead_test = train_test_split(
        X, y_binary, y_reg, y_multi, df["early_warning_lead_days"], test_size=0.20, random_state=42, stratify=y_binary
    )

    # 2. Binary Early-Warning Detectors Evaluation
    print("\n--- TRAINING BINARY EARLY-WARNING ML DETECTORS ---")
    models_dict = get_classification_models()
    binary_results = {}
    roc_data = {}

    best_model_name = None
    best_f1 = -1.0
    best_model_pipeline = None

    for name, pipeline in models_dict.items():
        # Stratified 5-Fold Cross Validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_f1s = []
        cv_recalls = []
        cv_aucs = []

        for train_idx, val_idx in cv.split(X_train, y_train_bin):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train_bin.iloc[train_idx], y_train_bin.iloc[val_idx]
            pipeline.fit(X_tr, y_tr)
            preds = pipeline.predict(X_val)
            probs = pipeline.predict_proba(X_val)[:, 1]

            cv_f1s.append(f1_score(y_val, preds, zero_division=0))
            cv_recalls.append(recall_score(y_val, preds, zero_division=0))
            cv_aucs.append(roc_auc_score(y_val, probs))

        # Final fit on entire training set
        pipeline.fit(X_train, y_train_bin)
        test_preds = pipeline.predict(X_test)
        test_probs = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test_bin, test_preds)
        prec = precision_score(y_test_bin, test_preds, zero_division=0)
        rec = recall_score(y_test_bin, test_preds, zero_division=0)
        f1 = f1_score(y_test_bin, test_preds, zero_division=0)
        auc = roc_auc_score(y_test_bin, test_probs)
        cm = confusion_matrix(y_test_bin, test_preds)
        fpr = float((cm[0, 1] / (cm[0, 0] + cm[0, 1])) * 100) if (cm[0, 0] + cm[0, 1]) > 0 else 0.0

        # Calculate Warning Lead Time advantage for ML True Positives
        tp_mask = (y_test_bin.values == 1) & (test_preds == 1)
        lead_time = float(np.mean(lead_test[tp_mask])) if tp_mask.sum() > 0 else 0.0

        fpr_curve, tpr_curve, _ = roc_curve(y_test_bin, test_probs)
        roc_data[name] = (fpr_curve, tpr_curve, auc)

        binary_results[name] = {
            "cv_f1_mean": float(np.mean(cv_f1s)),
            "cv_f1_std": float(np.std(cv_f1s)),
            "cv_recall_mean": float(np.mean(cv_recalls)),
            "cv_auc_mean": float(np.mean(cv_aucs)),
            "test_accuracy": float(acc),
            "test_precision": float(prec),
            "test_recall": float(rec),
            "test_f1": float(f1),
            "test_roc_auc": float(auc),
            "false_alarm_rate_pct": round(fpr, 2),
            "avg_lead_time_days": round(lead_time, 1),
            "confusion_matrix": cm.tolist()
        }

        print(f"[{name:20s}] Test Acc: {acc*100:.1f}% | Recall: {rec*100:.1f}% | Prec: {prec*100:.1f}% | F1: {f1:.3f} | AUC: {auc:.3f} | Lead Time: {lead_time:.1f} days")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_pipeline = pipeline

    print(f"\nTop Performing Detector: {best_model_name} (Test F1: {best_f1:.3f})")

    # 3. Continuous Regressor Training (Exact Burnout Score 0-100)
    print("\n--- TRAINING CONTINUOUS BURNOUT SCORE REGRESSORS ---")
    reg_models = get_regression_models()
    reg_results = {}
    best_reg_name = None
    best_r2 = -float("inf")
    best_reg_pipeline = None

    for name, pipeline in reg_models.items():
        pipeline.fit(X_train, y_train_reg)
        preds = pipeline.predict(X_test)
        mse = mean_squared_error(y_test_reg, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_reg, preds)

        reg_results[name] = {
            "rmse": float(rmse),
            "r2": float(r2)
        }
        print(f"[{name:25s}] RMSE: {rmse:.2f} points | R2 Score: {r2:.3f}")
        if r2 > best_r2:
            best_r2 = r2
            best_reg_name = name
            best_reg_pipeline = pipeline

    # 4. Multi-class Stratification Training (Low vs Moderate vs High)
    print("\n--- TRAINING MULTI-CLASS RISK STRATIFICATION MODEL ---")
    multiclass_models = get_classification_models()
    multi_rf = multiclass_models["Random Forest"]
    multi_rf.fit(X_train, y_train_mul)
    multi_preds = multi_rf.predict(X_test)
    multi_acc = accuracy_score(y_test_mul, multi_preds)
    multi_cm = confusion_matrix(y_test_mul, multi_preds)
    print(f"Multi-Class Random Forest Accuracy: {multi_acc*100:.2f}%")

    # 5. Persist Trained Models & Meta
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model_pipeline, MODELS_DIR / "best_binary_detector.joblib")
    joblib.dump(best_reg_pipeline, MODELS_DIR / "best_score_regressor.joblib")
    joblib.dump(multi_rf, MODELS_DIR / "best_multiclass_model.joblib")
    
    with open(MODELS_DIR / "features_meta.json", "w") as f:
        json.dump({
            "features": NUMERIC_FEATURES,
            "best_binary_model": best_model_name,
            "best_regressor_model": best_reg_name,
        }, f, indent=4)
    print(f"\nPersisted models successfully in: {MODELS_DIR}")

    # 6. Generate Publication-Quality Evaluation Figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: ROC Curves
    plt.figure(figsize=(9, 7))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, lw=2.2, label=f"{name} (AUC = {auc:.3f})")
    
    # Baseline point
    b_fpr = baseline_metrics['false_alarm_rate_pct'] / 100.0
    b_tpr = baseline_metrics['recall']
    plt.scatter([b_fpr], [b_tpr], color="#c0392b", s=120, zorder=5, marker="X", label=f"Baseline Fixed Heuristic (Recall={b_tpr:.2f}, FPR={b_fpr:.2f})")
    
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Guess (AUC = 0.500)")
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("Comparative ROC Curves: Advanced ML Detectors vs. Fixed Baseline", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True, facecolor="white", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    roc_plot_path = FIGURES_DIR / "roc_curves.png"
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()
    print(f"Saved ROC Curves Plot to: {roc_plot_path}")

    # Plot 2: Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Baseline Confusion Matrix
    b_cm = np.array(baseline_metrics["confusion_matrix"])
    ax1 = axes[0]
    im1 = ax1.imshow(b_cm, cmap="Blues", interpolation="nearest")
    ax1.set_title("Baseline Fixed Threshold Matrix", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Predicted Label (0: Normal, 1: Severe Alert)", fontsize=10)
    ax1.set_ylabel("True Ground Truth", fontsize=10)
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    for i in range(2):
        for j in range(2):
            color = "white" if b_cm[i, j] > b_cm.max() / 2 else "black"
            ax1.text(j, i, str(b_cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    # Best ML Model Confusion Matrix
    m_cm = np.array(binary_results[best_model_name]["confusion_matrix"])
    ax2 = axes[1]
    im2 = ax2.imshow(m_cm, cmap="Greens", interpolation="nearest")
    ax2.set_title(f"{best_model_name} Matrix", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Predicted Label (0: Normal, 1: Severe Alert)", fontsize=10)
    ax2.set_ylabel("True Ground Truth", fontsize=10)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    for i in range(2):
        for j in range(2):
            color = "white" if m_cm[i, j] > m_cm.max() / 2 else "black"
            ax2.text(j, i, str(m_cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    cm_plot_path = FIGURES_DIR / "confusion_matrices.png"
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrices to: {cm_plot_path}")

    # Plot 3: Feature Importance from Random Forest
    rf_classifier = best_model_pipeline.named_steps["classifier"] if best_model_name in ["Random Forest", "Gradient Boosting"] else models_dict["Random Forest"].named_steps["classifier"]
    importances = rf_classifier.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    clean_feature_names = [NUMERIC_FEATURES[i].replace("_", " ").title() for i in sorted_idx]
    bars = plt.barh(range(len(sorted_idx)), importances[sorted_idx][::-1], color="#2980b9", edgecolor="#1c5980", alpha=0.85)
    plt.yticks(range(len(sorted_idx)), clean_feature_names[::-1], fontsize=9)
    plt.xlabel("Gini Feature Importance / Weight", fontsize=11)
    plt.title("Study & Lifestyle Factor Importance Ranking in Burnout Prediction", fontsize=13, fontweight="bold", pad=12)
    plt.grid(axis="x", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fi_plot_path = FIGURES_DIR / "factor_importance.png"
    plt.savefig(fi_plot_path, dpi=300)
    plt.close()
    print(f"Saved Feature Importance Plot to: {fi_plot_path}")

    # Plot 4: Baseline vs ML Comparative Bar Chart
    plt.figure(figsize=(10, 5))
    metrics_comp = ["Detection Rate (%)", "False Alarm Rate (%)", "Warning Lead Time (Days)"]
    baseline_vals = [baseline_metrics["detection_rate_pct"], baseline_metrics["false_alarm_rate_pct"], baseline_metrics["avg_lead_time_days"]]
    best_ml_vals = [
        binary_results[best_model_name]["test_recall"] * 100,
        binary_results[best_model_name]["false_alarm_rate_pct"],
        binary_results[best_model_name]["avg_lead_time_days"]
    ]

    x = np.arange(len(metrics_comp))
    width = 0.35

    plt.bar(x - width/2, baseline_vals, width, label="Baseline (Fixed Rules)", color="#e74c3c", alpha=0.85, edgecolor="#c0392b")
    plt.bar(x + width/2, best_ml_vals, width, label=f"ML Detector ({best_model_name})", color="#27ae60", alpha=0.85, edgecolor="#1e8449")
    
    plt.ylabel("Performance Metric Value", fontsize=11)
    plt.title("Benchmarking Advanced Detector vs. Traditional Fixed Thresholds", fontsize=13, fontweight="bold")
    plt.xticks(x, metrics_comp, fontsize=10, fontweight="bold")
    plt.legend(frameon=True, facecolor="white")
    plt.grid(axis="y", linestyle=":", alpha=0.6)

    # Annotate values
    for i in range(len(x)):
        plt.text(x[i] - width/2, baseline_vals[i] + 1.2, f"{baseline_vals[i]:.1f}", ha="center", fontsize=9, fontweight="bold")
        plt.text(x[i] + width/2, best_ml_vals[i] + 1.2, f"{best_ml_vals[i]:.1f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    bench_plot_path = FIGURES_DIR / "baseline_vs_ml_comparison.png"
    plt.savefig(bench_plot_path, dpi=300)
    plt.close()
    print(f"Saved Benchmark Comparison Plot to: {bench_plot_path}")

    # Compile Final Report
    final_evaluation = {
        "baseline_heuristic": baseline_metrics,
        "binary_early_warning_detectors": binary_results,
        "continuous_score_regressors": reg_results,
        "multiclass_accuracy": float(multi_acc),
        "best_binary_detector": best_model_name,
        "best_score_regressor": best_reg_name
    }

    eval_json_path = REPORTS_DIR / "evaluation_metrics.json"
    with open(eval_json_path, "w") as f:
        json.dump(final_evaluation, f, indent=4)
    print(f"Saved Full Evaluation JSON to: {eval_json_path}")

    return final_evaluation

if __name__ == "__main__":
    train_and_evaluate_all()
