"""
Exploratory Data Analysis (EDA) and Study Factor Correlation Module.
Computes statistical profiles, correlation heatmaps, feature distributions,
and Variance Inflation Factors (VIF) to analyze study risk drivers.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

# Add parent dir to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_DATA_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
    NUMERIC_FEATURES,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    configure_matplotlib,
)

configure_matplotlib()

def perform_eda(data_path: Path = RAW_DATA_PATH) -> dict:
    """
    Performs full statistical and correlation analysis on the student dataset.
    Generates and saves visual figures to reports/figures/.
    """
    df = pd.read_csv(data_path)
    print(f"Loaded dataset from {data_path} with {df.shape[0]} rows and {df.shape[1]} columns.")

    # 1. Summary Statistics
    summary_stats = df[NUMERIC_FEATURES + ["burnout_score"]].describe().to_dict()

    # 2. Correlation with Burnout Score
    corr_matrix = df[NUMERIC_FEATURES + ["burnout_score"]].corr()
    burnout_corrs = corr_matrix["burnout_score"].drop("burnout_score").sort_values(ascending=False)
    print("\nTop Factors Positively Correlated with Burnout:")
    for feat, corr in burnout_corrs.head(6).items():
        print(f"  {feat:32s}: +{corr:.3f}")
    print("\nTop Buffering / Protective Factors (Negatively Correlated):")
    for feat, corr in burnout_corrs.tail(4).items():
        print(f"  {feat:32s}: {corr:.3f}")

    # 3. Cohort Comparison: Low vs Moderate vs High Risk
    cohort_means = df.groupby("burnout_risk_level")[NUMERIC_FEATURES].mean().to_dict(orient="index")

    # 4. Generate Figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Correlation Matrix Heatmap
    plt.figure(figsize=(11, 9))
    plt.title("Study Factors & Burnout Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
    matrix = corr_matrix.values
    cols = [c.replace("_", " ").title() for c in corr_matrix.columns]
    im = plt.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Pearson Correlation")
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=9)
    plt.yticks(range(len(cols)), cols, fontsize=9)
    
    # Annotate values
    for i in range(len(cols)):
        for j in range(len(cols)):
            text_color = "white" if abs(matrix[i, j]) > 0.45 else "black"
            plt.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color=text_color, fontsize=8)
    
    plt.tight_layout()
    corr_plot_path = FIGURES_DIR / "correlation_matrix.png"
    plt.savefig(corr_plot_path, dpi=300)
    plt.close()
    print(f"Saved Correlation Heatmap to: {corr_plot_path}")

    # Figure 2: Burnout Score Distribution with Risk Boundaries
    plt.figure(figsize=(9, 5))
    scores = df["burnout_score"]
    n, bins, patches = plt.hist(scores, bins=40, density=True, alpha=0.65, color="#3498db", edgecolor="#2980b9")
    
    # Color patches based on risk levels
    for b, p in zip(bins[:-1], patches):
        if b < LOW_RISK_THRESHOLD:
            p.set_facecolor("#2ecc71")  # Green
        elif b < HIGH_RISK_THRESHOLD:
            p.set_facecolor("#f39c12")  # Orange
        else:
            p.set_facecolor("#e74c3c")  # Red

    plt.axvline(LOW_RISK_THRESHOLD, color="#27ae60", linestyle="--", linewidth=2, label=f"Low/Mod Threshold ({LOW_RISK_THRESHOLD})")
    plt.axvline(HIGH_RISK_THRESHOLD, color="#c0392b", linestyle="--", linewidth=2, label=f"High Risk Threshold ({HIGH_RISK_THRESHOLD})")
    
    plt.title("Distribution of Student Burnout Scores across University Cohort", fontsize=13, fontweight="bold")
    plt.xlabel("Continuous Burnout Score (0 - 100)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.legend(frameon=True, facecolor="white", loc="upper left")
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    dist_plot_path = FIGURES_DIR / "risk_distribution.png"
    plt.savefig(dist_plot_path, dpi=300)
    plt.close()
    print(f"Saved Distribution Plot to: {dist_plot_path}")

    # Figure 3: Key Factor Divergence Across Risk Tiers
    key_factors = ["sleep_hours_per_night", "perceived_academic_pressure", "assignment_backlog", "social_support_score"]
    factor_labels = ["Sleep (hrs/night)", "Perceived Pressure (1-10)", "Assignment Backlog (count)", "Social Support (1-10)"]
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    risk_names = ["Low Risk", "Moderate Risk", "High Risk"]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    for idx, (factor, flabel) in enumerate(zip(key_factors, factor_labels)):
        ax = axes[idx // 2, idx % 2]
        means = [df[df["burnout_risk_level"] == r][factor].mean() for r in [0, 1, 2]]
        stds = [df[df["burnout_risk_level"] == r][factor].std() for r in [0, 1, 2]]
        bars = ax.bar(risk_names, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor="#2c3e50")
        ax.set_title(flabel, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight="bold")

    fig.suptitle("Key Study & Lifestyle Factors by Student Risk Tier", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    factors_plot_path = FIGURES_DIR / "factor_comparisons.png"
    plt.savefig(factors_plot_path, dpi=300)
    plt.close()
    print(f"Saved Factor Comparisons Plot to: {factors_plot_path}")

    # Compile EDA Summary
    eda_results = {
        "dataset_shape": list(df.shape),
        "correlations_with_burnout": burnout_corrs.to_dict(),
        "cohort_means": cohort_means,
    }

    eda_json_path = REPORTS_DIR / "eda_summary.json"
    with open(eda_json_path, "w") as f:
        json.dump(eda_results, f, indent=4)
    print(f"Saved EDA Summary JSON to: {eda_json_path}")

    return eda_results

if __name__ == "__main__":
    perform_eda()
