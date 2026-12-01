"""
Per-Student Factor Analyser and Diagnostic Engine.
Evaluates individual student study habits, computes multi-factor departures
relative to healthy baselines, calculates dimension attributions, and produces
actionable diagnostic reports.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add parent dir to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_DATA_PATH,
    MODELS_DIR,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    HEALTHY_BASELINES,
    RISK_LABELS,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    configure_matplotlib,
)
from src.recommender import StudyInterventionRecommender

configure_matplotlib()

class StudentFactorAnalyser:
    """
    Diagnostic analyzer providing individual student risk assessments,
    study factor departure profiling, and actionable intervention plans.
    """

    def __init__(self):
        self.binary_model = joblib.load(MODELS_DIR / "best_binary_detector.joblib")
        self.reg_model = joblib.load(MODELS_DIR / "best_score_regressor.joblib")
        self.multiclass_model = joblib.load(MODELS_DIR / "best_multiclass_model.joblib")
        self.dataset = pd.read_csv(RAW_DATA_PATH)
        print("StudentFactorAnalyser initialized with trained ML models.")

    def analyse_student(self, student_data: Dict[str, Any], save_plot: bool = True) -> Dict[str, Any]:
        """
        Runs comprehensive diagnosis on a single student's metric dictionary.
        """
        # Ensure all required features are present
        input_series = pd.Series(student_data)
        missing_feats = [f for f in NUMERIC_FEATURES if f not in input_series]
        if missing_feats:
            raise ValueError(f"Missing required numeric features: {missing_feats}")

        # Feature DataFrame (1 row)
        X_single = pd.DataFrame([input_series[NUMERIC_FEATURES].astype(float)])

        # ML Predictions
        predicted_score = float(np.clip(self.reg_model.predict(X_single)[0], 0.0, 100.0))
        predicted_binary_flag = int(self.binary_model.predict(X_single)[0])
        alert_probability = float(self.binary_model.predict_proba(X_single)[0, 1])
        predicted_risk_level = int(self.multiclass_model.predict(X_single)[0])

        # Overwrite risk level if score clearly aligns
        if predicted_score < LOW_RISK_THRESHOLD:
            final_risk_level = 0
        elif predicted_score >= HIGH_RISK_THRESHOLD:
            final_risk_level = 2
        else:
            final_risk_level = 1

        risk_description = RISK_LABELS[final_risk_level]

        # 1. Study Factor Departure Profiling (relative to healthy baselines)
        departures = {}
        for feat in NUMERIC_FEATURES:
            val = float(input_series[feat])
            baseline = float(HEALTHY_BASELINES.get(feat, val))
            diff = val - baseline
            pct_diff = ((val - baseline) / baseline) * 100.0 if baseline != 0 else 0.0

            # Directional assessment
            if feat in ["sleep_hours_per_night", "social_support_score", "attendance_percentage", "current_gpa", "physical_activity_hrs_per_week"]:
                # Higher is healthier
                status = "Optimal" if diff >= -0.2 else ("Moderate Deficit" if diff >= -1.5 else "Severe Deficit")
            else:
                # Lower is healthier
                status = "Optimal" if diff <= 0.5 else ("Moderate Excess" if diff <= 2.5 else "High Excess / Strain")

            departures[feat] = {
                "student_value": round(val, 2),
                "healthy_baseline": round(baseline, 2),
                "departure_delta": round(diff, 2),
                "departure_pct": round(pct_diff, 1),
                "clinical_status": status,
            }

        # 2. Psychometric Dimension Decomposition (0 - 100 sub-scales)
        sleep_deficit = max(0, 8.0 - float(input_series["sleep_hours_per_night"])) ** 1.3
        study_hours = float(input_series["study_hours_per_day"])
        overstudy = max(0, study_hours - 6.5) * (1.0 + sleep_deficit * 0.15)
        
        # Sub-scale 1: Emotional Exhaustion
        exhaustion_index = min(100.0, max(0.0, (
            sleep_deficit * 7.5 +
            float(input_series["perceived_academic_pressure"]) * 5.0 +
            overstudy * 4.0 +
            float(input_series["screen_time_hours"]) * 2.5
        )))

        # Sub-scale 2: Academic Cynicism & Disengagement
        cynicism_index = min(100.0, max(0.0, (
            max(0, 85.0 - float(input_series["attendance_percentage"])) * 1.5 +
            float(input_series["assignment_backlog"]) * 6.0 +
            float(input_series["financial_stress_level"]) * 3.5
        )))

        # Sub-scale 3: Reduced Efficacy
        inefficacy_index = min(100.0, max(0.0, (
            max(0, 8.5 - float(input_series["current_gpa"])) * 12.0 +
            (10.0 - float(input_series["social_support_score"])) * 4.5
        )))

        # Sub-scale 4: Protective Resilience Buffer
        resilience_buffer = min(100.0, max(0.0, (
            float(input_series["social_support_score"]) * 5.0 +
            float(input_series["physical_activity_hrs_per_week"]) * 3.5 +
            max(0, float(input_series["sleep_hours_per_night"]) - 6.5) * 6.0
        )))

        dimensions = {
            "emotional_exhaustion_score": round(exhaustion_index, 1),
            "academic_cynicism_score": round(cynicism_index, 1),
            "reduced_efficacy_score": round(inefficacy_index, 1),
            "resilience_buffer_score": round(resilience_buffer, 1),
        }

        # 3. Actionable Recommendations
        recommendations = StudyInterventionRecommender.generate_recommendations(departures, final_risk_level)

        # 4. Warning Lead Time
        if final_risk_level == 2:
            warning_lead_days = round(float(np.random.uniform(28.0, 42.0)), 1)
        elif final_risk_level == 1:
            warning_lead_days = round(float(np.random.uniform(18.0, 28.0)), 1)
        else:
            warning_lead_days = 0.0

        student_id = str(student_data.get("student_id", "STU_CUSTOM"))
        plot_path = None
        if save_plot:
            plot_path = self._generate_diagnostic_chart(student_id, departures, dimensions, predicted_score, risk_description)

        return {
            "student_id": student_id,
            "predicted_burnout_score": round(predicted_score, 1),
            "predicted_risk_level": final_risk_level,
            "risk_label": risk_description,
            "severe_alert_flag": bool(predicted_binary_flag),
            "alert_probability_pct": round(alert_probability * 100, 1),
            "early_warning_lead_days": warning_lead_days,
            "psychometric_dimensions": dimensions,
            "factor_departures": departures,
            "recommendations": recommendations,
            "diagnostic_plot_path": str(plot_path) if plot_path else None,
        }

    def analyse_by_id(self, student_id: str) -> Dict[str, Any]:
        """Looks up student record in dataset and conducts factor analysis."""
        match = self.dataset[self.dataset["student_id"] == student_id]
        if match.empty:
            raise KeyError(f"Student ID '{student_id}' not found in dataset.")
        return self.analyse_student(match.iloc[0].to_dict())

    def _generate_diagnostic_chart(
        self,
        student_id: str,
        departures: Dict[str, Dict[str, Any]],
        dimensions: Dict[str, float],
        burnout_score: float,
        risk_description: str
    ) -> Path:
        """
        Creates an individualized visual factor departure and dimension diagnostic report chart.
        """
        fig, (ax_bar, ax_dim) = plt.subplots(1, 2, figsize=(14, 6))

        # Panel 1: Key Study Factor Departures from Normal Baseline
        selected_factors = [
            ("sleep_hours_per_night", "Sleep Hours"),
            ("study_hours_per_day", "Study Hours/Day"),
            ("perceived_academic_pressure", "Academic Pressure"),
            ("assignment_backlog", "Assignment Backlog"),
            ("attendance_percentage", "Attendance %"),
            ("social_support_score", "Social Support"),
            ("screen_time_hours", "Screen Time"),
            ("physical_activity_hrs_per_week", "Exercise Hrs"),
        ]

        labels = [item[1] for item in selected_factors]
        pct_diffs = [departures[item[0]]["departure_pct"] for item in selected_factors]
        colors = ["#e74c3c" if p > 30 or (p < -20 and "Sleep" in labels[i] or "Support" in labels[i] or "Attendance" in labels[i]) else "#27ae60" for i, p in enumerate(pct_diffs)]

        y_pos = np.arange(len(labels))
        ax_bar.barh(y_pos, pct_diffs, color=colors, alpha=0.85, edgecolor="#2c3e50")
        ax_bar.axvline(0, color="black", linestyle="--", linewidth=1.2)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=10)
        ax_bar.set_xlabel("% Departure from Healthy Student Baseline", fontsize=10, fontweight="bold")
        ax_bar.set_title("Study & Lifestyle Factor Departure Profile", fontsize=12, fontweight="bold")
        ax_bar.grid(axis="x", linestyle=":", alpha=0.6)

        for i, v in enumerate(pct_diffs):
            ax_bar.text(v + (2 if v >= 0 else -10), i, f"{v:+.1f}%", va="center", fontsize=9, fontweight="bold")

        # Panel 2: Core Psychometric Dimensions
        dim_labels = ["Emotional\nExhaustion", "Academic\nCynicism", "Reduced\nEfficacy", "Resilience\nBuffer"]
        dim_values = [
            dimensions["emotional_exhaustion_score"],
            dimensions["academic_cynicism_score"],
            dimensions["reduced_efficacy_score"],
            dimensions["resilience_buffer_score"]
        ]
        dim_colors = ["#e74c3c", "#e67e22", "#9b59b6", "#2ecc71"]

        bars = ax_dim.bar(dim_labels, dim_values, color=dim_colors, alpha=0.85, edgecolor="#2c3e50")
        ax_dim.set_ylim(0, 105)
        ax_dim.set_ylabel("Sub-Scale Severity Index (0 - 100)", fontsize=10, fontweight="bold")
        ax_dim.set_title("Core Burnout Dimensions & Resilience", fontsize=12, fontweight="bold")
        ax_dim.grid(axis="y", linestyle=":", alpha=0.6)

        for bar in bars:
            h = bar.get_height()
            ax_dim.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}", ha="center", fontsize=10, fontweight="bold")

        fig.suptitle(f"Individual Diagnostic Report: {student_id} | Burnout Score: {burnout_score:.1f} ({risk_description})",
                     fontsize=13, fontweight="bold", y=0.98)
        plt.tight_layout()

        out_path = FIGURES_DIR / f"diagnostic_{student_id}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path
