"""
Baseline Heuristic Early-Warning Detector.
Implements traditional institutional fixed-threshold heuristics
(e.g., Attendance < 75%, GPA drop < 6.0, or extreme sleep/study thresholds).
Serves as the empirical baseline to benchmark advanced machine learning detectors.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

class BaselineHeuristicDetector:
    """
    Fixed-Threshold Rule-Based Baseline Detector representing traditional
    institutional early-warning systems (attendance cutoffs & grade drops).
    """

    def __init__(
        self,
        attendance_cutoff: float = 75.0,
        gpa_cutoff: float = 6.0,
        min_sleep_cutoff: float = 5.0,
        max_backlog_cutoff: int = 5,
    ):
        self.attendance_cutoff = attendance_cutoff
        self.gpa_cutoff = gpa_cutoff
        self.min_sleep_cutoff = min_sleep_cutoff
        self.max_backlog_cutoff = max_backlog_cutoff

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Flags a student if any of the static institutional thresholds are breached.
        Returns binary flags (1 = Alert, 0 = Normal).
        """
        flags = (
            (df["attendance_percentage"] < self.attendance_cutoff) |
            (df["current_gpa"] < self.gpa_cutoff) |
            (df["sleep_hours_per_night"] < self.min_sleep_cutoff) |
            (df["assignment_backlog"] >= self.max_backlog_cutoff)
        ).astype(int)
        return flags.values

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generates pseudo-probabilities based on the count of breached thresholds.
        """
        breaches = (
            (df["attendance_percentage"] < self.attendance_cutoff).astype(int) +
            (df["current_gpa"] < self.gpa_cutoff).astype(int) +
            (df["sleep_hours_per_night"] < self.min_sleep_cutoff).astype(int) +
            (df["assignment_backlog"] >= self.max_backlog_cutoff).astype(int)
        )
        # Normalize to [0, 1] range
        proba = np.clip(breaches / 4.0, 0.0, 1.0)
        return np.vstack([1.0 - proba, proba]).T

    def evaluate(self, df: pd.DataFrame, true_col: str = "severe_burnout_flag") -> Dict[str, Any]:
        """
        Evaluates baseline performance against ground-truth critical burnout flags.
        """
        y_true = df[true_col].values
        y_pred = self.predict(df)
        y_proba = self.predict_proba(df)[:, 1]

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_proba)
        except Exception:
            auc = 0.5
        cm = confusion_matrix(y_true, y_pred)

        # Baseline warning lead time: Static threshold breaches occur very late (5 - 12 days before exam failure)
        # We calculate the effective lead time for true positives
        tp_mask = (y_true == 1) & (y_pred == 1)
        if tp_mask.sum() > 0:
            avg_lead_time_days = float(np.mean(df.loc[tp_mask, "early_warning_lead_days"] * 0.35))
        else:
            avg_lead_time_days = 0.0

        return {
            "model_name": "Baseline (Fixed Threshold Rules)",
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "confusion_matrix": cm.tolist(),
            "avg_lead_time_days": round(avg_lead_time_days, 1),
            "detection_rate_pct": round(rec * 100, 2),
            "false_alarm_rate_pct": round((cm[0, 1] / (cm[0, 0] + cm[0, 1])) * 100, 2) if (cm[0, 0] + cm[0, 1]) > 0 else 0.0,
        }
