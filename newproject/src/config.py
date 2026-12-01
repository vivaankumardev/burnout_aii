"""
Configuration module for the Student Burnout and Study Factor Analyser.
Defines constants, paths, feature columns, and classification thresholds.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SRC_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_DIR = BASE_DIR / "dashboard"

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, DASHBOARD_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset file paths
RAW_DATA_PATH = DATA_DIR / "student_burnout_dataset.csv"
SYNTHETIC_DATA_SIZE = 2000
RANDOM_SEED = 42

# Feature Groups
NUMERIC_FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "current_gpa",
    "upcoming_exam_count",
    "assignment_backlog",
    "sleep_hours_per_night",
    "screen_time_hours",
    "physical_activity_hrs_per_week",
    "perceived_academic_pressure",
    "parental_expectation_level",
    "financial_stress_level",
    "social_support_score",
]

CATEGORICAL_FEATURES = [
    "gender",
    "academic_year",
]

# Normal/Healthy Reference Baselines (Mean of Low-Risk cohort)
HEALTHY_BASELINES = {
    "study_hours_per_day": 4.5,
    "attendance_percentage": 88.0,
    "current_gpa": 8.5,
    "upcoming_exam_count": 2.0,
    "assignment_backlog": 0.5,
    "sleep_hours_per_night": 7.8,
    "screen_time_hours": 3.0,
    "physical_activity_hrs_per_week": 5.0,
    "perceived_academic_pressure": 3.5,
    "parental_expectation_level": 4.0,
    "financial_stress_level": 3.0,
    "social_support_score": 8.0,
}

# Target Definitions
TARGET_CONTINUOUS = "burnout_score"
TARGET_CATEGORICAL = "burnout_risk_level"  # 0: Low, 1: Moderate, 2: High
TARGET_BINARY = "severe_burnout_flag"       # 0: Normal, 1: High / Critical Alert

# Score Boundaries
LOW_RISK_THRESHOLD = 40.0
HIGH_RISK_THRESHOLD = 65.0

# Risk Labels
RISK_LABELS = {
    0: "Low Risk (Healthy)",
    1: "Moderate Risk (Early Warning)",
    2: "High Risk (Critical Intervention Required)",
}

# Matplotlib configuration helper
def configure_matplotlib():
    """Sets a local writable directory for matplotlib cache to prevent warnings."""
    os.environ["MPLCONFIGDIR"] = str(BASE_DIR / ".cache" / "matplotlib")
