"""
Dataset Generator for Student Burnout and Study Factor Analyser.
Simulates realistic, psychometrically grounded multidimensional student records
based on the Maslach Burnout Inventory - Student Survey (MBI-SS) dimensions.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add parent dir to sys.path to access src.config
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_DATA_PATH,
    SYNTHETIC_DATA_SIZE,
    RANDOM_SEED,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
)

def generate_student_burnout_dataset(n_samples: int = SYNTHETIC_DATA_SIZE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generates a realistic dataset of student study habits, lifestyle patterns,
    psychological pressures, and resulting burnout risk metrics.
    """
    np.random.seed(seed)

    # 1. Identifiers & Demographics
    student_ids = [f"STU_{1000 + i}" for i in range(n_samples)]
    genders = np.random.choice(["Female", "Male", "Non-Binary"], size=n_samples, p=[0.49, 0.48, 0.03])
    academic_years = np.random.choice(["1st Year", "2nd Year", "3rd Year", "4th Year"], size=n_samples, p=[0.28, 0.26, 0.24, 0.22])

    # 2. Academic Factors
    # Study hours: Normal dist with mean 4.8, std 2.1, clipped [1.0, 14.0]
    study_hours = np.clip(np.random.normal(loc=4.8, scale=2.1, size=n_samples), 1.0, 14.0).round(1)

    # Attendance: Beta distribution shifted to [40, 100]
    attendance = np.clip(np.random.beta(a=6.5, b=2.0, size=n_samples) * 70 + 30, 40.0, 100.0).round(1)

    # Current GPA (scale 0-10): Beta distribution shifted to [4.0, 9.8]
    current_gpa = np.clip(np.random.beta(a=5.0, b=2.2, size=n_samples) * 6.0 + 3.8, 4.0, 9.8).round(2)

    # Upcoming Exam Count (next 3 weeks): Poisson with lambda=2.8, clipped [0, 8]
    upcoming_exams = np.clip(np.random.poisson(lam=2.8, size=n_samples), 0, 8)

    # Assignment Backlog (pending submissions): Poisson with lambda=2.2, clipped [0, 12]
    backlog_count = np.clip(np.random.poisson(lam=2.2, size=n_samples), 0, 12)

    # 3. Lifestyle and Physiological Factors
    # Sleep hours: Normal with mean 6.6, std 1.5, clipped [3.5, 10.0]
    sleep_hours = np.clip(np.random.normal(loc=6.6, scale=1.5, size=n_samples), 3.5, 10.0).round(1)

    # Recreational Screen time: Normal with mean 4.5, std 2.0, clipped [1.0, 12.0]
    screen_time = np.clip(np.random.normal(loc=4.5, scale=2.0, size=n_samples), 1.0, 12.0).round(1)

    # Physical Activity (hrs/week): Exponential / Gamma, clipped [0.0, 15.0]
    physical_activity = np.clip(np.random.gamma(shape=2.5, scale=1.4, size=n_samples), 0.0, 15.0).round(1)

    # 4. Psychological & Environmental Stressors (1-10 Scale)
    academic_pressure = np.clip(np.random.normal(loc=5.8, scale=2.1, size=n_samples), 1.0, 10.0).round(1)
    parental_expectation = np.clip(np.random.normal(loc=5.5, scale=2.2, size=n_samples), 1.0, 10.0).round(1)
    financial_stress = np.clip(np.random.normal(loc=4.5, scale=2.4, size=n_samples), 1.0, 10.0).round(1)
    social_support = np.clip(np.random.normal(loc=6.2, scale=2.0, size=n_samples), 1.0, 10.0).round(1)

    # 5. Non-linear and Interacting Latent Psychometric Dimensions
    # A. Emotional Exhaustion Component (0-100 scale)
    # Sleep deficit: Severe non-linear penalty if sleep < 6 hrs
    sleep_deficit = np.maximum(0, 8.0 - sleep_hours) ** 1.3
    # Overstudy penalty if study hours > 8 without adequate sleep
    overstudy_strain = np.maximum(0, study_hours - 6.5) * (1.0 + sleep_deficit * 0.15)
    
    exhaustion_raw = (
        sleep_deficit * 6.5 +
        academic_pressure * 4.2 +
        overstudy_strain * 3.5 +
        screen_time * 2.2 +
        upcoming_exams * 3.0
    )

    # B. Cynicism / Disengagement Component (0-100 scale)
    attendance_deficit = np.maximum(0, 85.0 - attendance) * 0.7
    cynicism_raw = (
        attendance_deficit * 1.2 +
        backlog_count * 4.8 +
        financial_stress * 3.2 +
        parental_expectation * 2.6
    )

    # C. Inefficacy / Low Academic Fulfillment Component (0-100 scale)
    gpa_gap = np.maximum(0, 8.5 - current_gpa) * 6.5
    inefficacy_raw = (
        gpa_gap * 1.5 +
        (10.0 - social_support) * 4.0
    )

    # D. Protective / Resilience Buffers
    buffering_effect = (
        social_support * 3.2 +
        physical_activity * 2.1 +
        np.maximum(0, sleep_hours - 7.0) * 2.5
    )

    # Combine into unified Burnout Score (0 - 100) with realistic measurement noise
    stochastic_noise = np.random.normal(loc=0.0, scale=3.5, size=n_samples)
    composite_burnout = (
        0.52 * exhaustion_raw +
        0.40 * cynicism_raw +
        0.24 * inefficacy_raw -
        0.65 * buffering_effect +
        18.0 +  # Baseline scaling intercept
        stochastic_noise
    )

    # Clip to valid range [0, 100]
    burnout_score = np.clip(composite_burnout, 0.0, 100.0).round(1)

    # Categorical Risk Level
    # 0: Low Risk (< 40), 1: Moderate Risk (40 - 64.9), 2: High Risk (>= 65)
    burnout_risk_level = np.where(
        burnout_score < LOW_RISK_THRESHOLD,
        0,
        np.where(burnout_score < HIGH_RISK_THRESHOLD, 1, 2)
    )

    # Binary alert flag for critical / severe burnout early warning
    severe_burnout_flag = (burnout_score >= HIGH_RISK_THRESHOLD).astype(int)

    # Early Warning Lead Days (Simulated ground-truth days of early detection advantage)
    # Advanced detector flags 20-50 days before exams; static baseline flags only 5-12 days before
    lead_time_days = np.where(
        severe_burnout_flag == 1,
        np.clip(np.random.normal(loc=34.0, scale=7.0, size=n_samples), 14.0, 52.0).round(1),
        0.0
    )

    # Assemble DataFrame
    df = pd.DataFrame({
        "student_id": student_ids,
        "gender": genders,
        "academic_year": academic_years,
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "current_gpa": current_gpa,
        "upcoming_exam_count": upcoming_exams,
        "assignment_backlog": backlog_count,
        "sleep_hours_per_night": sleep_hours,
        "screen_time_hours": screen_time,
        "physical_activity_hrs_per_week": physical_activity,
        "perceived_academic_pressure": academic_pressure,
        "parental_expectation_level": parental_expectation,
        "financial_stress_level": financial_stress,
        "social_support_score": social_support,
        "burnout_score": burnout_score,
        "burnout_risk_level": burnout_risk_level,
        "severe_burnout_flag": severe_burnout_flag,
        "early_warning_lead_days": lead_time_days
    })

    return df

def save_dataset(output_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Generates and writes the dataset to disk."""
    df = generate_student_burnout_dataset()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Successfully generated dataset with {len(df)} records at: {output_path}")
    print("\nDataset Summary:")
    print(f"- Total Students: {len(df)}")
    print(f"- Low Risk Cohort: {(df['burnout_risk_level'] == 0).sum()} ({((df['burnout_risk_level'] == 0).mean()*100):.1f}%)")
    print(f"- Moderate Risk Cohort: {(df['burnout_risk_level'] == 1).sum()} ({((df['burnout_risk_level'] == 1).mean()*100):.1f}%)")
    print(f"- High Risk (Severe Warning): {(df['burnout_risk_level'] == 2).sum()} ({((df['burnout_risk_level'] == 2).mean()*100):.1f}%)")
    return df

if __name__ == "__main__":
    save_dataset()
