"""
Unit and Integration Test Suite for Student Burnout and Study Factor Analyser.
Ensures zero runtime errors, correct probability bounds, and psychometric consistency.
"""

import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    RAW_DATA_PATH,
    NUMERIC_FEATURES,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
)
from data.dataset_generator import generate_student_burnout_dataset
from src.baseline_detector import BaselineHeuristicDetector
from src.factor_analyser import StudentFactorAnalyser
from src.recommender import StudyInterventionRecommender

class TestStudentBurnoutAnalyser(unittest.TestCase):
    """Test cases verifying data integrity, model behavior, and analyzer correctness."""

    @classmethod
    def setUpClass(cls):
        """Generates test dataset and initializes analyzer once."""
        cls.df = generate_student_burnout_dataset(n_samples=200, seed=123)
        cls.analyser = StudentFactorAnalyser()

    def test_dataset_generation_integrity(self):
        """Verifies synthetic dataset dimensions, null counts, and column types."""
        self.assertEqual(len(self.df), 200)
        self.assertFalse(self.df.isnull().values.any(), "Dataset contains null/NaN values.")
        for col in NUMERIC_FEATURES:
            self.assertIn(col, self.df.columns)
            self.assertTrue(np.issubdtype(self.df[col].dtype, np.number))

        # Check domain boundaries
        self.assertTrue((self.df["attendance_percentage"] >= 0).all() and (self.df["attendance_percentage"] <= 100).all())
        self.assertTrue((self.df["current_gpa"] >= 0).all() and (self.df["current_gpa"] <= 10.0).all())
        self.assertTrue((self.df["sleep_hours_per_night"] >= 0).all())
        self.assertTrue((self.df["burnout_score"] >= 0).all() and (self.df["burnout_score"] <= 100).all())

    def test_baseline_detector(self):
        """Verifies baseline heuristic detector outputs and performance dictionary."""
        detector = BaselineHeuristicDetector()
        preds = detector.predict(self.df)
        self.assertEqual(len(preds), len(self.df))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

        probas = detector.predict_proba(self.df)
        self.assertEqual(probas.shape, (len(self.df), 2))
        self.assertTrue((probas >= 0.0).all() and (probas <= 1.0).all())

        metrics = detector.evaluate(self.df)
        self.assertIn("accuracy", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("avg_lead_time_days", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)

    def test_healthy_student_analysis(self):
        """Tests that a student with optimal habits is categorized as Low Risk."""
        healthy_student = {
            "study_hours_per_day": 4.5,
            "attendance_percentage": 95.0,
            "current_gpa": 9.2,
            "upcoming_exam_count": 1,
            "assignment_backlog": 0,
            "sleep_hours_per_night": 8.0,
            "screen_time_hours": 2.0,
            "physical_activity_hrs_per_week": 6.0,
            "perceived_academic_pressure": 2.5,
            "parental_expectation_level": 3.0,
            "financial_stress_level": 2.0,
            "social_support_score": 9.0,
        }
        res = self.analyser.analyse_student(healthy_student, save_plot=False)
        self.assertLess(res["predicted_burnout_score"], LOW_RISK_THRESHOLD)
        self.assertEqual(res["predicted_risk_level"], 0)
        self.assertFalse(res["severe_alert_flag"])
        self.assertGreater(res["psychometric_dimensions"]["resilience_buffer_score"], 50.0)

    def test_crisis_student_analysis(self):
        """Tests that a student with severe overload & sleep deficit triggers High Risk Alert."""
        crisis_student = {
            "study_hours_per_day": 10.5,
            "attendance_percentage": 60.0,
            "current_gpa": 5.2,
            "upcoming_exam_count": 5,
            "assignment_backlog": 8,
            "sleep_hours_per_night": 4.0,
            "screen_time_hours": 8.0,
            "physical_activity_hrs_per_week": 0.5,
            "perceived_academic_pressure": 9.5,
            "parental_expectation_level": 9.0,
            "financial_stress_level": 8.5,
            "social_support_score": 2.0,
        }
        res = self.analyser.analyse_student(crisis_student, save_plot=False)
        self.assertGreaterEqual(res["predicted_burnout_score"], HIGH_RISK_THRESHOLD)
        self.assertEqual(res["predicted_risk_level"], 2)
        self.assertTrue(res["severe_alert_flag"])
        self.assertGreater(res["alert_probability_pct"], 70.0)
        self.assertGreater(res["early_warning_lead_days"], 20.0)

        # Check recommendations exist and address sleep
        recs = res["recommendations"]
        self.assertGreater(len(recs), 0)
        has_sleep_rec = any("Sleep" in r["category"] for r in recs)
        self.assertTrue(has_sleep_rec, "Crisis student report did not contain a sleep intervention.")

    def test_dimension_bounds(self):
        """Tests that all psychometric dimensions are bounded within [0, 100]."""
        sample_student = self.df.iloc[0].to_dict()
        res = self.analyser.analyse_student(sample_student, save_plot=False)
        for dim_name, val in res["psychometric_dimensions"].items():
            self.assertGreaterEqual(val, 0.0, f"{dim_name} < 0")
            self.assertLessEqual(val, 100.0, f"{dim_name} > 100")

if __name__ == "__main__":
    unittest.main()
