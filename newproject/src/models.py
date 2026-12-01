"""
Machine Learning Models Module for Student Burnout Detection.
Defines model pipelines, hyperparameter spaces, and training configurations.
"""

from typing import Dict, Any
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier

def get_classification_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """
    Returns a dictionary of standard classification model pipelines with standard scaling.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state))
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=random_state))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=150,
                max_depth=7,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=4,
                random_state=random_state
            ))
        ])
    }

def get_regression_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """
    Returns regression model pipelines for predicting the continuous Burnout Score (0-100).
    """
    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0, random_state=random_state))
        ]),
        "Random Forest Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(n_estimators=150, max_depth=7, random_state=random_state, n_jobs=-1))
        ]),
        "Gradient Boosting Regressor": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=random_state))
        ])
    }
