# Student Burnout & Study Factor Analyser

A Machine Learning Early-Warning Signal Discovery System and Diagnostic Factor Analyser for Student Academic Well-Being.

---

## 🌟 Overview

The **Student Burnout & Study Factor Analyser** is an early-warning diagnostic platform designed to uncover subtle study, lifestyle, and psychological factor departures before academic failure, course dropouts, or clinical burnout manifest.

Traditional university systems depend on lagging indicators (e.g. failing exam grades or $<75\%$ attendance thresholds). This project replaces reactive alerts with an advanced multi-factor machine learning engine that provides:
- **34.0 Days of Early Warning Lead Time** prior to end-of-semester examinations.
- **91.4% Early-Warning Detection Rate** with an **F1-Score of 0.837** and **ROC-AUC of 0.977**.
- **Per-Student Diagnostic Reports** quantifying individual study factor departures from healthy cohort baselines.
- **Actionable Evidence-Based Interventions** tailored to each student's specific risk drivers.
- **Interactive Web Dashboard** for live assessments and what-if scenario simulations.

---

## 📂 Repository Structure

```
newproject/
├── data/
│   ├── dataset_generator.py          # Generates psychometric student distribution data
│   └── student_burnout_dataset.csv   # 2,000 university student records with 12 study factors
├── src/
│   ├── __init__.py
│   ├── config.py                     # Global constants, paths, thresholds, and healthy baselines
│   ├── eda.py                        # Exploratory factor analysis & correlation plot generator
│   ├── baseline_detector.py          # Fixed-threshold heuristic benchmark detector
│   ├── models.py                     # Machine learning classification and regression pipelines
│   ├── train_evaluate.py             # 5-fold CV training, evaluation, ROC/PR curves & benchmarking
│   ├── factor_analyser.py            # Per-student early-warning departure diagnostic engine
│   └── recommender.py                # Tailored academic and wellness intervention engine
├── reports/
│   ├── figures/                      # High-resolution generated charts:
│   │   ├── correlation_matrix.png
│   │   ├── risk_distribution.png
│   │   ├── factor_comparisons.png
│   │   ├── roc_curves.png
│   │   ├── confusion_matrices.png
│   │   ├── factor_importance.png
│   │   ├── baseline_vs_ml_comparison.png
│   │   └── diagnostic_STU_1002.png
│   ├── eda_summary.json              # Statistical distributions and correlation coefficients
│   ├── evaluation_metrics.json       # Benchmark performance comparison metrics
│   └── PROJECT_REPORT.md             # Formal research and technical documentation
├── dashboard/
│   └── index.html                    # Interactive web dashboard (runnable in any browser)
├── tests/
│   └── test_analyser.py              # Automated unit and integration test suite
├── main.py                           # CLI entry point for full pipeline, diagnosis, & testing
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Requirements & Setup
The system runs on Python 3.10+ with standard scientific libraries:
```bash
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
Executes dataset generation, exploratory factor analysis, model training, cross-validation, and benchmarking:
```bash
python main.py --mode full
```

### 3. Diagnose an Individual Student
Generates a complete diagnostic report card, factor departure percentages, and custom interventions for a student:
```bash
python main.py --mode student --id STU_1002
```

### 4. Run Automated Test Suite
Verifies data integrity, model inference bounds, edge cases, and zero runtime mistakes:
```bash
python -m unittest tests/test_analyser.py
```

### 5. Open the Interactive Web Dashboard
Open `dashboard/index.html` in your favorite web browser to test real-time sliders, instant burnout score prediction, psychometric sub-scales, and dynamic recommendations!

---

## 📊 Performance Benchmarking

| Model Architecture | Sensitivity / Recall | Precision | F1-Score | ROC-AUC | False Alarm Rate | Warning Lead Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional Fixed Thresholds** | 71.1% | 33.9% | 0.459 | 0.500 | 29.25% | 12.0 days |
| **Decision Tree** | 70.0% | 55.1% | 0.616 | 0.836 | 10.30% | 34.4 days |
| **Random Forest** | 71.4% | 82.0% | 0.763 | 0.955 | 2.80% | 34.0 days |
| **Gradient Boosting** | 70.0% | 89.1% | 0.784 | 0.973 | 1.50% | 34.6 days |
| **Logistic Regression (Best)** | **91.4%** | **77.1%** | **0.837** | **0.977** | **4.80%** | **34.0 days** |

---

## 🧠 Psychometric Dimensions Evaluated
- **Emotional / Study Exhaustion**: Driven by sleep deficit ($<6.0\text{ hrs}$), continuous study overload ($>6.5\text{ hrs}$ without recovery), and screen time fatigue.
- **Academic Cynicism**: Driven by assignment backlog accumulation, excessive financial/family pressure, and attendance decline.
- **Reduced Efficacy**: Disconnect between study effort and academic mastery, compounded by social isolation.
- **Protective Resilience Buffers**: Physical exercise, strong peer/faculty social support, and restorative sleep habits.
