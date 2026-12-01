"""
Main CLI Application for Student Burnout and Study Factor Analyser.
Orchestrates pipeline execution, student diagnosis, baseline benchmarking, and reporting.
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

from data.dataset_generator import save_dataset
from src.eda import perform_eda
from src.train_evaluate import train_and_evaluate_all
from src.factor_analyser import StudentFactorAnalyser
from src.config import RAW_DATA_PATH, FIGURES_DIR, REPORTS_DIR

def run_full_pipeline():
    """Runs data generation, EDA, model training, and baseline benchmarking."""
    print("================================================================================")
    print("       STUDENT BURNOUT AND STUDY FACTOR ANALYSER: FULL PIPELINE EXECUTION       ")
    print("================================================================================")
    
    print("\n[Step 1/3] Generating synthetic psychometric student dataset...")
    save_dataset()

    print("\n[Step 2/3] Performing Exploratory Factor Analysis & Generating Correlation Plots...")
    perform_eda()

    print("\n[Step 3/3] Training ML Detectors, Benchmarking Baseline & Computing Metrics...")
    eval_results = train_and_evaluate_all()

    print("\n================================================================================")
    print("                             PIPELINE SUMMARY                                  ")
    print("================================================================================")
    b = eval_results["baseline_heuristic"]
    best_name = eval_results["best_binary_detector"]
    ml = eval_results["binary_early_warning_detectors"][best_name]

    print(f"Baseline Heuristic Detection Rate : {b['detection_rate_pct']:.1f}% (Lead Time: {b['avg_lead_time_days']} days)")
    print(f"ML Early Warning Detection Rate   : {ml['test_recall']*100:.1f}% (Lead Time: {ml['avg_lead_time_days']} days)")
    print(f"ML Precision                      : {ml['test_precision']*100:.1f}%")
    print(f"ML ROC-AUC Score                  : {ml['test_roc_auc']:.3f}")
    print(f"Continuous Score R2 Score         : {eval_results['continuous_score_regressors'][eval_results['best_score_regressor']]['r2']:.3f}")
    print(f"\nAll visual reports saved in: {FIGURES_DIR}")
    print("Interactive Dashboard ready at: dashboard/index.html")

def diagnose_student_by_id(student_id: str):
    """Conducts individual study factor diagnosis on a specific student ID."""
    analyser = StudentFactorAnalyser()
    result = analyser.analyse_by_id(student_id)

    print("\n" + "="*75)
    print(f"    INDIVIDUAL STUDENT DIAGNOSTIC REPORT: {student_id}    ")
    print("="*75)
    print(f"Predicted Burnout Score : {result['predicted_burnout_score']} / 100")
    print(f"Risk Stratification     : {result['risk_label']}")
    print(f"Severe Warning Alert    : {'CRITICAL ALERT' if result['severe_alert_flag'] else 'NORMAL / STABLE'}")
    print(f"Alert Probability       : {result['alert_probability_pct']}%")
    print(f"Warning Lead Time       : {result['early_warning_lead_days']} days prior to exams")
    
    print("\n--- CORE PSYCHOMETRIC DIMENSIONS ---")
    dims = result["psychometric_dimensions"]
    print(f"  Emotional / Study Exhaustion : {dims['emotional_exhaustion_score']} / 100")
    print(f"  Academic Cynicism & Detach   : {dims['academic_cynicism_score']} / 100")
    print(f"  Reduced Academic Efficacy    : {dims['reduced_efficacy_score']} / 100")
    print(f"  Resilience Buffer Score      : {dims['resilience_buffer_score']} / 100")

    print("\n--- TOP STUDY FACTOR DEPARTURES (FROM HEALTHY BASELINE) ---")
    deps = result["factor_departures"]
    sorted_deps = sorted(deps.items(), key=lambda x: abs(x[1]["departure_pct"]), reverse=True)
    for feat, info in sorted_deps[:6]:
        print(f"  {feat:30s}: Student={info['student_value']:<5} | Healthy={info['healthy_baseline']:<5} | Diff={info['departure_pct']:+5.1f}% [{info['clinical_status']}]")

    print("\n--- TAILORED ACTIONABLE INTERVENTIONS ---")
    for idx, rec in enumerate(result["recommendations"], 1):
        print(f"  {idx}. [{rec['category']}] ({rec['urgency']} Priority):")
        print(f"     Finding : {rec['finding']}")
        print(f"     Action  : {rec['action']}\n")

    if result.get("diagnostic_plot_path"):
        print(f"Diagnostic Report Chart saved to: {result['diagnostic_plot_path']}")

def main():
    parser = argparse.ArgumentParser(description="Student Burnout & Study Factor Analyser CLI")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "student", "dashboard", "test"],
                        help="Execution mode: full, student, dashboard, or test")
    parser.add_argument("--id", type=str, default="STU_1005",
                        help="Student ID for student diagnostic mode (e.g. STU_1005)")

    args = parser.parse_args()

    if args.mode == "full":
        run_full_pipeline()
    elif args.mode == "student":
        diagnose_student_by_id(args.id)
    elif args.mode == "dashboard":
        html_path = Path(__file__).resolve().parent / "dashboard" / "index.html"
        print(f"Interactive dashboard file: file:///{html_path.as_posix()}")
        print("You can open this HTML file directly in any modern browser.")
    elif args.mode == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent / "tests"))
        runner = unittest.TextTestRunner(verbosity=2)
        runner.run(suite)

if __name__ == "__main__":
    main()
