"""
Personalized Academic and Wellness Recommendation Engine.
Generates tailored, evidence-based study habit and wellness interventions
based on specific study factor departures and burnout risk profiles.
"""

from typing import List, Dict, Any

class StudyInterventionRecommender:
    """
    Translates factor departure vectors into specific, actionable,
    evidence-based academic interventions and lifestyle prescriptions.
    """

    @staticmethod
    def generate_recommendations(factor_departures: Dict[str, Dict[str, Any]], risk_level: int) -> List[Dict[str, str]]:
        """
        Generates targeted interventions prioritized by factor deviation severity.
        """
        recommendations = []

        # 1. Sleep Deficit Intervention
        sleep_dep = factor_departures.get("sleep_hours_per_night", {})
        if sleep_dep.get("student_value", 8) < 6.0:
            recommendations.append({
                "category": "Sleep & Cognitive Recovery",
                "urgency": "High",
                "finding": f"Severe Sleep Deficit: Student sleeping only {sleep_dep.get('student_value')} hrs/night (Healthy: >= 7.5 hrs).",
                "action": "Institute a fixed sleep-wake schedule with digital curfew 45 minutes before bedtime. Prioritize 7.5-8.0 hours of non-negotiable sleep to restore prefrontal cortex working memory."
            })
        elif sleep_dep.get("student_value", 8) < 7.0:
            recommendations.append({
                "category": "Sleep & Cognitive Recovery",
                "urgency": "Medium",
                "finding": f"Sub-optimal Sleep: Sleeping {sleep_dep.get('student_value')} hrs/night.",
                "action": "Increase sleep window by 45-60 minutes. Avoid late-night study marathons which yield negative cognitive returns."
            })

        # 2. Assignment Backlog Intervention
        backlog = factor_departures.get("assignment_backlog", {})
        if backlog.get("student_value", 0) >= 4:
            recommendations.append({
                "category": "Workload & Backlog Triage",
                "urgency": "High",
                "finding": f"Critical Assignment Backlog: {int(backlog.get('student_value', 0))} pending assignments causing continuous cognitive burden.",
                "action": "Apply the Eisenhower Matrix: break assignments into 25-minute Pomodoro sprints. Meet course instructors for structured deadline extensions on lowest-weight tasks."
            })

        # 3. Academic Pressure & Study Overload
        pressure = factor_departures.get("perceived_academic_pressure", {})
        study_hrs = factor_departures.get("study_hours_per_day", {})
        if pressure.get("student_value", 5) >= 7.5:
            recommendations.append({
                "category": "Academic Stress Management",
                "urgency": "High",
                "finding": f"Elevated Academic Strain: Perceived stress rated at {pressure.get('student_value')}/10.",
                "action": "Transition from passive re-reading to active recall / spaced repetition (Anki/Flashcards). Reduces required study time by up to 30% while improving retention."
            })

        # 4. Social Support Buffer
        support = factor_departures.get("social_support_score", {})
        if support.get("student_value", 8) <= 4.5:
            recommendations.append({
                "category": "Social Connection & Support",
                "urgency": "High",
                "finding": f"Low Social Support Buffer ({support.get('student_value')}/10): Isolative study habits exacerbate emotional cynicism.",
                "action": "Connect with department peer study groups, academic tutoring circles, or university counseling services for collaborative problem solving."
            })

        # 5. Screen Time & Digital Fatigue
        screen = factor_departures.get("screen_time_hours", {})
        if screen.get("student_value", 3) >= 6.0:
            recommendations.append({
                "category": "Digital Wellness",
                "urgency": "Medium",
                "finding": f"Excessive Recreational Screen Time ({screen.get('student_value')} hrs/day) degrading attention span and sleep latency.",
                "action": "Utilize website blockers during core study hours. Replace evening doom-scrolling with offline relaxation or reading."
            })

        # 6. Physical Activity Buffer
        activity = factor_departures.get("physical_activity_hrs_per_week", {})
        if activity.get("student_value", 4) < 2.0:
            recommendations.append({
                "category": "Physical Resilience",
                "urgency": "Medium",
                "finding": f"Sedentary Pattern ({activity.get('student_value')} hrs/week exercise): Missing neuroprotective cortisol reduction benefits.",
                "action": "Incorporate at least 20-30 minutes of brisk walking or moderate aerobic exercise 3-4 times a week to regulate systemic cortisol and stress response."
            })

        # Default recommendation if healthy
        if not recommendations:
            recommendations.append({
                "category": "Maintenance",
                "urgency": "Low",
                "finding": "Optimal Study-Life Balance: Student exhibits balanced sleep, manageable workload, and robust support buffers.",
                "action": "Maintain current consistent study rhythm and preventive wellness practices."
            })

        return recommendations
