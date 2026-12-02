"""Shared constants for Tasks 1 and 2 — Phase 0.

Constants only. No logic, no scoring, no learner-state mutation,
no eligibility computation. Contract version 1.2.0.
"""

SCHEMA_VERSION = "1.2.0"

# Beta-inspired mastery model (implemented in src/learner/mastery.py)
MASTERY_PRIOR_ALPHA = 1.0
MASTERY_PRIOR_BETA = 1.0
MASTERY_EVIDENCE_WEIGHT = 1.0

# Mastery thresholds (normalized 0.0-1.0)
PREREQUISITE_MASTERY_THRESHOLD = 0.70
MASTERY_THRESHOLD_WEAK = 0.40
MASTERY_THRESHOLD_DEVELOPING = 0.70
MASTERY_THRESHOLD_PROFICIENT = 0.85

# Mastery status labels — exactly these four, capitalised exactly like this.
MASTERY_STATUS_WEAK = "Weak"
MASTERY_STATUS_DEVELOPING = "Developing"
MASTERY_STATUS_PROFICIENT = "Proficient"
MASTERY_STATUS_MASTERED = "Mastered"
MASTERY_STATUSES = (
    MASTERY_STATUS_WEAK,
    MASTERY_STATUS_DEVELOPING,
    MASTERY_STATUS_PROFICIENT,
    MASTERY_STATUS_MASTERED,
)
# Display label for a skill with zero evidence.
NOT_YET_ASSESSED_LABEL = "Not yet assessed"

# Final assessment — canonical internal score is normalized 0.0-1.0.
# Display is percentage 0-100 (normalized * 100). Pass = 70%.
FINAL_PASS_THRESHOLD = 0.70
FINAL_ASSESSMENT_UNLOCK_MODE = "completion_based"
# Optional alternative (not the default): "mastery_based".
FINAL_ASSESSMENT_UNLOCK_MODES = ("completion_based", "mastery_based")

MINIMUM_PRACTICE_PER_SKILL = {
    "variables_types": 2,
    "conditionals": 2,
    "loops": 2,
}

# Activity budget / termination policy (implemented in learner state)
MAX_LEARNING_ACTIVITY_ATTEMPTS = 60

# Reviews and retakes (v1.2.0)
ALLOW_LESSON_REVIEWS = True
ALLOW_PRACTICE_RETAKES = True
ALLOW_DIAGNOSTIC_RETAKE = False
ALLOW_FINAL_RETAKE = False
# Deprecated global flag kept for contract compatibility; per-activity
# flags above are authoritative in v1.2.0.
ALLOW_RETAKES = False

# Feedback policy (implemented in src/assessment/feedback.py)
FINAL_FEEDBACK_MODE = "aggregate_only"
FEEDBACK_MODES = ("aggregate_only", "full")

# Identifiers
SKILL_IDS = ("variables_types", "conditionals", "loops")
TOPIC_IDS = ("TOP01", "TOP02", "TOP03")
LESSON_IDS = tuple(f"LES{str(i).zfill(3)}" for i in range(1, 10))
EXERCISE_IDS = tuple(f"EX{str(i).zfill(3)}" for i in range(1, 13))
DIAGNOSTIC_QUESTION_IDS = tuple(f"DG{str(i).zfill(3)}" for i in range(1, 10))
PRACTICE_QUESTION_IDS = tuple(f"PR{str(i).zfill(3)}" for i in range(1, 19))
FINAL_QUESTION_IDS = tuple(f"FN{str(i).zfill(3)}" for i in range(1, 13))

ASSESSMENT_IDS = {
    "diagnostic": "DIAG001",
    "practice": tuple(f"PRAC{str(i).zfill(3)}" for i in range(1, 19)),
    "final": "FINAL001",
}
DIAGNOSTIC_ASSESSMENT_ID = "DIAG001"
FINAL_ASSESSMENT_ID = "FINAL001"

LEARNING_OUTCOME_ID = "LO-01"
CURRICULUM_ID = "PYTHON001"

PREREQUISITES = {
    "variables_types": [],
    "conditionals": ["variables_types"],
    "loops": ["variables_types", "conditionals"],
}
