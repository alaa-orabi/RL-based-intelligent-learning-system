# Personalized Learning System — Phase 1

**Contract / schema:** v1.2.0  
**Domain:** Python Fundamentals  
**Delivery scope:** Python curriculum and scoring, learner progress, student simulation, Q-learning with two reward settings, two baselines, held-out evaluation, and the Streamlit student application.

This repository implements Person 1 + Person 2's learning platform, Person 3's simulator, Person 4's tabular Q-learning policy and training workflow, Person 5's alternative policy, baselines and evaluation, and Person 6's student application, final comparison table and two-student demo (see `PERSON_6_HANDOFF.md`).

## 1. Curriculum and learner-state milestones

| Internal milestone | Scope | Status |
|---|---|---|
| 0 | Shared schemas, constants, integration contract | Implemented |
| 1 | Learning outcome, topics, prerequisites, lessons | Implemented |
| 2 | Exercises and diagnostic/practice/final question banks | Implemented |
| 3 | Content validation and student-view security | Implemented |
| 4 | MCQ, numeric, code-trace scoring and per-skill results | Implemented |
| 5 | Mastery, learner state, attempts, retakes, persistence, feedback | Implemented |
| 6 | Prerequisite checks, remedial practice, final unlock, budget termination | Implemented |
| 7 | Progress summary and reusable Streamlit demo dashboard | Implemented |
| 8 | Public API exports, integration tests, documentation | Implemented locally; shared team decisions remain to be confirmed |

## 2. Project contents

- `data/curriculum/`: LO-01, 3 topics, prerequisite map, 9 lessons, 12 exercises.
- `data/assessments/`: 9 diagnostic, 18 practice, and 12 final questions.
- `data/learners/sample_learner.json`: zero-evidence and weak-learner examples.
- `src/content/`: JSON loading, validation, student/internal question views.
- `src/assessment/`: scoring, assessment lookup, verified-submission feedback.
- `src/learner/`: mastery, gaps, learner state, eligibility, persistence.
- `src/progress/`: canonical progress summary.
- `src/rl/`: tabular Q-learning policy, configurable reward, and recommendation adapter.
- `scripts/train_rl_policy.py`: reproducible simulator-based policy training; saves `outputs/main_policy.json`.
- `app/ui/theme.py`, `app/ui/state_manager.py`: shared EdTech SaaS design system, reusable KPI/status components, and cross-page dynamic learner selection & persistence synchronization.
- `app/pages/progress_dashboard.py`: fully dynamic Learner Progress Dashboard (interactive Altair skill mastery & completion charts, knowledge-gap filters, budget indicator, final readiness checklist, filterable history table, and terminated learner handling).
- `app/pages/assessment_demo.py`: interactive Assessment & Scoring Demo (4-tab workspace, prerequisite-gated lessons, student question views for MCQ/numeric/code-trace, step-by-step or all-questions mode, duplicate submission protection, before/after mastery comparisons, gap deltas, and verified feedback).
- `app/main.py`: redesigned Home Page (hero navigation, dynamic curriculum statistics, interactive curriculum roadmap, workflow diagram, current learner overview, and collapsible system rules).
- `src/api.py`: stable public import surface (27 exports) for other team members.
- `integration_contract.md`: shared v1.2.0 contract.

## 3. Setup in VS Code (Windows)

Use **Python 3.11 or newer**. Open the project folder in VS Code, then open **Terminal → New Terminal** and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run:

```cmd
.venv\Scripts\activate.bat
```

## 4. Validate, test, and run

Run from the project root. Both trained policies are included:

```powershell
.\.venv\Scripts\python.exe scripts\validate.py
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Expected validation result: `Valid: True`.  
The automated test suite passes **257 tests** (`0 failed, 0 skipped`), including Streamlit `AppTest` checks on `app/main.py`, `app/pages/progress_dashboard.py`, and `app/pages/assessment_demo.py`, real multipage `AppTest.switch_page` navigation flow checks (Home → Assessment & Scoring Demo → Learner Progress Dashboard → Home), cross-page dynamic Scenarios A–F, strict learner ID validation, persisted feedback recovery, and `completion_attempt_id`-based history classification including pre-completion practice retakes (Streamlit `1.67.0` verified in `.venv`). Demo learner runtime JSON files are stored locally under `.runtime/learner_states/` (gitignored and overridable via `PLS_DEMO_STATE_DIR`).

The targeted grading, simulation parity, and post-final checks can be run with `python -m pytest tests/test_phase1_fixes.py -q`.

## 5. Important learning rules

- Internal scores are normalized `0.0–1.0`; percentages are display-only `0–100`.
- Final pass threshold: `FINAL_PASS_THRESHOLD = 0.70`.
- Mastery uses a Beta-inspired model with prior alpha=1, beta=1 and evidence weight 1.0. A prior-only mastery of 0.5 is **not** demonstrated mastery; display it as `Not yet assessed`.
- Mastery labels: `Weak`, `Developing`, `Proficient`, `Mastered`.
- Normal final unlock: all 9 lessons and at least 2 completed unique exercises per skill. The diagnostic is not required and 70% mastery is not required for this completion-based unlock.
- A practice exercise becomes complete after all of its mapped PRAC question assessments have been submitted once. An aggregate exercise submission may also complete it. The exercise roll-up is counted once; its component questions are not counted again as separate completed exercises.
- Practice retakes are allowed after the associated lesson has been completed. A retake uses a new `attempt_id`, updates evidence, and does not inflate unique activity completion.
- Lesson reviews are passive: do not call `update_learner_state` for a review. Reviews do not add evidence or consume budget.
- Diagnostic and final assessments are single-attempt in the MVP.
- Activity IDs and attempt IDs are different. Use `generate_attempt_id(learner_state)` at the application/API layer; a multi-process production app must serialize ID allocation with a database transaction/lock.
- The activity budget is 60. It counts first lesson completions and every submitted practice-question attempt/retake. Diagnostic, final, passive reviews, page views, and the exercise roll-up are not counted separately. Completing the full 18-question practice bank plus 9 lessons is 27 counted attempts.
- At 60 attempts, no new lessons/practice are offered. If normal final unlock has already been met, the official final remains available; otherwise the learner is terminated. No mastery is artificially increased. A terminated learner may take one `FINAL001` exit evaluation; passing it does not confer official course completion.
- Student-facing question views never contain `correct_answer` or `explanation`. Use `get_student_question(s)` for learners and internal records only inside trusted scoring code.
- Student-submitted Python code is never executed. Code-trace responses are compared as plain values/text.
- `get_feedback()` requires a persisted, verified submission. Save and reload the learner state before requesting feedback. Final feedback is aggregate-only (`question_id` optional for `FINAL001`). Question-level practice feedback requires an individual verified `PRACxxx` submission; aggregate `EXxxx` submissions without `assessment_id` do not fabricate per-question feedback.
- `update_learner_state()` enforces curriculum prerequisites (`PREREQUISITES`, >= 0.70 evidenced mastery), strict `activity_result` validation (rejecting booleans, NaN/inf, out-of-range percentages, and mismatched assessment IDs), and `exit_evaluation` normalization (with or without explicit `assessment_id="FINAL001"`).

## 6. Person 4 RL policy

Train the primary policy with the simulator:

```powershell
.\.venv\Scripts\python.exe scripts\train_rl_policy.py --episodes 3000 --seed 0
```

The saved benchmark uses 3,000 episodes and seed 0 for each reward setting. To try a shorter run, use a separate output path, for example `python scripts/train_rl_policy.py --episodes 500 --seed 0 --output outputs/smoke_policy.json`.

The 3,000-episode command above writes `outputs/main_policy.json`. Reward weights can be changed with
`--reward-mastery-gain`, `--reward-score`, `--reward-newly-completed`,
`--reward-budget-cost`, `--reward-final-pass`, and `--reward-final-fail`.
The shared `RewardConfig` and `train_q_learning` API are in `src/rl/`; policy
selection filters to simulator/application eligibility and never sees hidden
simulator mastery. The Home page displays the selected eligible next activity.
The saved policy includes reproducibility metadata (seed, episodes, profiles,
hyperparameters, reward weights, and training metrics). See
`PERSON_4_HANDOFF.md` for Person 5/6 integration instructions, safe policy
loading, and optional canonical skill-goal prioritisation.

## 7. Main public API

Import from `src.api`:

```python
from src.api import (
    get_topics, get_learning_outcome, get_lessons, get_exercises,
    get_student_question, get_student_questions, get_assessment_questions,
    score_answer, score_assessment, score_assessment_by_id,
    initialize_learner_state, generate_attempt_id, update_learner_state,
    identify_gaps, check_eligibility, get_eligible_activities,
    save_learner_state, load_learner_state, get_feedback,
    generate_progress_summary,
)
```

### Consumption instructions for Person 3 (Student Simulator)

1. Import content, scoring, state, and eligibility functions from `src.api` (do not duplicate the content bank or scoring/eligibility formulas). Pass `PREREQUISITES` from `src.common.constants` or omit `prerequisite_map` to use the canonical defaults.
2. Read internal questions (`get_questions()` / `get_internal_question()` / `get_assessment_questions(aid, student_view=False)`) inside the simulator only to generate simulated student answers; keep simulated mastery values internal to the simulator.
3. For each simulated episode: initialize with `initialize_learner_state()`, check available actions with `get_eligible_activities()` / `check_eligibility()`, generate an attempt ID with `generate_attempt_id(state)`, score answers with `score_assessment_by_id()`, and apply transitions with `update_learner_state()`.
4. Use `identify_gaps()` and `generate_progress_summary()` to inspect learner state and check stopping conditions (`course_completed`, `learning_status == "terminated"`, or `final_assessment is not None`).

`update_learner_state()` accepts:

```python
update_learner_state(
    learner_state,
    activity_id,
    attempt_id,
    activity_type,
    activity_result=None,
    assessment_id=None,
    submitted_answers=None,
)
```

For a single practice-question submission, pass the parent exercise as `activity_id` (for example `EX001`) and its assessment as `assessment_id` (for example `PRAC001`). The legacy form using `activity_id="PRAC001"` is also accepted and normalized to its parent exercise.

## 8. Verified feedback workflow

```python
attempt_id = generate_attempt_id(state)
state = update_learner_state(..., attempt_id=attempt_id, submitted_answers=answers)
save_learner_state(state, "data/learners/STU001_state.json")
persisted_state = load_learner_state("data/learners/STU001_state.json")
feedback = get_feedback(
    learner_id="STU001",
    assessment_id="PRAC001",
    attempt_id=attempt_id,
    question_id="PR001",
    submission_store=persisted_state,
)
```

An in-memory state that has not been saved and reloaded is not accepted as an authoritative persisted submission store. Final assessment feedback contains only aggregate results and never exposes individual final answers or explanations.

## 9. Method limitations

The mastery estimate is a transparent heuristic, not a calibrated probability. It treats evidence events equally and does not model question difficulty, recency, guessing, discrimination, or inter-skill dependencies. Thresholds and prerequisite structure require educator/team confirmation.

## 10. Open team confirmations

The code uses the documented v1.2.0 defaults, but these decisions remain visible for team confirmation:

1. Prerequisite map: Variables → Conditionals → Loops.
2. Activity budget of 60 and coordination of termination/exit evaluation with Persons 3–6.
3. Whether the full 12-exercise bank is mandatory, beyond the 2 completed exercises per skill final-unlock minimum.
4. Exercise mapping oddity: `EX003 → LES002` (kept as supplied; do not silently move it).
5. Attempt-ID allocation in a concurrent production application (the local helper is sequential for a single state record).
6. Person 5's consumption of learner state and eligible activities.
7. Final aggregate-only feedback and practice/diagnostic feedback policy.

These are integration decisions, not reasons to duplicate the current implementation or redesign the architecture.
