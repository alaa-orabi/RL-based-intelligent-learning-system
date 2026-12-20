# Integration Contract
## Personalized Learning Path Recommendation Through Adaptive Decision-Making
### Person 1 + Person 2: Curriculum, Assessment, Learner State, Eligibility, and Progress

**Contract version:** 1.2.0
**Schema version:** 1.2.0
**Status:** v1.2.0 implemented locally for Person 1 + Person 2; shared integration decisions remain subject to team confirmation
**Supersedes:** v1.0.0 (879 lines, downloaded 2026-11-28 — superseded, do not use)
and v1.1.0 (generated in ChatGPT chat 2026-11-28, download failed — superseded,
no local file exists). This v1.2.0 document was reconstructed locally from the
latest approved requirements and is the authoritative contract.

---

## Changelog

### v1.2.0 (2026-11-28) — breaking changes from v1.1.0
- `SCHEMA_VERSION` 1.1.0 → **1.2.0**.
- Reviews and retakes: lessons may be reviewed (`ALLOW_LESSON_REVIEWS = True`);
  practice retakes allowed (`ALLOW_PRACTICE_RETAKES = True`); diagnostic and
  final remain single-attempt (`ALLOW_DIAGNOSTIC_RETAKE = False`,
  `ALLOW_FINAL_RETAKE = False`). The old global `ALLOW_RETAKES = False` is
  retained only for compatibility and is NOT authoritative.
- `activity_id` separated from `attempt_id`. Attempt IDs use the format
  `ATT-{learner_id}-{sequence}` (e.g. `ATT-learner_001-0001`). Duplicate
  attempt (same `attempt_id` twice) raises `DuplicateAttemptError`.
  `completed_activities` counts UNIQUE activities only; `attempt_history`
  counts every attempt.
- Exercise / practice / assessment mapping defined exactly (§18):
  EX001–EX012 → PR001–PR018 → PRAC001–PRAC018 (one PR question per PRAC).
- RL activity IDs defined and distinguished from content IDs (§18):
  `ACT-L-LES001..009`, `ACT-E-EX001..012`, `ACT-P-PRAC001..018`.
- Termination rule defined (§14): `MAX_LEARNING_ACTIVITY_ATTEMPTS = 60`,
  counted attempts, baseline path 27, exit evaluation `FINAL001` once in
  `exit_evaluation` mode. No artificial mastery increase, ever.
- Feedback protection (§15): `get_feedback()` requires a verified submission
  (10 checks); final feedback is aggregate-only
  (`FINAL_FEEDBACK_MODE = "aggregate_only"`), even after submission.
- `update_learner_state` signature extended with `attempt_id` and
  `submitted_answers` (§12).
- New error: `SubmissionNotVerifiedError`. `DuplicateActivityError` retained
  for retakes where they are not allowed.
- Feedback test naming resolved: `tests/test_feedback_security.py` covers the
  `get_feedback()` specification; `tests/test_question_view_security.py`
  covers the student-facing question view.

### v1.1.0 (2026-11-28) — superseded
Lesson support in `update_learner_state`; standardized status values;
LO-01 rewritten (option a); answer-key protection via student/internal views;
`FINAL_PASS_THRESHOLD = 0.70` replacing `FINAL_ASSESSMENT_PASS_THRESHOLD`;
`has_evidence` / `mastery_status = None` / "Not yet assessed";
assessment IDs DIAG001 / PRAC001–PRAC018 / FINAL001; `ALLOW_RETAKES = False`.

### Implementation clarification (2026-11-28; schema version remains 1.2.0)
- The implementation uses `activity_id = EXxxx` for a practice exercise and
  `assessment_id = PRACxxx` for one constituent question assessment. The
  legacy form `activity_id = PRACxxx` is accepted and normalized to its
  parent exercise. `completed_activities` stores unique completed lessons,
  exercises, diagnostic, and final activities; `attempt_history` stores each
  submission attempt.
- An exercise is marked complete when all of its mapped PRAC assessments have
  been submitted once, or when a trusted caller submits one aggregate scored
  exercise result. The exercise roll-up is counted once; PRAC questions are
  not separately counted as completed exercises.
- The 60-attempt budget counts first lesson completions and each submitted
  practice-question attempt/retake. It does not separately count the exercise
  roll-up. The full-bank baseline is 9 lesson completions + 18 first practice
  question submissions = 27 counted attempts. Diagnostic, final, passive
  reviews, page views, and feedback reads do not consume the budget. Once 60
  attempts are used, no new lessons/practice are offered; if the final was
  already unlocked it remains available, otherwise the learner is terminated.
- `generate_attempt_id(learner_state)` is provided as a sequential helper for
  a single learner-state writer. Concurrent production writers must serialize
  allocation with a database transaction or lock.
- `save_learner_state` writes atomically. `get_feedback` accepts only a
  persisted state/store returned after save + load, with matching attempt and
  submission records. Final feedback remains aggregate-only.
- Phase 0–8 implementation has been completed locally and tested. The
  remaining open decisions in §23 still require team confirmation before
  dependent Persons 3–6 integration is considered final.

### v1.0.0 (2026-11-28) — superseded, do not use
First complete contract. Superseded by v1.1.0 and v1.2.0.

---

## 1. Purpose

This document defines the shared data schemas, public Python interfaces,
error behaviour, and integration boundaries for Tasks 1 and 2. It is the
source of truth for Persons 3, 4, 5, and 6 when consuming the content bank,
scoring functions, learner-state logic, eligibility logic, and progress
summary. Person 1 + Person 2 own these interfaces. Consumers must not
independently reimplement or silently change the logic.

## 2. Scope and Ownership

### Person 1 + Person 2 own
- Curriculum and prerequisite definitions.
- Lessons and exercise bank.
- Diagnostic, practice, and final question banks.
- Content loading and validation.
- Answer and assessment scoring.
- Mastery estimation.
- Knowledge-gap identification.
- Learner-state initialization, updates, and persistence.
- Activity eligibility, reviews, and retakes.
- Termination and exit-evaluation specification.
- Progress summary.
- Reusable Streamlit progress dashboard (demo only).
- This contract and its tests.

### Out of scope
- Student simulator and simulated learner profiles (Person 3).
- RL algorithm, policy training, reward design, RL environment, and
  recommendation selection (Person 4).
- Alternative-policy training and evaluation setup (Person 5).
- Final student application and its application-level UI integration (Person 6).
- Unrestricted execution of student code.
- Paid services, hosted databases, or cloud APIs.

## 3. Versioning

Stateful, scored, and summary public objects include:

```json
{ "schema_version": "1.2.0" }
```

Specifically, `LearnerState`, `ProgressSummary`, `score_answer()`, `score_assessment()`, `score_assessment_by_id()`, and the `persistence` marker carry `"schema_version": "1.2.0"`. Lightweight read-only content records (`Topic`, `Lesson`, `Exercise`, `StudentQuestionView`) and sub-records (`SkillState`, `Gap`, `Feedback`) omit redundant per-item `schema_version`.

Schema version is defined in `src/common/constants.py`:

```python
SCHEMA_VERSION = "1.2.0"
```

Consumers must not assume compatibility with an unknown schema version.
The persistence loader raises `ValueError` for unsupported versions.

A breaking public API or schema change requires:
1. Updating this contract.
2. Updating `src/api.py`.
3. Updating tests.
4. Informing Persons 3, 4, 5, and 6 before merging.

## 4. Curriculum

### 4.1 Domain and learning outcome
Domain: **Python Fundamentals**.

LO-01 (exact):
> By the end of the learning experience, the learner will be able to identify
> Python variables and data types, interpret conditional statements, trace
> loops, and predict the results of small, structured Python programs.

Observable behaviours — the student must demonstrate the ability to:
1. Identify variable names, values, and data types in small Python examples.
2. Predict the result of a conditional statement for given input values.
3. Predict the result of a loop, including the number of iterations and final
   variable values.
4. Trace a short program combining variables, conditional statements, and
   loops and predict its final output.
5. Identify errors in variable assignment or conditional/loop logic in a
   short program fragment.

Measurement: LO-01 is measured by the final assessment only
(`FINAL001`, 12 questions: 4 Variables, 4 Conditionals, 4 Loops;
4 MCQ + 4 numeric + 4 code-trace). It does **not** measure code
construction; LO-01 was rewritten to match MCQ, numeric, and code-trace
assessment (option a). Final reporting includes total earned points, total
possible points, overall percentage, per-skill score, completion status,
and pass/fail status. The final measures the outcome independently from
the learner's previous mastery estimate.

### 4.2 Topics and prerequisite map
| Topic | Skill | Difficulty | Prerequisites |
|---|---|---|---|
| TOP01 Variables and Data Types | `variables_types` | 1 | — |
| TOP02 Conditional Statements | `conditionals` | 2 | `variables_types` |
| TOP03 Loops | `loops` | 3 | `variables_types`, `conditionals` |

```json
{ "variables_types": [], "conditionals": ["variables_types"],
  "loops": ["variables_types", "conditionals"] }
```

**Explicit curriculum assumption:** this prerequisite map is a proposed
assumption. It must be confirmed by the Project Owner, team, or educator
before being treated as final. It is recorded as pending in
`data/curriculum/prerequisites.json`.

### 4.3 Content quantities
Topics 3; lessons 9 (LES001–LES009, 3 per topic); exercises 12
(EX001–EX012); diagnostic questions 9 (DG001–DG009, 3 per skill);
practice questions 18 (PR001–PR018, 6 per skill); final questions 12
(FN001–FN012, 4 per skill). Total assessment questions 39.
Separate physical files: `data/assessments/diagnostic_questions.json`,
`practice_questions.json`, `final_questions.json`. No question ID or exact
question content (text + code) is reused across banks.

## 5. Shared Content Schemas

### 5.1 Topic
```json
{ "topic_id": "TOP01", "name": "Variables and Data Types",
  "skill_id": "variables_types",
  "description": "Understanding variables, assignment, and basic Python data types.",
  "difficulty": 1, "prerequisites": [],
  "learning_objectives": ["Define and assign variables",
    "Identify basic Python data types", "Perform basic type conversions"] }
```
Required: `topic_id`, `name`, `skill_id`, `description`, `difficulty`,
`prerequisites`, `learning_objectives`. Difficulty is an integer 1, 2, or 3.

### 5.2 Lesson
```json
{ "lesson_id": "LES001", "topic_id": "TOP01", "skill_id": "variables_types",
  "title": "Introduction to Variables", "difficulty": 1,
  "estimated_minutes": 10,
  "learning_objectives": ["Define and assign variables"],
  "content": "A variable is a named location used to store a value.",
  "examples": [{ "code": "age = 22",
    "explanation": "The variable age stores the integer value 22." }],
  "related_exercises": ["EX001"] }
```
Required: `lesson_id`, `topic_id`, `skill_id`, `title`, `difficulty`,
`estimated_minutes`, `learning_objectives`, `content`, `examples`,
`related_exercises`.

### 5.3 Exercise
```json
{ "exercise_id": "EX001", "topic_id": "TOP01", "skill_id": "variables_types",
  "lesson_id": "LES001", "title": "Identify the Data Type",
  "description": "Determine the data type of the given variable.",
  "difficulty": 1, "activity_type": "practice",
  "question_ids": ["PR001", "PR002"], "estimated_minutes": 5,
  "tags": ["variables", "data types"],
  "completion_criteria": { "minimum_score": null } }
```
Every normal practice exercise must reference its associated lesson through
`lesson_id`. Completion counts on submission; no minimum score is required
for completion.

### 5.4 Question (internal record — contains the answer key)
```json
{ "question_id": "DG001", "assessment_type": "diagnostic",
  "topic_id": "TOP01", "skill_id": "variables_types", "difficulty": 1,
  "question_type": "mcq",
  "question_text": "What is the data type of x?",
  "code": "x = 10",
  "options": ["String", "Integer", "Float", "Boolean"],
  "correct_answer": "Integer", "points": 1,
  "explanation": "10 is an integer.", "tags": ["variables", "data types"] }
```
Valid `assessment_type`: `diagnostic`, `practice`, `final`.
Valid `question_type` in the MVP: `mcq`, `numeric`, `code_trace`.
Code-trace records use the internal `output_type` field (`text` or `number`). Text output preserves case and internal spacing; numeric outputs accept equivalent decimal representations.
Points are positive; in this content bank points equal difficulty
(1 for difficulty 1, 2 for difficulty 2, 3 for difficulty 3).

### 5.5 StudentQuestionView (student-facing — NO answer key)
```json
{ "question_id": "DG001", "assessment_type": "diagnostic",
  "skill_id": "variables_types", "difficulty": 1,
  "question_text": "What is the data type of x?",
  "question_type": "mcq",
  "options": ["String", "Integer", "Float", "Boolean"], "points": 1 }
```
Fields: `question_id`, `assessment_type`, `skill_id`, `difficulty`,
`question_text`, `question_type`, `options` (MCQ only),
`code_snippet` (included whenever the question contains contextual code,
regardless of `question_type` — MCQ, numeric, or code-trace), `points`.
It NEVER contains `correct_answer` or `explanation`. See §16.

### 5.6 SkillState / LearnerState
```json
{ "alpha": 1.0, "beta": 1.0, "mastery": 0.5, "evidence_count": 0,
  "has_evidence": false, "mastery_status": null }
```
Initial skill state (zero evidence): alpha 1.0, beta 1.0, mastery 0.5
(Beta prior mean only — NOT demonstrated mastery), evidence_count 0,
`has_evidence: false`, `mastery_status: null`, display "Not yet assessed".
After the first evidence, `mastery_status` is computed from mastery.
LearnerState fields: `schema_version`, `learner_id`, `curriculum_id`,
`skills` (per-skill SkillState), `completed_lessons`, `completed_exercises`,
`completed_practice_assessments`, `completed_activities` (UNIQUE activities
only), `activity_history`, `attempt_history`, `assessment_attempts`,
`submission_records`, `learning_attempt_count`, `learning_status`,
`course_completed`, `persistence` (set by save/load),
(`"active"` | `"terminated"`), `termination_reason`,
`terminated_at` (ISO timestamp or null), `final_assessment`,
`last_activity_at`.

### 5.7 Attempt / Submission / ActivityResult / Gap / Feedback
- `Attempt`: `attempt_id` (`ATT-{learner_id}-{sequence}`),
  `activity_id`, `learner_id`, `activity_type`, `assessment_id` (or null),
  `status` (`"submitted"` | `"rejected_duplicate"`),
  `submitted_answers`, `created_at`.
- `Submission`: `attempt_id`, `learner_id`, `assessment_id`,
  `status: "submitted"`, `answers`, `persisted: true`.
- `ActivityResult`: `skill_scores` (normalized 0.0–1.0 per skill; diagnostic
  and final assessments cover all three skills in `SKILL_IDS`), `score`,
  `normalized_score` (canonical normalized 0.0–1.0 score), `percentage`
  (0–100 display), `passed` (`bool | None`; required `bool` for final),
  `assessment_id` (`str | None`), `assessment_mode` (`"official_final" |
  "exit_evaluation"`, final only); `score_assessment()` also returns
  `schema_version`, `assessment_type`, `total_earned_points`,
  `total_max_points`, `question_results`, and `skill_results`.
- `Gap`: `skill_id`, `mastery`, `has_evidence`, `severity`
  (`"high"` | `"medium"`), `status`, `reason` (e.g. `"no evidence"`).
- `Feedback`: per-question `{question_id, correct, correct_answer,
  explanation}` (practice/diagnostic only, after verified submission);
  final aggregate `{assessment_id, score, percentage, passed,
  skill_summary}` — see §15.

## 6. Constants (`src/common/constants.py`)

```python
SCHEMA_VERSION = "1.2.0"
MASTERY_PRIOR_ALPHA = 1.0
MASTERY_PRIOR_BETA = 1.0
MASTERY_EVIDENCE_WEIGHT = 1.0
PREREQUISITE_MASTERY_THRESHOLD = 0.70
MASTERY_THRESHOLD_WEAK = 0.40
MASTERY_THRESHOLD_DEVELOPING = 0.70
MASTERY_THRESHOLD_PROFICIENT = 0.85
FINAL_PASS_THRESHOLD = 0.70
FINAL_ASSESSMENT_UNLOCK_MODE = "completion_based"
MINIMUM_PRACTICE_PER_SKILL = {"variables_types": 2, "conditionals": 2, "loops": 2}
MAX_LEARNING_ACTIVITY_ATTEMPTS = 60
ALLOW_LESSON_REVIEWS = True
ALLOW_PRACTICE_RETAKES = True
ALLOW_DIAGNOSTIC_RETAKE = False
ALLOW_FINAL_RETAKE = False
ALLOW_RETAKES = False  # deprecated global flag; per-activity flags above are authoritative
FINAL_FEEDBACK_MODE = "aggregate_only"
```

Mastery status labels — exactly: **Weak** 0.00–0.39, **Developing**
0.40–0.69, **Proficient** 0.70–0.84, **Mastered** 0.85–1.00.
Exactly 0.70 = Proficient; exactly 0.85 = Mastered. No other spellings.

## 7. Content Bank API (`src/content/content_bank.py`, via `src/api.py`)

```python
def get_topics() -> list[dict]
def get_lessons(skill_id: str | None = None) -> list[dict]
def get_exercises(skill_id: str | None = None) -> list[dict]
def get_questions(assessment_type: str) -> list[dict]
def get_internal_question(question_id: str) -> dict
def get_student_question(question_id: str) -> dict
def get_student_questions(assessment_type: str) -> list[dict]
```
- `get_questions(assessment_type)`: internal records, for the scoring
  system and Person 3's simulator ONLY. Unknown type raises `ValueError`.
- `get_internal_question(question_id)`: full internal record including
  the answer key. Unknown ID raises `ValueError`.
- `get_student_question(s)`: student-facing views (§5.5). Unknown ID/type
  raises `ValueError`. If a student view ever contained the answer key,
  `validate_student_payload` fails and the function raises `ValueError`.

## 8. Content Validation API (`src/content/validator.py`)

```python
def validate_content(topics: list[dict], lessons: list[dict],
    exercises: list[dict], questions: dict[str, list[dict]],
    prerequisite_map: dict[str, list[str]]) -> dict
# Returns {"valid": bool, "errors": [{"code", "message"}], "warnings": []}
def validate_student_payload(payload) -> dict
# Returns {"valid": bool, "errors": [{"code", "message"}]}
```
Checks enforced: required fields; IDs globally unique; valid topic/skill;
difficulty 1–3; valid prerequisites, no self-dependency, no cycles;
assessment type matches its bank; MCQ answer in options; points > 0;
no missing lesson/exercise references; every practice question belongs
to exactly one exercise; no exact question content (text + code) reused
across banks. Validation does not raise for ordinary content errors;
malformed input types may raise `TypeError`.
`validate_student_payload` fails with code `ANSWER_KEY_LEAKED` if a
student-facing payload contains `correct_answer` or `explanation`.

## 9. Scoring and Pass Rule

```python
def score_answer(question: dict, student_answer: str | int | float | None) -> dict
def score_assessment(questions: list[dict],
    student_answers: dict[str, str | int | float | None]) -> dict
```
- `score_answer` returns `{schema_version, question_id, skill_id, correct,
  earned_points, max_points, score}` where `score` is normalized 0.0–1.0.
  MCQ labels use case-insensitive matching, numeric answers use decimal equality, and textual code-trace outputs preserve case and internal spacing
  (e.g. numeric "7" and "7.0" are both correct).
- `score_assessment` returns total earned/max points, normalized score,
  percentage, per-question results, and per-skill scores. Empty assessment
  raises `ValueError("Assessment must contain at least one question")`.
- `score_answer` called with a student view (no `correct_answer`) raises
  `ValueError("Internal question record required for scoring")`.
- **Pass rule:** canonical internal score is normalized 0.0–1.0; display
  is percentage 0–100 (`normalized * 100`). `passed = normalized_score >=
  FINAL_PASS_THRESHOLD` with `FINAL_PASS_THRESHOLD = 0.70` (70% display).
  Examples: 9/12 = 0.75 / 75% → passed True; 8/12 = 0.666… / 66.67% →
  passed False; exactly 0.70 passes, 0.699… fails.
- **Security:** code-trace questions use safe answer comparison only.
  Never `eval(student_code)`, never `exec(student_code)`, never
  `subprocess`, never execute unrestricted student-submitted Python code.

## 10. Mastery

Beta-inspired evidence model, per skill: maintain alpha, beta, mastery,
evidence count. Initialize alpha = 1, beta = 1; initial mastery
M = 1 / (1 + 1) = 0.5 (prior mean only). After an activity with normalized
score r: `alpha_new = alpha_old + w * r`, `beta_new = beta_old + w * (1 - r)`,
where `w = MASTERY_EVIDENCE_WEIGHT` (default 1.0, configurable).
Mastery: `M = alpha / (alpha + beta)`. Scores normalized 0 ≤ r ≤ 1.

```python
def initialize_skill_state() -> dict
# {"alpha": 1.0, "beta": 1.0, "mastery": 0.5, "evidence_count": 0,
#  "has_evidence": False, "mastery_status": None}
def estimate_mastery(alpha: float, beta: float) -> float
def update_mastery(skill_state: dict, activity_score: float,
                   weight: float = MASTERY_EVIDENCE_WEIGHT) -> dict
```
`estimate_mastery` raises `ValueError` for alpha/beta ≤ 0 and `TypeError`
for non-numeric inputs. `update_mastery` requires 0 ≤ score ≤ 1.

Limitations (document in README/methodology): treats all activities
equally; does not weight difficulty or recency; prior alpha=1 beta=1;
moves relatively slowly; heuristic estimate, not a true calibrated
probability; no question discrimination/guessing; no dependencies
between skills.

## 11. Knowledge Gaps

```python
def identify_gaps(learner_state: dict,
                  threshold: float = PREREQUISITE_MASTERY_THRESHOLD) -> list[dict]
```
Returns gaps sorted weakest first. Severity: mastery < 0.40 → high;
0.40–0.69 → medium; ≥ 0.70 → no major gap. A zero-evidence skill is a gap
by default (`has_evidence` False → gap, regardless of mastery 0.5),
with `reason: "no evidence"`. Missing skill raises
`ValueError("Learner state is missing skill: <id>")` — never silently
assume mastery 0.5. Gap identification does NOT choose the next activity;
that belongs to the RL policy (Person 4).

## 12. Learner State

```python
def initialize_learner_state(learner_id: str, curriculum_id: str,
                             skill_ids: list[str]) -> dict
def update_learner_state(
    learner_state: LearnerState,
    activity_id: str,
    attempt_id: str,
    activity_type: Literal["lesson", "exercise", "diagnostic", "practice", "final"],
    activity_result: ActivityResult | None = None,
    assessment_id: str | None = None,
    submitted_answers: dict | None = None,
) -> LearnerState
```
- `"exercise"` is retained only as a deprecated alias for `"practice"`;
  new code must use `"practice"`.
- **Lesson:** records `lesson_id` in `completed_lessons` and `activity_id`
  in `completed_activities`, updates `last_activity_at`, and enforces
  curriculum prerequisites (`PREREQUISITES`, evidenced mastery >= 0.70)
  by delegating to `check_eligibility()`. It does NOT update
  alpha/beta/mastery/evidence_count unless `activity_result` contains
  `skill_scores`. If `activity_result` is None or has no `skill_scores`:
  lesson completion only, no mastery evidence, no alpha/beta change, no
  scoring attempt.
  Example: `update_learner_state(state, "LES001", "ATT-STU001-0001",
  "lesson", activity_result=None)`.
- **Diagnostic / practice / final:** score, update mastery per skill
  (skill-level scores, not the overall percentage), record completion.
  Diagnostic (`DIAG001`) and final (`FINAL001`) span all three curriculum
  skills and require `skill_scores` for every skill in `SKILL_IDS`.
  `update_learner_state()` validates all `activity_result` fields (rejecting
  booleans, `NaN`/`inf`, out-of-range scores/percentages, mismatched
  `assessment_id`, and inconsistent `passed` flags) before mutating state.
  Final also records `final_assessment` and `course_completed`.
- **Eligibility & state synchronization:** `update_learner_state()` enforces
  lesson prerequisites via `check_eligibility()` and shares
  `final_unlock_requirements_met()` with `src/learner/eligibility.py` so
  eligibility and state transitions never apply contradictory rules.
- Unknown `activity_type` raises `ValueError("Unknown activity_type: <value>")`.
- `assessment_id` is meaningful only for diagnostic/practice/final; it is
  ignored for a lesson and must not be passed for a lesson.
- **Duplicate attempt:** if the same `attempt_id` has already been
  processed, raise `DuplicateAttemptError` and change nothing
  (no mastery, history, or counter change). See §13.
- `activity_result` must include skill-level scores for scored activities.
- `completed_exercises` stores unique EX IDs; `completed_practice_assessments`
  stores unique PRAC IDs submitted at least once. A multi-question exercise is
  completed only when all mapped PRAC assessments are submitted, unless the
  caller submits one aggregate scored exercise result.
- `activity_history` stores one record per uniquely completed activity;
  `attempt_history` stores every attempt, including practice retakes.

### Persistence
```python
def save_learner_state(learner_state: dict, file_path: str) -> None
def load_learner_state(file_path: str) -> dict
```
File not found → `FileNotFoundError`; invalid JSON → `ValueError`;
invalid schema → `ValueError`; unsupported schema version → `ValueError`.

## 13. Activity IDs, Attempt IDs, Reviews, and Retakes

### 13.1 Identifiers

```python
def generate_attempt_id(learner_state: dict) -> str
```
The helper returns the next sequential `ATT-{learner_id}-{sequence}` value
based on the current state. It is suitable for one writer; concurrent
production writers must allocate IDs transactionally or under a lock.
| Kind | IDs |
|---|---|
| Lessons | LES001–LES009 |
| Exercises | EX001–EX012 |
| Diagnostic questions | DG001–DG009 |
| Practice questions | PR001–PR018 |
| Final questions | FN001–FN012 |
| Assessments | DIAG001 (9 diagnostic), PRAC001–PRAC018 (one per practice question), FINAL001 (12 final) |

- `activity_id` = the unique activity (e.g. `LES001`, `EX001`, `DIAG001`,
  `FINAL001`). For a practice question, the canonical activity is its parent
  exercise (`EXxxx`); `assessment_id` identifies the individual `PRACxxx`.
  Legacy callers may pass `PRACxxx` as `activity_id`; the state layer maps it
  to its parent exercise.
- `attempt_id` = one submission of an activity, format
  `ATT-{learner_id}-{sequence}`, e.g. `ATT-learner_001-0001`, generated by
  the application/simulator caller (Person 6 in the student application,
  Person 3 in the simulator) via `generate_attempt_id(learner_state)`
  immediately before calling `update_learner_state()`, unique per learner,
  sequential (and serialized under concurrent writes).
- `completed_activities` counts UNIQUE activities only.
  `attempt_history` counts every attempt. `activity_history` records unique
  completion and stores the attempt that completed the activity.

### 13.2 Review vs retake
- **Review** = passive revisit of a completed lesson. No new attempt,
  no mastery evidence, no budget cost. Lessons may be reviewed after
  completion and remain completed (`ALLOW_LESSON_REVIEWS = True`).
- **Retake** = a new scored submission: new `attempt_id`, same
  `activity_id`, counts against the activity budget (§14), does NOT
  increase the unique completion count.
- **Practice / exercises:** retakes allowed (`ALLOW_PRACTICE_RETAKES = True`)
  after the associated lesson has been completed at least once, even if
  mastery < 0.70. Remedial practice in a prerequisite skill remains
  available. No artificial mastery increase. A learner is never
  permanently blocked by one failure.
- **Diagnostic and final:** single-attempt only in the MVP
  (`ALLOW_DIAGNOSTIC_RETAKE = False`, `ALLOW_FINAL_RETAKE = False`).
  A retake attempt raises `DuplicateActivityError` (and, for a repeated
  submission of the same attempt, `DuplicateAttemptError`); state must
  not change.
- `activity_id` for practice is the parent exercise `EXxxx`; `assessment_id`
  is the individual question assessment `PRACxxx`. For legacy callers, a
  `PRACxxx` activity ID is accepted and mapped to its parent exercise.
- A practice attempt increments the learning-attempt budget once. The
  exercise roll-up is not counted separately. First completion of each lesson
  increments the budget once; passive lesson review, diagnostic, final,
  page views, and feedback reads do not.
- Future extension: a per-activity retake policy (config flag, what
  changes in state/eligibility/tests) must be designed with Persons 3–6
  and recorded in a new contract version. The `ALLOW_RETAKES` global
  flag is deprecated and is not authoritative in v1.2.0.

## 13.3 Eligibility API

```python
def check_eligibility(activity: dict, learner_state: dict,
    prerequisite_map: dict, lessons: list[dict], unlock_rules: dict) -> bool
def get_eligible_activities(activities: list[dict], learner_state: dict,
    prerequisite_map: dict, lessons: list[dict], unlock_rules: dict) -> list[dict]
```
- Diagnostic is available from the start and does not require mastery or a
  completed lesson; it is single-attempt.
- A new lesson requires each prerequisite skill to have evidence and mastery
  at or above `PREREQUISITE_MASTERY_THRESHOLD`. A completed lesson can be
  passively reviewed; the caller must not create an attempt for a review.
- Practice is available after its associated lesson is completed, even when
  mastery is below 0.70. This keeps remedial practice available and prevents
  mastery deadlocks. Practice retakes use new attempt IDs.
- Completion-based final unlock requires all nine lessons and at least two
  unique completed exercise IDs per skill. It does not require diagnostic
  completion or 70% mastery. `get_eligible_activities` returns the supplied
  activity records that pass the rules, with `eligibility_mode` set to `new`,
  `review`, `retake`, or `exit_evaluation`.
- At the attempt limit, no new lessons/practice are offered. If normal final
  unlock was already met, the official final remains eligible. A terminated
  learner receives only the single `FINAL001` exit evaluation.

## 14. Termination and Exit Evaluation

- Budget: `MAX_LEARNING_ACTIVITY_ATTEMPTS = 60` counted attempts.
- **Counted (1 each):** first lesson completion and each submitted
  practice-question attempt/retake. Exercise completion is a unique roll-up
  after its mapped PRAC assessments are submitted and is not separately
  added to the budget.
- **Not counted:** passive review, diagnostic, final, opening pages,
  reading feedback, dashboard.
- Baseline path: 27 counted (9 lesson completions + 18 first submissions
  across the full practice-question bank), leaving 33 for remediation.
  An exercise is a roll-up of its mapped PRAC questions and is not counted
  again as a separate submission. The 2-practice-per-skill final-unlock
  minimum counts distinct completed exercise IDs, not raw question attempts.
- Termination rule:
  `terminated = (learning_attempt_count >= 60 AND NOT final_unlock_requirements_met)`.
  If the final is already unlocked, the budget does NOT terminate the
  learner before taking it. No early termination for low mastery or
  failure. Do NOT artificially increase mastery to unlock activities.
- At termination: `learning_status = "terminated"`,
  `termination_reason = "activity_budget_exhausted"`,
  `terminated_at` = ISO timestamp. Preserve all history, mastery, and
  evidence exactly as they are.
- **Exit evaluation:** a terminated learner may take `FINAL001` exactly
  once in `exit_evaluation` mode (with or without passing explicit
  `assessment_id="FINAL001"` to `update_learner_state()`, since `"final"`
  normalizes `assessment_id` to `FINAL001`). Passing it does NOT confer
  official course completion (`course_completed` remains `False`). Official
  mode is `official_final`. In `ProgressSummary`, `final_unlocked` is `True`
  only when `official_final` is eligible for an active learner, whereas
  `exit_evaluation_available` indicates whether a terminated learner still
  has their single exit evaluation available.
- Progress summary / dashboard for a terminated learner must show:
  "Learning terminated", "Activity budget exhausted",
  "60 / 60 learning attempts used", "Course completion: Incomplete",
  "Exit evaluation: Available", and mastery from actual evidence only.
- Coordination of the termination rule with Persons 3, 4, 5, and 6 is
  **open** — to be confirmed with them (see §23).

## 15. Feedback Protection

```python
def get_feedback(learner_id: str, assessment_id: str, attempt_id: str,
                 question_id: str | None = None,
                 submission_store: dict | None = None) -> dict
```

### 15.1 Verified submission — ALL 10 checks required
1. Learner matches.
2. Assessment matches.
3. Attempt exists.
4. Attempt belongs to the learner.
5. Attempt belongs to that assessment.
6. Attempt status is exactly `"submitted"`.
7. Answers are stored.
8. The question is in the submitted answers.
9. The attempt was not rejected as a duplicate.
10. The record is persisted in the authoritative submission store.

A client `submitted=True` flag is NOT sufficient. The local implementation
requires a state/store saved with `save_learner_state()` and reloaded with
`load_learner_state()` so the persisted marker, attempt history, and submission
record agree. No verified submission → raise `SubmissionNotVerifiedError`;
the error message must NOT contain
the answer, explanation, or correctness.

### 15.2 What feedback may contain
- **Practice / diagnostic, after verified submission:** per-question
  `{question_id, correct, correct_answer, explanation}`. Question-level
  practice feedback requires an individual verified `PRACxxx` practice
  assessment submission (`submitted_answers` persisted); aggregate `EXxxx`
  submissions without an `assessment_id` update mastery and completion but
  do not fabricate per-question feedback records.
- **Final, before submission:** absolutely no feedback.
- **Final, after submission:** aggregate only
  (`FINAL_FEEDBACK_MODE = "aggregate_only"`): overall score, percentage,
  pass/fail, skill summary, completion, general areas. `question_id` may
  be omitted or `None` when requesting `FINAL001` feedback (if supplied, it
  must still match a submitted `FINAL001` question ID). **No individual
  final correct answers or explanations, even after submission.**

## 16. Student / Internal Views and Answer-Key Protection

- Student-facing: `get_student_question(question_id)`,
  `get_student_questions(assessment_type)` — fields per §5.5 only.
  NEVER `correct_answer` or `explanation`.
- Internal: `get_internal_question(question_id)` and
  `get_questions(assessment_type)` — full records, for the scoring system
  and Person 3's simulator only. Never expose to the student-facing UI.
- Person 6 MUST use `get_student_question(s)`; Person 3 uses the
  internal record only.
- `validate_content` fails (`valid=False`, error
  `"Answer key leaked into student-facing question view"`) if any
  student-facing payload contains `correct_answer` or `explanation`
  before submission. New test file: `tests/test_answer_key_protection.py`
  (in this implementation the equivalent coverage lives in
  `tests/test_question_view_security.py` and
  `tests/test_feedback_security.py` — see §21).

## 17. Progress Summary and Dashboard

```python
def generate_progress_summary(learner_state: dict, topics: list[dict],
    lessons: list[dict], exercises: list[dict],
    eligible_activities: list[dict]) -> dict
```
The single progress object Person 6 consumes. Contains: overall mastery
(mean of the three Beta posterior means — do not confuse with the final
score), skill-level mastery and labels, knowledge gaps, activity completion
statistics, unlocked activities, final assessment result. Because a prior-only
0.5 is not demonstrated mastery, consumers should display `Not yet assessed`
when `overall_mastery_has_evidence` is false and use
`evidence_based_overall_mastery` for the evidence-only mean.
`{assessment_id, score, percentage, passed, threshold: 0.70}`.
Zero-evidence skills show `mastery_status: null` and display label
"Not yet assessed". For a terminated learner, show the §14 messages.
Person 2 owns `generate_progress_summary()` and the reusable Streamlit
demo `app/pages/progress_dashboard.py` with
`render_progress_dashboard(progress_summary: dict)`. Display order:
header/curriculum, overall mastery, completed activities, skill progress,
knowledge gaps, activity progress, final assessment result. Person 6
imports or reuses the function; they must not copy the calculation logic.
The demo dashboard is a reference implementation, not the complete
student application.

## 18. Exercise / Practice / Assessment Mapping and RL Activity IDs

Exact mapping (authoritative; see also `data/curriculum/exercises.json`):

| Exercise | Lesson | Skill | Practice questions | Practice assessments |
|---|---|---|---|---|
| EX001 | LES001 | variables_types | PR001, PR002 | PRAC001, PRAC002 |
| EX002 | LES002 | variables_types | PR003, PR004 | PRAC003, PRAC004 |
| EX003 | LES002 | variables_types | PR005 | PRAC005 |
| EX004 | LES003 | variables_types | PR006 | PRAC006 |
| EX005 | LES004 | conditionals | PR007, PR008 | PRAC007, PRAC008 |
| EX006 | LES005 | conditionals | PR009, PR010 | PRAC009, PRAC010 |
| EX007 | LES005 | conditionals | PR011 | PRAC011 |
| EX008 | LES006 | conditionals | PR012 | PRAC012 |
| EX009 | LES007 | loops | PR013, PR014 | PRAC013, PRAC014 |
| EX010 | LES008 | loops | PR015, PR016 | PRAC015, PRAC016 |
| EX011 | LES008 | loops | PR017 | PRAC017 |
| EX012 | LES009 | loops | PR018 | PRAC018 |

Rules: each PRxxx belongs to exactly one exercise and exactly one
practice assessment PRACxxx; each PRAC contains exactly one PR question
(PRAC001 = PR001, …, PRAC018 = PR018).
**Flagged oddity:** EX003 is assigned to LES002, so LES002 has two
exercises (EX002 and EX003). This is the approved mapping as given; it is
flagged here and in the Phase 0–2 completion report, and must be
confirmed with the team (it may be a mapping error — EX003 could have
been intended for LES003).

RL activity IDs (Person 4's action space — NOT content IDs):
- Lessons: `ACT-L-LES001` … `ACT-L-LES009`
- Exercises: `ACT-E-EX001` … `ACT-E-EX012`
- Practice assessments: `ACT-P-PRAC001` … `ACT-P-PRAC018`
An RL activity ID is NOT a question ID, NOT an assessment ID, NOT an
attempt ID, and NOT the bare content ID (`LES001`, `EX001`, `PRAC001`).

## 19. Public API (`src/api.py`) and Per-Person Imports

All public interfaces are exported through `src/api.py`. The current local
implementation includes content, validation, scoring, mastery, gaps, learner
state, persistence, feedback, eligibility, and progress summary. Consumers
must import the shared functions rather than duplicate their calculations.

| Person | Imports from `src.api` | Must NOT |
|---|---|---|
| Person 3 — Simulator | `get_topics, get_learning_outcome, get_lessons, get_exercises, get_questions, get_internal_question, score_answer, score_assessment, score_assessment_by_id, initialize_learner_state, generate_attempt_id, update_learner_state, check_eligibility, get_eligible_activities, identify_gaps, generate_progress_summary` | Create a duplicate content bank; reimplement scoring or eligibility; change curriculum IDs; modify the learner-state schema; leak internal answers to student views |
| Person 4 — RL policy | `initialize_learner_state, update_learner_state, identify_gaps, check_eligibility, get_eligible_activities, generate_progress_summary` | Reimplement mastery/eligibility/scoring; change skill IDs; implement the final unlock independently |
| Person 6 — Final app | `get_topics, get_learning_outcome, get_lessons, get_exercises, get_student_question, get_student_questions, get_assessment_questions, score_answer, score_assessment, score_assessment_by_id, generate_attempt_id, update_learner_state, save_learner_state, load_learner_state, generate_progress_summary, check_eligibility, get_eligible_activities, get_feedback` | Reimplement mastery, gaps, state updates, progress calculations, or final eligibility; create a duplicate progress schema; import `get_questions` / `get_internal_question` or expose internal question records to students |

Integration rules: consistent skill IDs everywhere; unique IDs; scores
normalized 0–1 internally, percentages 0–100 for display; mastery 0–1;
every activity has a skill; every assessment result includes per-skill
scores; learner-state updates must not duplicate previous activity
results; eligibility returns only valid activity IDs; never silently
change a shared function's input/output format.

## 20. Error Handling

| Condition | Result |
|---|---|
| Unknown assessment type / skill / topic / activity ID | `ValueError` |
| Invalid mastery score (outside 0–1) | `ValueError` |
| Incorrect input type | `TypeError` |
| Empty assessment | `ValueError` |
| Invalid JSON | `ValueError` |
| Missing persistence file | `FileNotFoundError` |
| Duplicate activity submission (retake not allowed) | `DuplicateActivityError` |
| Duplicate attempt (same `attempt_id` twice) | `DuplicateAttemptError` |
| No verified submission for feedback | `SubmissionNotVerifiedError` |
| Invalid content bank | validation result `valid=False` |
| Missing learner skill | `ValueError` |
| Unsupported schema version | `ValueError` |
| `score_answer` called with a student view | `ValueError` |

## 21. Tests

Unit: `test_content_validation.py` (schemas, IDs, references, assessment
separation); `test_scoring.py` (MCQ, numeric, code trace, missing answers);
`test_mastery.py` (initialization, updates, boundaries);
`test_gaps.py` (weak-skill detection); `test_eligibility.py` (all activity
rules); `test_progress.py` (progress summary correctness);
`test_state.py` (state initialization, updates, duplicate handling);
`test_schemas.py` (constants, schemas, sample learners, public API exports);
`test_question_view_security.py` (student view omits the answer key);
`test_feedback_security.py` (verified persisted submissions and final
aggregate-only feedback); `test_persistence.py` (atomic save/load and schema
validation).

Integration — `tests/test_integration.py`:
1. Scoring-to-state update. 2. Duplicate activity prevention.
3. Persistence (save → load → equal). 4. Progress summary after a state
   update. 5. Public API compatibility (import `src.api`, signatures match
   via `inspect`, imports do not trigger Streamlit).
6. Eligibility integration (final locked, then unlocked after 9 lessons +
   two unique completed exercises per skill; diagnostic not required; 70% mastery not required).
7. Security (code-like strings treated as text, no execution).
8. Weak learners (STU002 sample: mastery from actual evidence only).
9. Learning deadlocks (weak learner is never permanently blocked;
   remedial practice remains available).
10. Legitimate retakes (new `attempt_id`, same `activity_id`, unique
    completion count unchanged).
11. Duplicate attempts (same `attempt_id` twice → `DuplicateAttemptError`,
    state unchanged).
12. Activity limits (budget 60; baseline 27; termination at 60).
13. Answer-key protection (student view + feedback, see §15/§16).

The integration and unit tests execute the corresponding implementations;
no phase-dependent tests are intentionally skipped in the current suite.

## 22. Implementation Order and Ownership

Implementation status in the current working copy: Phases 0–8 are implemented
for Person 1 + Person 2. The phase exit criteria below remain the acceptance
criteria and are verified by the automated test suite; open team decisions in
§23 still apply to shared integration.

- **Phase 0** — Shared schemas and integration contracts
  (`schemas.py`, `constants.py`, this contract). Exit: Persons 3, 4, 5, 6
  review the contract; skill IDs, API signatures, schemas, and the final
  unlock rule agreed.
- **Phase 1** — Curriculum (LO-01, three topics, prerequisite map,
  learning objectives, unlock requirements). Exit: measurable LO-01,
  three topic definitions, explicit prerequisite assumptions, lesson and
  final requirements documented.
- **Phase 2** — Content bank (9 lessons, 12 exercises, 9 diagnostic,
  18 practice, 12 final questions). Exit: IDs unique, tagged, no reuse,
  exercise–lesson links defined, quantities correct.
- **Phase 3** — Content validation. Exit: valid bank passes, invalid
  bank fails with clear errors. *(Implemented in Phase 0–2 as
  `src/content/validator.py` — validation of the content bank itself.)*
- **Phase 4** — Scoring. Exit: correct/incorrect scoring, empty
  assessment error, per-skill scores, no code execution. Implemented in
  `src/assessment/scoring.py` and `src/assessment/assessment_manager.py`.
- **Phase 5** — Learner state. Exit: diagnostic/practice update state,
  duplicates prevented, state saves/reloads, missing skills explicit.
  Implemented in `src/learner/state.py`, `src/learner/persistence.py`,
  `src/learner/mastery.py`, `src/learner/gaps.py`, and
  `src/assessment/feedback.py`.
- **Phase 6** — Eligibility. Exit: all activity rules tested, exercise
  lesson rule enforced, final unlock follows documented requirements,
  diagnostic needs no prerequisites. Implemented in
  `src/learner/eligibility.py`.
- **Phase 7** — Progress. Exit: dashboard shows correct summary, labels
  match, updates after state change, no duplicate calculations in UI.
  Implemented in `src/progress/summary.py` and
  `app/pages/progress_dashboard.py`.
- **Phase 8** — Integration (`src/api.py`, integration tests, final
  contract review). Exit: public API imports, signatures match, tests
  pass. Implemented locally; integration with Persons 3, 4, 5, and 6
  remains subject to their shared decisions and validation.

## 23. Open Decisions (do not decide silently)

1. Prerequisite map Variables → Conditionals → Loops — educator/team confirmation.
2. Final unlock: completion-based, all 9 lessons, 2 practices/skill, diagnostic not required — Project Owner.
3. Final passing threshold 70% (`FINAL_PASS_THRESHOLD`) — Project Owner.
4. Mastery thresholds 0.40 / 0.70 / 0.85, prerequisite threshold 0.70, evidence weight 1.0 — Team.
5. Activity budget 60 counted attempts — Team (is 60 the right budget?).
6. Are all 12 exercises mandatory, or only the 6 minimum practice activities for the final unlock? — Team.
7. Retake policy: lesson reviews and practice retakes allowed; diagnostic/final single-attempt — Team (confirm the v1.2.0 change).
8. Attempt-ID generation: who generates `ATT-{learner_id}-{sequence}` and guarantees uniqueness/sequence per learner? — Person 6 / Team.
9. Exit evaluation: terminated learner takes FINAL001 once in `exit_evaluation` mode; passing does not confer completion — Persons 3, 4, 5, 6.
10. Final feedback aggregate-only, even after submission — Team / Person 6.
11. Practice/diagnostic feedback content (correct answer + explanation after verified submission) — Team.
12. Exercise–lesson mapping: EX003 → LES002 oddity (LES002 has two exercises) — Team, confirm or correct.
13. Person 5 integration: how the alternative policy consumes the learner state / eligible activities — Person 5.
14. Budget counter: current implementation counts first lesson completions and each practice-question attempt/retake; the exercise roll-up is not separately counted. Confirm this interpretation with the team.
15. Termination coordination with Persons 3, 4, 5, 6 — to be confirmed with them.
16. RL algorithm — Person 4's choice, not in this contract.
