# Implementation Status — Person 1 + Person 2

**Contract/schema:** v1.2.0  
**Working copy:** based on `personalized_learning_system_backup_2026-11-28.zip`; original backup was not modified.

The figures below document the curriculum and learner-state handoff. The current combined project results are in `README.md`.

## Completed phases

- Phase 0: shared schemas, constants, API surface, integration contract.
- Phase 1: LO-01, 3 topics, prerequisite map, 9 lessons.
- Phase 2: 12 exercises; 9 diagnostic, 18 practice, 12 final questions; sample learners.
- Phase 3: content validation and answer-key-safe student/internal question views.
- Phase 4: MCQ, numeric, and code-trace scoring; normalized scores; per-skill scores; final 70% pass threshold; missing/invalid answer handling.
- Phase 5: Beta mastery functions; knowledge gaps; learner-state initialization and immutable updates; attempt IDs; retakes; activity budget; termination; atomic persistence; verified feedback.
- Phase 6: prerequisite-aware lesson eligibility; remedial practice; review/retake labels; completion-based final unlock; exit evaluation.
- Phase 7: canonical progress summary and reusable Streamlit dashboard (`app/pages/progress_dashboard.py`) plus Assessment & Scoring Demo (`app/pages/assessment_demo.py`).
- Phase 8: public API exports (27 names in `src/api.py`), integration tests, hardened validator/persistence/eligibility/state checks, documentation, and local compatibility checks.

## Important implementation semantics

- `activity_id` is the parent exercise (`EXxxx`) for a practice activity; `assessment_id` identifies the individual `PRACxxx` question assessment. Legacy `PRACxxx` activity IDs are normalized to their parent exercise.
- An exercise is completed once all its mapped PRAC assessments have been submitted, or when one aggregate scored exercise result is submitted. Exercise roll-up is not counted as a second submission.
- `completed_activities` contains unique completed activity IDs; `attempt_history` records every attempt.
- Lesson completion and each practice-question submission/retake consume one learning-budget attempt. Diagnostic, final, passive review, page views, and exercise roll-up do not consume additional budget.
- The full practice-bank baseline is 9 lesson completions + 18 first practice-question submissions = 27 counted attempts.
- Practice retakes are allowed after the associated lesson is complete. Diagnostic and final are single-attempt.
- The normal final unlock requires 9 lessons and 2 distinct completed exercises per skill. It does not require diagnostic completion or 70% mastery.
- Feedback requires a persisted submission: save and reload learner state before calling `get_feedback()`. Final feedback is aggregate-only.

## Verification checkpoint

- Content validation (`.\.venv\Scripts\python.exe scripts\validate.py`): `Valid: True`.
- Pytest (`.\.venv\Scripts\python.exe -m pytest tests/ -q`): **152 passed, 0 failed, 0 skipped**.
- Python compilation (`.\.venv\Scripts\python.exe -m compileall -q src app scripts tests`): passed.
- Static scan: no `eval`, `exec`, `subprocess`, `NotImplementedError`, `TODO`, or placeholder markers in `src/` or `app/`.
- Public API: all **27** exported names import successfully without triggering Streamlit.
- Streamlit UI (`streamlit 1.67.0` in `.venv`): shared UI design system (`app/ui/theme.py`, `app/ui/state_manager.py`) and redesigned `app/main.py`, `app/pages/assessment_demo.py`, and `app/pages/progress_dashboard.py` verified via `AppTest`, isolated `sys.path` import checks, and cross-page Scenarios A–F.
- Resolved post-Phase-8 fixes & final hardening: defensive deep copies in `content_bank.py`, complete validator checks (`points=True`, `PR999`, topic fields, prerequisite consistency), strict `activity_result` validation, prerequisite enforcement in `update_learner_state()`, strict persistence schema validation, `exit_evaluation` normalization without explicit `assessment_id`, `STU002` mathematical Beta consistency (`alpha=1.0, beta=9.0, mastery=0.1, evidence_count=8`), optional `question_id` for aggregate `FINAL001` feedback, `final_unlocked` vs `exit_evaluation_available` distinction in `summary.py`, strict learner ID validation & `.runtime/learner_states/` storage, `completion_attempt_id`-based attempt classification (`First Completion` / `Practice Retake` / `Attempt Only`), learner-scoped dashboard filter keys, persisted result/feedback recovery across restarts, `exercises` injection in `eligibility.py`, and constant-driven thresholds/priors.

## Still requiring team confirmation

1. Variables → Conditionals → Loops prerequisite map.
2. 60-attempt budget and its coordination with Persons 3–6.
3. Whether all 12 exercises are mandatory beyond the 2-per-skill final-unlock minimum.
4. `EX003 → LES002` mapping oddity.
5. Concurrent production attempt-ID allocation strategy.
6. Person 5 consumption of learner state/eligible activities.
7. Final aggregate-only feedback and practice/diagnostic feedback policy.

This is the Person 1 + Person 2 implementation. It does not implement the simulator, RL policy, alternative policy, or complete final student application owned by other team members.
