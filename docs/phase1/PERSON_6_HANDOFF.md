# Person 6 - Student Application, Final Verification and Demo

## Delivered

| Requirement | Where |
|---|---|
| Goal selection, diagnostic, recommendation, lesson, exercise and final assessment screens | `app/pages/student_app.py` (Student Learning App) |
| Navigation | "Start Learning" and "Results & Demo" buttons on Home, and two new sidebar links |
| Attempt storage | Every submission goes through Person 1/2's `update_learner_state` + `save_learner_state` (shared helpers of the Assessment page). Stored attempts are listed on the page. |
| Final results appear in Person 2's progress view | Verified by `tests/test_person6.py::test_final_result_appears_in_person2_progress_view` and in the running app |
| Final comparison of both RL policies and both baselines | `scripts/final_results_table.py` → `outputs/final_results/results_table.md` (also on the Results & Demo page) |
| Two students, same diagnostic score, different gaps | `scripts/run_two_student_demo.py` → `outputs/demo/` (also live on the Results & Demo page) |
| Flow logic (no UI) shared by the page, the demo and the tests | `app/student_flow.py` |
| Tests | `tests/test_person6.py` (19 tests in this module; see README for the current full-suite result) |

## How to run (Windows PowerShell, project root, `.venv` active)

```powershell
python -m pytest tests/ -q
python scripts/final_results_table.py
python scripts/run_two_student_demo.py
python -m streamlit run app/main.py
```

`final_results_table.py` reads Person 5's `outputs/evaluation/episodes.csv`. Use `--rerun 300` to run the held-out evaluation again first (about 4 minutes).

## Student flow

1. **Goal**: the learner picks skills (Variables / Conditionals / Loops) and the recommender (main or alternative RL policy). UI labels are mapped to canonical skill IDs before they reach `recommend_next_activity(goal_skill_ids=...)`. Goals are a priority, not a fence. While a goal skill has eligible lessons or exercises the learner has not done yet, the policy chooses among those. After that the whole curriculum is used again. Prerequisites and the 60-attempt budget still apply, and the final always covers all skills. Selecting all three skills is the same as no goal, which is exactly the evaluated policy.
   * Why: with Person 4's plain goal filter, a one-skill goal kept learners on retakes of that skill. All 24 of 24 test learners used up the budget and ended in an exit evaluation, for both the variables and the conditionals goal. With the rule above, a one-skill goal completes as often as no goal (21-24 of 24, versus 22 of 24). The rule lives in `app/student_flow.next_recommendation`. Person 4's `policy.py` is unchanged.
2. **Diagnostic**: DIAG001, single attempt. It shows the overall score, per-skill scores, and starting gaps (skills scored below 70%).
3. **Recommendation**: the selected policy picks one eligible activity and explains the choice.
4. **Lesson / Exercise**: a lesson shows its content and examples, and "I finished this lesson" records it. An exercise shows all of its practice questions, and each one is submitted as its own attempt (PRACxxx), the same way the simulator does it. Per-question feedback comes from verified, persisted submissions.
5. **Final**: FINAL001, single attempt, aggregate feedback only. A learner who used up the budget before the final unlocked gets the exit evaluation, which does not grant course completion.

## Final comparison (same held-out learners for every policy)

300 simulated learners per profile (seeds 1,000,000-1,000,299, never used in training). The activity limit is 60 attempts. Success means passing the official final (>= 70%).

| Policy | Goal completion | 95% CI | Mean final score | Activities to goal | Attempts to goal (/60) | Exit evals |
|---|---|---|---|---|---|---|
| Main RL (Q-learning) | **84.7%** | [82.2%, 86.9%] | 85.2% | 34.5 | 46.3 | 14 |
| Alternative RL (efficiency reward) | **77.3%** | [74.5%, 79.9%] | 81.6% | 28.7 | 31.7 | 0 |
| Rule-based baseline | **75.8%** | [72.9%, 78.5%] | 83.3% | 26.8 | 36.2 | 98 |
| Fixed-sequence baseline | **68.3%** | [65.2%, 71.3%] | 78.8% | 23.6 | 30.7 | 95 |

Per-profile rows are in `outputs/final_results/results_table.md`.

* **Activities to goal** is the number of recommended lessons and exercises before the final. **Attempts to goal** counts budget units (each lesson and each practice question is 1). Both are averaged **over learners who reached the goal only**. Person 5's `attempts` column averages over all learners, so it differs slightly.
* The main RL policy has the highest completion rate. Its lead is largest for beginners: 72.0% versus 51.0% for the best baseline, and the intervals do not overlap.
* The main policy pays for that with more activities. Learners who pass under the main policy use about 8-11 more activities than learners who pass under the baselines.
* The alternative RL policy and the rule-based baseline are not clearly different overall, because their intervals overlap.

## Two-student demo

Both students go through the real app flow. Their answers come from Person 3's simulated student with a fixed hidden mastery, so the run is reproducible. Their states are saved as learners `DEMO-A` and `DEMO-B` and can be opened in the Progress Dashboard.

| | DEMO-A | DEMO-B |
|---|---|---|
| Diagnostic score | 63.6% | 63.6% |
| Per skill (vari / cond / loops) | 100% / 50% / 50% | 33% / 100% / 50% |
| Starting gaps | conditionals, loops | variables, loops |
| Path | Moves on to conditionals at step 5 (LES004) | Gets extra variables practice at step 5 (EX003) |
| Result (main policy) | 30 activities, 36/60 attempts, final 73.9%, passed | 35 activities, 42/60 attempts, final 91.3%, passed |

The paths are identical for the first 4 steps, because only the variables lessons are unlocked at the start. They split at step 5, where the policy reacts to the different gaps.

## Limitations (for the final report)

* All results come from Person 3's simulator, not from real students.
* A single diagnostic cannot raise estimated mastery above 0.70, so the mastery-based `identify_gaps` lists every skill right after the diagnostic. The demo therefore describes starting gaps with the per-skill diagnostic scores.
* The tabular Q-learning policy sometimes repeats the same exercise many times, for example EX007 or EX004 about 10-15 times in the demo. This is behaviour of the trained Q-table, not of the application.
* The demo seeds (7, 11) were chosen so that both students get equal diagnostic scores. The diagnostic does not depend on the policy, so retraining does not change this. If the demo students' hidden mastery values are edited, `find_matching_seeds()` looks for another matching pair automatically.
