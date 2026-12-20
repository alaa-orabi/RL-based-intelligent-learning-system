# Requirements traceability

The original delivery passed 257 tests. Exact baseline and package-boundary checks are in `outputs/verification/`. Test modules live in `tests/`. The package column identifies the implementation checkpoint.

| PDF section | Requirement | Implementation | Test modules | Status | Package |
|---|---|---|---|---|---|
| 4 learner; 7.7 | Responsive path, recovery and visible progress | app/pages/student_app.py; app/pages/progress_dashboard.py | test_person6; test_completion_ui | Done | WP9 |
| 4 educator | Edit goals, prerequisites and mastery expectations; inspect struggle and intervene | app/pages/educator_view.py; src/learner/oversight.py | test_oversight | Done | WP1 |
| 4 institution; 12 | Private program indicators and material review | src/progress/cohort.py; app/pages/institution_view.py | test_cohort | Done | WP2 |
| 4 intelligent system; 6 adaptive engine | Sequential, feedback-informed action selection | src/rl/policy.py; src/rl/training.py | test_rl_policy | Done | Phase 1 |
| 5.1; 6 context; 7.1 | Profile, goal, preferences and diagnostic or default entry | app/student_flow.py; app/pages/student_app.py | test_person6; test_context | Done | WP9 |
| 5.2; 6 content | Competencies, prerequisite graph, content tagging and threshold | data/curriculum/; src/content/settings.py | test_content_validation; test_oversight | Done | WP1 |
| 5.3; 7.2; 10 knowledge | Strengths and gaps from evidence by skill | src/learner/state.py; src/learner/gaps.py | test_gaps; test_diagnostic_evidence | Done | WP3 |
| 5.4; 7.4 | New lessons, targeted practice, revision, final and challenges | src/learner/eligibility.py; src/simulator/actions.py; app/student_flow.py | test_extended_activities | Done | WP5 |
| 5.5 | Periodic short reassessment with fresh checkpoint items | data/assessments/extension_questions.json; src/content/enrichment.py | test_extended_activities | Done | WP5 |
| 5.5; 10 difficulty | Difficulty aligned with readiness and recent accuracy | src/rl/adaptive.py | test_adaptive | Done | WP4 |
| 5.6; 12 explainability | Understood reasons and eligible alternatives | src/rl/policy.py; app/pages/student_app.py; app/pages/educator_view.py | test_reasons | Done | WP8 |
| 5.7; 6 feedback; 7.5–6 | Score observed answers, interpret attempts, update state and adapt | src/assessment/scoring.py; src/learner/state.py | test_scoring; test_state | Done | Phase 1 |
| 6 learner state; 10 confidence | Mastery, uncertainty, recent progress; sufficient evidence for finals | src/simulator/observation.py; src/rl/adaptive.py | test_adaptive | Done | WP4 |
| 6 experience; 7.3 | Eligible, goal-aware recommendation delivered to learner | app/student_flow.py; src/rl/policy.py | test_person6; test_rl_policy | Done | Phase 1 |
| 7.7 | Mastery and score across activities | app/pages/progress_dashboard.py; src/progress/history.py | test_context | Done | WP9 |
| 10 pace | Observed study pace and stated preference | src/rl/adaptive.py; app/student_flow.py | test_adaptive; test_context | Done | WP9 |
| 10 sequence; 10 goals | Prerequisites, review, goals and progression | src/learner/eligibility.py; app/student_flow.py | test_eligibility; test_person6 | Done | WP5 |
| 11 individualization | Equal diagnostic totals lead to different gaps and paths | src/final_eval/two_student_demo.py | test_person6; test_diagnostic_evidence | Done | WP3 |
| 11 recovery and higher challenge | Low performance prompts revision; stronger learner gets earlier challenge | scripts/journey_demo.py; src/rl/adaptive.py | test_completion_ui; test_adaptive | Done | WP4 |
| 11 pre/post and topic mastery | Per-skill diagnostic/final difference, estimates and offline hidden gain | scripts/evaluate_policies.py; src/final_eval/metrics.py | test_research_metrics | Done | WP7 |
| 11 exercise success | Curve by activity index; denominator retained | scripts/final_results_table.py; src/final_eval/metrics.py | test_research_metrics | Done | WP7 |
| 11 repetition; 12 engagement | Repeat counts, after-mastery repeats, reward and click-through control | src/rl/config.py; src/rl/policy.py; scripts/experiments.py | test_repetition | Done | WP6 |
| 11 activities to target | Attempts and activities to success, all-learner cost, exit rate | src/final_eval/results_table.py; scripts/evaluate_policies.py | test_person6; test_evaluation | Done | Phase 1 |
| 11 comparative evaluation | Fixed and rule baselines, paired tests, seed spread, robustness, ablation | scripts/experiments.py; scripts/final_results_table.py | test_research_metrics | Done | WP7 |
| 12 scope and safeguards | Bounded domain, educator oversight, disability/high-stakes notice | app/pages/responsible_use.py; app/pages/student_app.py | test_privacy | Done | WP10 |
| 12 data protection | Pseudonyms, minimum necessary data, export, deletion | src/learner/privacy.py; src/progress/cohort.py | test_privacy; test_cohort | Done | WP10 |
| 12 engagement quality | Flag blank or uniform responses without diagnostic judgments | src/learner/privacy.py; src/learner/state.py | test_privacy | Done | WP10 |


The original selection, design defaults and implementation checkpoints are retained in the bundled project history. [Final checks](DELIVERY.md) and [work-package logs](outputs/verification/) accompany the matrix.

WP12 — Publish the reproducible report, demonstrations, CI and release verification.
