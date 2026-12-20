# Phase 2 handoff summary

One page for Persons 3 to 6. It lists what each of you receives and where it lives; the numbers behind it
are in `docs/phase2/ASSESSOR_SPEC.md`, `docs/phase2/TUTOR_SPEC.md` and the result folders under
`outputs/phase2/`.

## Person 3 — multi-agent environment

- `src/agents/assessor.py` — frozen interface `assessor/1`: `assessor_observation`, `assessor_actions`,
  `assessor_state_key`, `assessor_feature_vector`, `AssessorRewardConfig`, `assessor_reward`,
  `RuleAssessor`, `AssessorPolicy`.
- `src/agents/tutor.py` — frozen interface `tutor/1`: `tutor_observation`, `tutor_actions`,
  `tutor_state_key`, `tutor_feature_vector`, `TutorRewardConfig`, `tutor_reward`, `TutorPolicy`, and the
  baselines `RuleTutor`, `FirstEligibleTutor`, `RandomTutor`.
- `src/agents/tutor_training.py` — `run_episode`, the reference loop that interleaves the two agents against
  one simulator episode (Assessor decides timing, Tutor decides the activity).
- Specifications: `docs/phase2/ASSESSOR_SPEC.md`, `docs/phase2/TUTOR_SPEC.md`.

## Person 4 — training

- Reward contracts: `AssessorRewardConfig` (`src/agents/assessor.py`) and `TutorRewardConfig`
  (`src/agents/tutor.py`). Keep the two rewards separate; do not add Assessor terms to Tutor reward.
- `src/agents/tutor_training.py` — `train_tutor(...)`: tabular Q-learning over `tutor_state_key`, learning
  rate 0.15, discount 0.98, epsilon 1.0 down to 0.05 with decay 0.9988 per episode, 2500 episodes per fit,
  hyperparameters read from `src/rl/training.py` rather than re-typed.
- Saved policies and their schemas: `outputs/phase2/tutor/policies/<representation>_<seed>.json`
  (`tutor-policy/1`, load with `TutorPolicy.load`) and `outputs/phase2/assessor_v2/policies/<setting>_<seed>.json`
  (`assessor/1`, load with `AssessorPolicy.load`). A shared-trainer table is not a Tutor table and is rejected.
- Interaction log format: `outputs/phase2/tutor/interaction_example.jsonl` — one JSON object per event with
  `agent`, `step`, `action`, `forced`, `reward`, `reward_kind`, plus the simulator action.

## Person 5 — evaluation

- `outputs/phase2/tutor/episodes_test.csv` — one row per episode and policy: `policy`, `profile`, `seed`,
  `official`, `passed`, `exit`, `truncated`, `attempts`, `mastery_gain`, `repeats`, `voluntary`, `forced`,
  `tutor_return`, `steps`, `assessor_decisions`, `tutor_decisions`.
- `outputs/phase2/assessor_v2/episodes.csv` — the Assessor study's episode table with the same seed
  convention.
- Metric definitions: official pass (share of episodes whose official final was passed), attempts (counted
  learning attempts used), mastery gain (mean change in public mastery estimates over the episode),
  repetition rate (share of Tutor actions that repeated completed content), and the premature split
  `chosen_too_early` (voluntary final below readiness) against `forced_at_budget` (final forced by an
  exhausted budget).
- Seed conventions: training seeds below 100,000, validation from 2,000,000, test from 1,000,000, pilot from
  3,000,000. Every policy in a table is scored on the same (profile, seed) cases, so paired comparisons and
  confidence intervals are possible.

## Person 6 — application, demo and report

- `src/xai/counterfactual.py` — `explain_assessor_decision` for the Assessor's timing decisions.
- `src/xai/feature_importance.py` — `explain_tutor_decision` for the Tutor's activity decisions, with the
  explicit decision source and the sparsity warning.
- Published examples: `docs/phase2/counterfactual_examples.md` / `.json` and
  `docs/phase2/feature_importance_examples.md` / `.json`. Each record stores its observation, so the
  decision and the explanation can be regenerated.
- Policies to load: for the Tutor, `outputs/phase2/tutor/policies/baseline_1200.json`; for the Assessor,
  read the selected setting and seed from `outputs/phase2/assessor_v2/selection.json` and build the file name
  from it instead of guessing. `docs/phase2/TUTOR_SPEC.md` has a working ten-line snippet.

## Known limits to state in the report

- Each agent was trained against a fixed partner (the Tutor against the rule Assessor, the Assessor against
  the supplied main policy). Joint training is still pending, so no result here is a joint multi-agent one.
- The learned agents do not beat the simple rules in this simulator: the rule and first-eligible baselines
  have the best pass rates in both studies.
- XAI limits: the explanations are model statements, not causal claims. Stability and Shapley efficiency are
  strong; faithfulness is moderate and the randomization check is weak, so the top-ranked feature group is
  not a precise measure of what the policy learned. Feature importance explains only the decisions that came
  from learned values; the rest were decided by the rule mask.
- All results are simulator-only. They describe how the agents behave in the simulated learner environment,
  not how real students learn.
