# Tutor feature-importance examples (Person 2)

Policy: the selected **baseline** representation, fit `baseline_1200`; every example is a recorded greedy decision from the fixed rule Assessor's validation episodes. Each record stores the public observation, so the decision and the explanation can be regenerated (see `tests/test_tutor_final_stage.py`).

The explained quantity is the learned Q margin for the chosen activity over the best other eligible activity. Attributions are grouped exact Shapley values under the `neutral` baseline. They describe the learned table, **not** causation and not the hidden simulator.

## Global importance (mean |attribution| over the selected fits)

| Feature group | Mean | SD across fits |
|---|---:|---:|
| mastery | 0.4657 | 0.0219 |
| evidence | 0.5118 | 0.0141 |
| recent_trend | 0.0000 | 0.0000 |
| budget | 0.5017 | 0.0315 |
| repetition | 0.3306 | 0.0045 |
| prerequisites_lessons | 0.0000 | 0.0000 |
| preferences | 0.0000 | 0.0000 |

## forced mask

Beginner, seed 2000000, step 5, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.750 (n=6), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 54.

**Decision** — `CH001` (Trace assignment and conversion); source `mask_only_one_action`.

**Educator view** — Trace assignment and conversion was the only eligible learning activity, so the learning rules decided this step and the learned table was not consulted. No feature attribution applies.
**Rule mask** — 1 of 9 eligible activities survived; removed none.

## mask driven choice

Beginner, seed 2000000, step 7, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.833 (n=10), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 52.

**Decision** — `ACT-L-LES005` (if / elif / else); source `mask_removed_higher_q_action`.

**Educator view** — The learning rules restricted the eligible activities before the table was read, and if / elif / else was the best of the remaining ones. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +0.5278, evidence +0.5278, budget +0.5278, repetition +0.5278
**Margin** — +2.1113; Shapley efficiency residual 8.88e-16.
**Rule mask** — 5 of 7 eligible activities survived; removed ACT-E-EX002, ACT-E-EX003.

## q driven lesson

Beginner, seed 2000000, step 0, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.600 (n=3), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 60.

**Decision** — `ACT-L-LES003` (Type Conversion); source `learned_q_value`.

**Educator view** — The Tutor selected Type Conversion because the learned values favour it in this state (margin +0.997 over the next eligible activity); the strongest model signals were budget and evidence. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +0.3325, evidence +0.3325, budget +0.3325, recent_trend +0.0000
**Margin** — +0.9974; Shapley efficiency residual 2.22e-16.

## q driven exercise

Beginner, seed 2000000, step 3, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.600 (n=3), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 57.

**Decision** — `ACT-E-EX003` (Boolean Values); source `learned_q_value`.

**Educator view** — The Tutor selected Boolean Values because the learned values favour it in this state (margin +2.561 over the next eligible activity); the strongest model signals were budget and evidence. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +0.8538, evidence +0.8538, budget +0.8538, recent_trend +0.0000
**Margin** — +2.5613; Shapley efficiency residual 4.44e-16.

## challenge or checkpoint

Beginner, seed 2000000, step 5, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.750 (n=6), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 54.

**Decision** — `CH001` (Trace assignment and conversion); source `mask_only_one_action`.

**Educator view** — Trace assignment and conversion was the only eligible learning activity, so the learning rules decided this step and the learned table was not consulted. No feature attribution applies.
**Rule mask** — 1 of 9 eligible activities survived; removed none.

## sparsity warning

Intermediate, seed 2000001, step 17, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.769 (n=11), conditionals 0.714 (n=5), loops 0.833 (n=10). Remaining attempts: 40.

**Decision** — `ACT-L-LES004` (Boolean Logic); source `untried_default_tie_break`.

**Educator view** — No eligible activity had a learned value here, so all of them scored zero and the deterministic rule chose Boolean Logic. These are model explanations, not causal claims.
**Sparsity warning** — Boolean Logic has no learned value in this state; its default zero may have affected the choice.
**Attributions (neutral baseline)** — mastery +0.0000, evidence +0.0000, recent_trend +0.0000, budget +0.0000
**Margin** — +0.0000; Shapley efficiency residual 0.00e+00.
**Tie-break** — tied at +0.0000 among ACT-L-LES004, ACT-L-LES006, ACT-E-EX001, ACT-E-EX007, ACT-E-EX010, ACT-E-EX012; decided by `catalogue_order`.
**Rule mask** — 6 of 12 eligible activities survived; removed ACT-E-EX002, ACT-E-EX003, ACT-E-EX004, ACT-E-EX006, ACT-E-EX009, ACT-E-EX011.

## profile beginner

Beginner, seed 2000000, step 0, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.600 (n=3), conditionals 0.400 (n=3), loops 0.400 (n=3). Remaining attempts: 60.

**Decision** — `ACT-L-LES003` (Type Conversion); source `learned_q_value`.

**Educator view** — The Tutor selected Type Conversion because the learned values favour it in this state (margin +0.997 over the next eligible activity); the strongest model signals were budget and evidence. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +0.3325, evidence +0.3325, budget +0.3325, recent_trend +0.0000
**Margin** — +0.9974; Shapley efficiency residual 2.22e-16.

## profile intermediate

Intermediate, seed 2000000, step 0, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.800 (n=3), conditionals 0.800 (n=3), loops 0.200 (n=3). Remaining attempts: 60.

**Decision** — `ACT-L-LES005` (if / elif / else); source `learned_q_value`.

**Educator view** — The Tutor selected if / elif / else because the learned values favour it in this state (margin +3.253 over the next eligible activity); the strongest model signals were budget and evidence. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +1.0843, evidence +1.0843, budget +1.0843, recent_trend +0.0000
**Margin** — +3.2529; Shapley efficiency residual 0.00e+00.

## profile advanced

Advanced, seed 2000000, step 0, fit `baseline_1200`. Observed mastery and evidence: variables_types 0.800 (n=3), conditionals 0.800 (n=3), loops 0.800 (n=3). Remaining attempts: 60.

**Decision** — `ACT-L-LES007` (for Loops); source `learned_q_value`.

**Educator view** — The Tutor selected for Loops because the learned values favour it in this state (margin +0.906 over the next eligible activity); the strongest model signals were budget and evidence. These are model explanations, not causal claims.
**Attributions (neutral baseline)** — mastery +0.3021, evidence +0.3021, budget +0.3021, recent_trend +0.0000
**Margin** — +0.9063; Shapley efficiency residual 3.33e-16.

## Reading these examples

A decision can come from the rule mask (one activity left, or the mask removed the highest-valued one), from the learned values, or from the deterministic tie-break when the learned values tie. Only the learned-value case has a non-zero margin to attribute, so tie-break decisions are reported as tie-breaks rather than given a meaningless attribution. The `neutral` and `low_mastery` baselines are declared interventions on public features, not counterfactual learners.
