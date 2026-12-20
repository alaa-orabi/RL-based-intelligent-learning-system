# Assessor counterfactuals

These are recorded greedy decisions from the v1.3 simulator. Profile labels describe the case after the decision. The policy and explainer only receive the public observation. Each proposed flip was evaluated with the same policy. All scores in the explanations are hypothetical.

## budget exhausted official final

Beginner, seed 1000000, step 45, policy early_strict_1200.
Observed mastery and evidence: variables types 0.722 (n=16), conditionals 0.733 (n=13), loops 0.658 (n=36). Remaining attempts: 0.

**Decision alone** — TAKE_FINAL.

**Educator view** — The Assessor must take the final because the learning budget is exhausted and the official final is unlocked.

**Details** — The action mask offers no alternative because the learning budget is exhausted and the official final is unlocked.


## beginner CONTINUE

Beginner, seed 1000000, step 33, policy early_strict_1200.
Observed mastery and evidence: variables types 0.722 (n=16), conditionals 0.733 (n=13), loops 0.450 (n=18). Remaining attempts: 18.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. It would take the final instead after one more wrong answer in conditionals (hypothetical scores). Educator review suggested: the switch after a wrong answer is a boundary of the learned table.

**Details** — The learned values favour continue learning (continue 1.021, final -2.052). After additional practice (0/1 correct in conditionals), the same policy would take the final with 17 learning attempts left. This switch after a failed item comes from sparse training data around this state; an educator may want to review it.

**Boundary warning** — 1 failed item(s) in the flagged witness; below target: conditionals, loops; short of evidence: none; actions never tried in that table row: TAKE_FINAL. The guarded variant would continue here and continue at the flagged witness.

- Alternative 1 (distance 0.05792). ACT-E-EX007 [0]. Projected changes: conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, attempts_remaining 18 → 17.
- Alternative 2 (distance 0.06271). ACT-E-EX003 [1], ACT-E-EX007 [0]. Projected changes: variables_types.mastery 0.722 → 0.737, variables_types.evidence 16 → 17, conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, attempts_remaining 18 → 16.
- Alternative 3 (distance 0.06387). ACT-E-EX007 [0], ACT-E-EX011 [1]. Projected changes: conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, loops.mastery 0.45 → 0.476, loops.evidence 18 → 19, attempts_remaining 18 → 16.

## final locked

Beginner, seed 1000000, step 26, policy early_strict_1200.
Observed mastery and evidence: variables types 0.722 (n=16), conditionals 0.733 (n=13), loops 0.167 (n=10). Remaining attempts: 27.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor must continue learning because the final is locked by the environment.

**Details** — The action mask offers no alternative because the final is locked by the environment.


## intermediate CONTINUE

Intermediate, seed 1000000, step 36, policy rule.
Observed mastery and evidence: variables types 0.867 (n=13), conditionals 0.733 (n=13), loops 0.679 (n=26). Remaining attempts: 13.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. It would take the final instead after two more correct answers in loops (hypothetical scores).

**Details** — Readiness requires 70% mastery and 4 items in each skill. The remaining gaps are loops 0.679 mastery, 26 evidence items. After additional practice (2/2 correct in loops), the same policy would take the final with 11 learning attempts left.

- Alternative 1 (distance 0.00881). ACT-E-EX009 [1, 1]. Projected changes: loops.mastery 0.679 → 0.7, loops.evidence 26 → 28, attempts_remaining 13 → 11.
- Alternative 2 (distance 0.01298). ACT-E-EX003 [1], ACT-E-EX009 [1, 1]. Projected changes: variables_types.mastery 0.867 → 0.875, variables_types.evidence 13 → 14, loops.mastery 0.679 → 0.7, loops.evidence 26 → 28, attempts_remaining 13 → 10.
- Alternative 3 (distance 0.01381). ACT-E-EX007 [1], ACT-E-EX009 [1, 1]. Projected changes: conditionals.mastery 0.733 → 0.75, conditionals.evidence 13 → 14, loops.mastery 0.679 → 0.7, loops.evidence 26 → 28, attempts_remaining 13 → 10.

## intermediate TAKE FINAL

Intermediate, seed 1000000, step 35, policy early_strict_1200.
Observed mastery and evidence: variables types 0.867 (n=13), conditionals 0.733 (n=13), loops 0.654 (n=24). Remaining attempts: 15.

**Decision alone** — TAKE_FINAL.

**Educator view** — The Assessor chose to take the final. It would continue learning instead after one more correct and two more wrong answers in conditionals (hypothetical scores).

**Details** — The learned values favour take the final (continue -0.254, final 1.409). After additional practice (1/3 correct in conditionals), the same policy would continue learning with 12 learning attempts left.

- Alternative 1 (distance 0.01667). ACT-E-EX005 [0, 0], ACT-E-EX007 [1]. Projected changes: conditionals.mastery 0.733 → 0.667, conditionals.evidence 13 → 16, attempts_remaining 15 → 12.
- Alternative 2 (distance 0.06208). ACT-E-EX003 [1], ACT-E-EX007 [0]. Projected changes: variables_types.mastery 0.867 → 0.875, variables_types.evidence 13 → 14, conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 0.5 → 0, attempts_remaining 15 → 13.
- Alternative 3 (distance 0.06253). ACT-E-EX007 [0], ACT-E-EX011 [1]. Projected changes: conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 0.5 → 0, loops.mastery 0.654 → 0.667, loops.evidence 24 → 25, attempts_remaining 15 → 13.

## advanced TAKE FINAL

Advanced, seed 1000000, step 24, policy rule.
Observed mastery and evidence: variables types 0.769 (n=11), conditionals 0.867 (n=13), loops 0.769 (n=11). Remaining attempts: 31.

**Decision alone** — TAKE_FINAL.

**Educator view** — The Assessor chose to take the final. It would continue learning instead after one more correct and two more wrong answers in variables and types (hypothetical scores).

**Details** — Every skill meets the mastery and evidence requirements. After additional practice (1/3 correct in variables types), the same policy would continue learning with 28 learning attempts left.

- Alternative 1 (distance 0.06817). ACT-E-EX001 [0, 0], ACT-E-EX003 [1]. Projected changes: variables_types.mastery 0.769 → 0.688, variables_types.evidence 11 → 14, variables_types.recent_mean 1 → 0.5, attempts_remaining 31 → 28.
- Alternative 2 (distance 0.06817). ACT-E-EX009 [0, 0], ACT-E-EX011 [1]. Projected changes: loops.mastery 0.769 → 0.688, loops.evidence 11 → 14, loops.recent_mean 1 → 0.5, attempts_remaining 31 → 28.
- Alternative 3 (distance 0.12109). ACT-E-EX001 [0, 0], ACT-E-EX007 [1]. Projected changes: variables_types.mastery 0.769 → 0.667, variables_types.evidence 11 → 13, variables_types.recent_mean 1 → 0, conditionals.mastery 0.867 → 0.875, conditionals.evidence 13 → 14, attempts_remaining 31 → 28.

## required exit evaluation

Beginner, seed 1000001, step 44, policy early_strict_1200.
Observed mastery and evidence: variables types 0.733 (n=28), conditionals 0.714 (n=33), loops 0.400 (n=3). Remaining attempts: 0.

**Decision alone** — TAKE_FINAL.

**Educator view** — The Assessor must take the final because only the exit evaluation is available.

**Details** — The action mask offers no alternative because only the exit evaluation is available.


## advanced CONTINUE

Advanced, seed 1000002, step 26, policy early_strict_1200.
Observed mastery and evidence: variables types 0.933 (n=13), conditionals 0.867 (n=13), loops 0.692 (n=11). Remaining attempts: 28.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. It would take the final instead after one more correct answer in loops (hypothetical scores).

**Details** — The learned values favour continue learning (continue 3.005, final -1.496). After additional practice (1/1 correct in loops), the same policy would take the final with 27 learning attempts left.

- Alternative 1 (distance 0.00553). ACT-E-EX011 [1]. Projected changes: loops.mastery 0.692 → 0.714, loops.evidence 11 → 12, attempts_remaining 28 → 27.
- Alternative 2 (distance 0.00928). ACT-E-EX003 [1], ACT-E-EX011 [1]. Projected changes: variables_types.mastery 0.933 → 0.938, variables_types.evidence 13 → 14, loops.mastery 0.692 → 0.714, loops.evidence 11 → 12, attempts_remaining 28 → 26.
- Alternative 3 (distance 0.00970). ACT-E-EX007 [1], ACT-E-EX011 [1]. Projected changes: conditionals.mastery 0.867 → 0.875, conditionals.evidence 13 → 14, loops.mastery 0.692 → 0.714, loops.evidence 11 → 12, attempts_remaining 28 → 26.

## beginner TAKE FINAL

Beginner, seed 1000003, step 40, policy rule.
Observed mastery and evidence: variables types 0.706 (n=15), conditionals 0.700 (n=28), loops 0.706 (n=15). Remaining attempts: 7.

**Decision alone** — TAKE_FINAL.

**Educator view** — The Assessor chose to take the final. It would continue learning instead after two more correct and one more wrong answers in conditionals (hypothetical scores).

**Details** — Every skill meets the mastery and evidence requirements. After additional practice (2/3 correct in conditionals), the same policy would continue learning with 4 learning attempts left.

- Alternative 1 (distance 0.01030). ACT-E-EX005 [0, 1], ACT-E-EX007 [1]. Projected changes: conditionals.mastery 0.7 → 0.697, conditionals.evidence 28 → 31, attempts_remaining 7 → 4.
- Alternative 2 (distance 0.05559). ACT-E-EX007 [0]. Projected changes: conditionals.mastery 0.7 → 0.677, conditionals.evidence 28 → 29, conditionals.recent_mean 1 → 0.5, attempts_remaining 7 → 6.
- Alternative 3 (distance 0.05725). ACT-E-EX003 [0]. Projected changes: variables_types.mastery 0.706 → 0.667, variables_types.evidence 15 → 16, variables_types.recent_mean 1 → 0.5, attempts_remaining 7 → 6.

## boundary warning 1

Beginner, seed 1000000, step 32, policy early_strict_1200.
Observed mastery and evidence: variables types 0.722 (n=16), conditionals 0.733 (n=13), loops 0.421 (n=17). Remaining attempts: 19.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. It would take the final instead after one more wrong answer in conditionals (hypothetical scores). Educator review suggested: the switch after a wrong answer is a boundary of the learned table.

**Details** — The learned values favour continue learning (continue 1.021, final -2.052). After additional practice (0/1 correct in conditionals), the same policy would take the final with 18 learning attempts left. This switch after a failed item comes from sparse training data around this state; an educator may want to review it.

**Boundary warning** — 1 failed item(s) in the flagged witness; below target: conditionals, loops; short of evidence: none; actions never tried in that table row: TAKE_FINAL. The guarded variant would continue here and continue at the flagged witness.

- Alternative 1 (distance 0.05792). ACT-E-EX007 [0]. Projected changes: conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, attempts_remaining 19 → 18.
- Alternative 2 (distance 0.06271). ACT-E-EX003 [1], ACT-E-EX007 [0]. Projected changes: variables_types.mastery 0.722 → 0.737, variables_types.evidence 16 → 17, conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, attempts_remaining 19 → 17.
- Alternative 3 (distance 0.06414). ACT-E-EX007 [0], ACT-E-EX011 [1]. Projected changes: conditionals.mastery 0.733 → 0.688, conditionals.evidence 13 → 14, conditionals.recent_mean 1 → 0.5, loops.mastery 0.421 → 0.45, loops.evidence 17 → 18, attempts_remaining 19 → 17.

## boundary warning 2

Intermediate, seed 1000000, step 33, policy early_strict_1200.
Observed mastery and evidence: variables types 0.867 (n=13), conditionals 0.733 (n=13), loops 0.609 (n=21). Remaining attempts: 18.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. It would take the final instead after two more correct and one more wrong answers in loops (hypothetical scores). Educator review suggested: the switch after a wrong answer is a boundary of the learned table.

**Details** — The learned values favour continue learning (continue 3.005, final -1.496). After additional practice (2/3 correct in loops), the same policy would take the final with 15 learning attempts left. This switch after a failed item comes from the learned values around this state, which are not monotone in mastery; an educator may want to review it.

**Boundary warning** — 1 failed item(s) in the flagged witness; below target: loops; short of evidence: none; actions never tried in that table row: none. The guarded variant would continue here and continue at the flagged witness.

- Alternative 1 (distance 0.01067). ACT-E-EX009 [0, 1], ACT-E-EX011 [1]. Projected changes: loops.mastery 0.609 → 0.615, loops.evidence 21 → 24, attempts_remaining 18 → 15.
- Alternative 2 (distance 0.01111). ACT-E-EX005 [1, 0], ACT-E-EX007 [1]. Projected changes: conditionals.mastery 0.733 → 0.722, conditionals.evidence 13 → 16, attempts_remaining 18 → 15.
- Alternative 3 (distance 0.01222). ACT-E-EX001 [1, 1], ACT-E-EX003 [1]. Projected changes: variables_types.mastery 0.867 → 0.889, variables_types.evidence 13 → 16, attempts_remaining 18 → 15.

## no witness

Beginner, seed 1000000, step 44, policy early_strict_1200.
Observed mastery and evidence: variables types 0.722 (n=16), conditionals 0.733 (n=13), loops 0.649 (n=35). Remaining attempts: 1.

**Decision alone** — CONTINUE.

**Educator view** — The Assessor chose to continue learning. No practice outcome within 3 more attempts would change this choice (hypothetical scores tested).

**Details** — The learned values favour continue learning (continue 0.268, final -1.824). Every tested practice outcome kept the same decision.


## Checks run when this file was generated

- Stability: perturbing loops mastery by 1e-9 kept the decision, status and top witness in 12 of 12 examples (xai_stability.csv).
- Independent re-run: the labelled policy reproduced the original decision in 12 of 12 examples, and 24 of 24 witness observations flipped it (witness_verification.csv).

## Reading the explanation

An action label alone does not show whether the agent had any choice. The educator view distinguishes a budget or eligibility rule from a voluntary policy decision and names the smallest hypothetical practice outcome that would reverse the latter. Hypothetical item outcomes illustrate sensitivity. They do not predict a student's next score. A boundary warning means a failed item would move a learner who is not yet ready toward the final; that behaviour is a property of the learned table and is flagged, not corrected. The JSON includes the full replayable observations.

Off-the-shelf integration and the ten-line app example are in ASSESSOR_SPEC.md.
