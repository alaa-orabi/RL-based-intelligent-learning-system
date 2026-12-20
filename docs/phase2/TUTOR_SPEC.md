# Person 2 — Tutor Agent and Feature-Importance XAI (final stage)

**What is new in this round:** a real Tutor training loop against the fixed rule Assessor, a harness whose
every subcommand does work and writes artifacts, three state representations compared on validation and a
held-out test set, an audit of the learned tables, validated feature-importance explanations (stability,
faithfulness, randomization, Shapley efficiency, baseline sensitivity), published examples that can be
regenerated from their stored observations, and this corrected specification. Phase 1 and Person 1 files and
results are unchanged.

**What is still open:** the Tutor is trained with a **fixed** Assessor (`RuleAssessor`). Joint training with
Person 4's trainer and the integrated multi-agent loop are not done. Nothing here is a joint multi-agent
result, and no claim about a real learner's learning is made.

## Role and responsibility

The Tutor selects the next eligible lesson, exercise, checkpoint, or challenge. It acts only while learning
continues. It never selects the final assessment; the Assessor owns assessment timing and the final outcome.

## Public state

Frozen observation schema `tutor/1`. Inputs are whitelisted from the shared v1.3 observation plus
Tutor-owned public memory; `assert_no_hidden_information` runs on every decision and explanation output.

| Feature | Range / representation | In the baseline key |
|---|---|---|
| Per-skill mastery | [0,1], binned into 5 levels | `m` |
| Per-skill evidence | nonnegative count, 4 levels (`n // 3`, capped at 3) | `ev` |
| Lessons remaining | binary per skill | `ll` |
| Attempt budget | `remaining // 10`, capped at 3 | `b` |
| Repetition / visits | max visits, capped at 3 | `rep` |
| Recent score trend | last two public scores, sign of the latest | richer `trend` |
| Posterior uncertainty | `m(1-m)/(n+3)`, 5 bins | richer `unc` |
| Difficulty gap | public difficulty-target gap, 4 levels | richer `diff` |
| Pace / preferences | public scalar / public labels | in the feature vector and XAI, not in the baseline key |

Representations compared in this round: **baseline**, **uncertainty** (`+ unc`), and **rich**
(`+ trend + unc + diff`). The key function also supports `trend`, `difficulty`, `rich_trend` and
`rich_uncertainty`; they are not studied here.

## Actions and masks

`tutor_actions` returns only currently eligible non-final actions, after the existing challenge/checkpoint/
fresh-content priorities in `src/rl/adaptive.py`. Terminal states and exhausted budgets return an empty list.
One surviving action is FORCED: reward 0, no Q update, no learned choice. With more than one surviving
action the policy picks the largest Q value, then public preference priority, then uncompleted-content
priority, then difficulty fit (the difficulty term is used only for the `baseline` representation, which is
why the representations can differ even where their keys coincide).

## Reward

| Term | Default | Justification |
|---|---:|---|
| Mastery gain | +8.0 × total mastery delta | Rewards demonstrated progress across skills. |
| Non-retake score | +2.0 × score | Rewards successful practice without double-counting retakes. |
| Newly completed | +1.5 | Rewards finishing a previously unfinished activity. |
| Repetition | −0.75 × min(4, prior visits) | Discourages unnecessary repeated exposure. |
| Budget cost | −0.10 × budget cost | Prices consumption of a limited attempt. |
| Forced decision | 0 | The mask, not the learned policy, decided. |

There is deliberately no terminal/final term in Tutor reward: the Assessor owns timing and the final
outcome, and its reward must not be mixed in.

## Frozen interface

| Symbol | Contract |
|---|---|
| `tutor_observation(obs, memory=None)` | Public projection, schema `tutor/1` |
| `tutor_actions(obs)` | Authoritative non-final mask |
| `tutor_state_key(obs, representation='baseline')` | Stable JSON tabular key |
| `tutor_feature_vector(obs, representation='baseline')` | Fixed-order numeric vector |
| `TutorRewardConfig` / `tutor_reward(transition, config=None)` | Validated reward contract; forced = 0 |
| `TutorPolicy(q_values, reward_config, training_metadata, representation)` | Deterministic masked greedy policy; versioned atomic JSON save/load |
| `TutorPolicy.load(path)` | Rejects any file that is not `tutor-policy/1`, and names a shared-trainer policy when it recognises one |
| `RuleTutor`, `FirstEligibleTutor` (`MaskOrderTutor`), `RandomTutor` | Baselines |

`RuleTutor` now implements the existing adaptive rules without a learned table (preference, then uncompleted
content, then difficulty fit inside the mask). Before this round it returned the first action of the mask, so
it and `FirstEligibleTutor` made identical choices; `MaskOrderTutor` keeps that behaviour under its own name.

## Training loop (`src/agents/tutor_training.py`)

`train_tutor(episodes, seed, representation, reward_config, assessor, hyperparameters)` runs `LearningEnv`
episodes in which the fixed rule Assessor decides between CONTINUE and TAKE_FINAL and the Tutor picks the
learning activity. At every Tutor decision it computes `tutor_state_key`, chooses epsilon-greedily over
`tutor_actions`, applies `tutor_reward`, and updates the table with the shared tabular update. The bootstrap
target is zero when the episode ends **or** when the Assessor would take the final next, because from the
Tutor's side the fixed Assessor is part of the environment. Forced decisions are excluded from the update.

**Hyperparameters are not re-typed.** `shared_hyperparameters()` reads them from
`src/rl/training.py`'s signature: learning rate **0.15**, discount **0.98**, epsilon start **1.0**, floor
**0.05**, decay **0.9988 per completed episode**. Two corrections to the previous text:

1. The earlier claim about the delivered main policy was about a different artifact: `outputs/main_policy.json`
   records `epsilon_decay 0.992` over 600 episodes, while the shared trainer's **default** is 0.9988. This
   round uses the trainer default, as the corrective brief requires.
2. The schedule is run to completion. With decay 0.9988 the floor is reached after about 2495 episodes, so
   each fit uses **2500 episodes** and every saved fit ends at **final epsilon 0.05** (see
   `table_stats.csv` and `training_curves.csv`). The previous round stopped at 1500 episodes and epsilon
   0.165; that deviation is gone.

Training is deterministic given the seed: training `baseline_1200` again reproduced the saved table **byte
for byte** at 2500 episodes (`reproduction_check.csv`).

## Protocol

| Item | Value |
|---|---|
| Fits | 3 seeds (1200, 21200, 41200) per representation, 2500 episodes each |
| Validation | 30 seeds x 3 profiles from 2,000,000 (90 cases per policy) |
| Test | 300 seeds x 3 profiles from 1,000,000 (900 cases per policy), scored once after selection |
| Pilot gate | 1 fit (seed 1200), 10 seeds x 3 profiles from 3,000,000 |
| Audit | replay of each fit on the 90 validation cases |
| XAI | 300 logged decisions per selected fit (900 total, 682 voluntary) |

The selection rule was written to `selection.json` by `declare` **before any fit or score existed**:
highest mean validation official pass rate across the three fits; ties broken by lower mean attempts, higher
mean mastery gain, higher mean Tutor return, then the fixed representation order.

## Results: every representation and baseline (test set, 900 cases each)

| Policy | Official pass | Attempts | Mastery gain (pp) | Repetition | Tutor return |
|---|---:|---:|---:|---:|---:|
| **baseline (selected)** | **78.52% ± 0.17 pp** | 41.80 ± 0.25 | 14.89 ± 0.15 | 24.23% | 32.94 ± 0.96 |
| uncertainty | 78.44% ± 0.38 pp | 41.84 ± 0.22 | 14.91 ± 0.15 | 24.27% | 32.93 ± 0.92 |
| rich | 79.37% ± 1.85 pp | 41.97 ± 0.12 | 15.00 ± 0.15 | 24.67% | 32.30 ± 0.44 |
| rule baseline | 81.67% | 40.85 | 15.70 | 23.39% | 34.18 |
| first-eligible baseline | 83.89% | 42.12 | 16.29 | 20.91% | 38.64 |
| random baseline (seeded per case) | 80.11% | 43.05 | 14.72 | 25.47% | 31.73 |
| supplied main Q-policy used as Tutor | 77.22% | 43.09 | 14.72 | 25.46% | 32.29 |

Validation (used for the selection): baseline 82.59% ± 3.90 pp (41.81 ± 0.34 attempts, 16.73 pp gain),
uncertainty 81.85% ± 2.80 pp (41.77 ± 0.20, 16.76), rich 79.63% ± 2.80 pp (42.27 ± 0.62, 16.54). **The learned Tutor does not beat the rule or first-eligible
baseline on the test set.** It beats the supplied main policy used as a Tutor and sits close to a seeded
random Tutor.

**The selection moved once the schedule was completed.** An earlier run that stopped at 1500 episodes
(epsilon 0.165) selected `rich` on validation; with 2500 episodes and epsilon at its floor the rule selects
`baseline`. On the test set the three representations are within about one point of each other (78.44% to
79.37%) while the fit-to-fit SD of `rich` alone is 1.85 pp, so they are indistinguishable on this task; the
validation and test orderings also disagree. That sensitivity to training length is a result, not a nuisance, and it is the reason no
representation is claimed to be better.

## Pilot gate: do the richer representations change decisions?

One fit per representation (seed 1200), 639 voluntary states visited by the baseline fit on 10 pilot seeds
per profile.

| Representation | Decisions changed vs baseline | Share | Q keys visited | Table states |
|---|---:|---:|---:|---:|
| baseline | 0 / 639 | 0.00% | 262 | 3312 |
| uncertainty | 6 / 639 | 0.94% | 264 | 3312 |
| rich | 430 / 639 | 67.29% | 375 | 14134 |

**Check, do not assume — the uncertainty representation adds no new partition.** On 600 logged observations
the uncertainty key produces exactly the same 237 distinct states as the baseline key, with no baseline state
split and none merged (`representation_partition.csv`). Its six changed pilot decisions come from the
representation-dependent tie-break, not from new information. The `rich` key does split them (382 distinct
states). Table sparsity: baseline 3.01 tried actions per row (9972 rows / 3312 states); uncertainty identical;
rich 1.52 (21551 / 14134). The richer key fragments the table and pays for it in sparsity.

Distinct behaviour per training seed (identical per-episode outcomes on the 900 test cases = same behaviour):
all three representations are distinct in every seed.

## Audit of the learned tables

| Fit | Rows | Rows where an untried default wins | Share | Logged decisions | Untried-default wins | Share | Non-monotone | Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_1200 | 9972 | 174 | 1.74% | 1765 | 3 | 0.17% | 121 | 6.86% |
| baseline_21200 | 9892 | 192 | 1.94% | 1745 | 11 | 0.63% | 130 | 7.45% |
| baseline_41200 | 9899 | 195 | 1.97% | 1727 | 5 | 0.29% | 113 | 6.54% |
| uncertainty_1200 | 9972 | 174 | 1.74% | 1757 | 3 | 0.17% | 121 | 6.89% |
| uncertainty_21200 | 9892 | 192 | 1.94% | 1750 | 15 | 0.86% | 131 | 7.49% |
| uncertainty_41200 | 9899 | 195 | 1.97% | 1726 | 4 | 0.23% | 113 | 6.55% |
| rich_1200 | 21551 | 1572 | 7.29% | 1722 | 62 | 3.60% | 128 | 7.43% |
| rich_21200 | 21873 | 1583 | 7.24% | 1761 | 61 | 3.46% | 137 | 7.78% |
| rich_41200 | 21821 | 1557 | 7.14% | 1776 | 46 | 2.59% | 140 | 7.88% |

Definitions, corrected from the previous round: a row counts when its **best tried value is negative**, so
any eligible untried action's default zero beats it (the old count included rows with any negative value,
which is not the same thing). A logged decision counts as an untried-default win when the chosen activity has
no learned value **and** every tried activity in that row is negative. A non-monotone decision is one where
raising one skill's public mastery by one bin moves the choice, in the same skill, to a less advanced activity
(lesson < exercise < checkpoint < challenge). The learned policy is reported as learned; no vetoing
`*_guarded` variant was added, so nothing can be mistaken for the deployed policy. Examples of both defect
classes are in `audit_examples.csv`.

Convergence helps here: the untried-default share on the selected representation falls from 4.7%–5.2% in the
1500-episode run to 0.17%–0.63%, and the sparse `rich` table keeps the higher 2.6%–3.6%.

## Feature-importance XAI

Method, as implemented in `src/xai/feature_importance.py`:

- **Groups (7):** mastery, evidence, recent trend, budget, repetition, prerequisites/lessons, preferences.
- **Baselines (2):** `neutral` (mastery 0.5, no evidence, no recent scores, 20 attempts, no visits, no
  completed content, no preferences) and `low_mastery` (mastery 0.2, no evidence, no recent scores, no
  preferences). Both are declared interventions on public features, not counterfactual learners.
- **Value explained:** the chosen activity's Q margin over the best other eligible activity, under the
  authoritative mask. A zero margin means the learned table had no preference.
- **Shapley:** exact, over the 7 groups. That is **2^6 = 64 coalitions per group and 128 unique subsets per
  baseline** (the previous text said "at most 128 coalitions per feature group" and mentioned a 256-coalition
  limit; both were wrong and the limit does not exist). Coalitions are memoised, so a decision costs 128 table
  reads per baseline, 448 marginal terms in total.
- **Ablation:** one single-group reset per group from the full observation, reported alongside.
- **Decision source** is now explicit: `mask_only_one_action`, `mask_removed_higher_q_action` (the mask
  removed the highest-valued action before the table was read), `learned_q_value`,
  `untried_default_tie_break` (all surviving actions untried, so all score zero) or
  `deterministic_tie_break` (a real tie), with the deciding tie-break component named.
- **Sparsity warning** for a chosen activity with no learned value.

**What is claimed:** how much the learned table's margin for the chosen activity moves when one public feature
group is reset to a declared baseline. **What is not claimed:** causation, a statement about the real
learner, or that a feature would change learning if it changed in the world. Feature importance explains a
model, not a classroom.

### Validation of the explanations (682 logged decisions, 900 records, 3 selected fits)

| Check | Result |
|---|---|
| Decision sources | learned value 368 (40.9%), mask-removed-higher-Q 311 (34.6%), mask-only 218 (24.2%), untried-default tie-break 3 (0.3%) |
| Stability, mastery +1e-9 | same action 682 / 682; with a non-zero margin also same top group and sign 368 / 368 |
| Faithfulness | mean margin reduction 1.9491 from the top group vs 0.7364 from a random group; top group wins 247 / 368 (67.1%) |
| Model randomization (Q values shuffled) | top group changed 38 / 368 (10.3%); mean relative L1 change 2.50 |
| Shapley efficiency | largest \|sum(attributions) − value difference\| = 5.33e-15 |
| Baseline sensitivity | mean L1 between `neutral` and `low_mastery` attributions 1.3525; same top group 577 / 682 |

Global importance (mean |attribution| over the learned-value decisions, mean ± SD across the three fits):
mastery 0.4657 ± 0.0219, evidence 0.5118 ± 0.0141, budget 0.5017 ± 0.0315, repetition 0.3306 ± 0.0045,
recent trend 0.0000, prerequisites/lessons 0.0000, preferences 0.0000. Recent trend is zero because the
selected representation is `baseline`, whose key ignores it, so resetting the scores cannot move the decision;
the simulator sets no preferences, and the lesson-completion group did not move `ll` in the visited states.

Read the symmetry honestly: when several groups each change the state key on their own and the neighbouring
rows are untried, exact Shapley splits the margin equally between them. Equal mastery/evidence/budget values
in an example are a property of a sparse table, not evidence that the three matter equally for learning.

### How to read these checks

- **Strength — stability.** A 1e-9 perturbation of every mastery estimate left the action unchanged in
  682 of 682 decisions, and the top group and its sign unchanged in 368 of 368 decisions with a non-zero
  margin.
- **Strength — exactness.** The Shapley attributions sum to the value difference to floating-point noise
  (largest residual 5.33e-15 over both baselines), so the arithmetic is not an approximation.
- **Limitation — faithfulness is moderate.** Neutralizing the top group reduced the margin more than
  neutralizing a random group in 247 of 368 decisions (67.1%), mean reductions 1.95 against 0.74. The top
  group is usually, not always, the most influential under ablation.
- **Limitation — the randomization check is weak.** After shuffling the Q values the top group changed in
  only 38 of 368 decisions (10.3%), although the mean relative L1 change of the attribution vector was 2.50.
  The top-ranked group depends largely on the table structure and the state key, not only on the learned
  values, so the ranking is not a precise measure of what the policy learned.
- **Limitation — coverage.** Only 368 of the 900 logged decisions (40.9%) come from learned Q values. 34.6%
  are mask-driven (the mask removed a higher-Q action) and 24.2% had a single eligible action, so feature
  importance explains a minority of decisions; for the rest the mask reason is the explanation.
- **Limitation — three groups are structurally zero.** `recent_trend`, `prerequisites_lessons` and
  `preferences` have exactly zero importance for the selected `baseline` representation because its key does
  not use them. That is a property of the representation, not evidence that those features are irrelevant in
  general.
- **Limitation — no representation is claimed to be better.** On the 900 test cases the learned Tutor
  (baseline 78.52%, uncertainty 78.44%, rich 79.37%) does not beat the rule baseline (81.67%), first-eligible
  (83.89%) or random (80.11%); validation (90 cases) and test disagree on the ordering, and the three
  representations are within one point of each other. Non-monotone decisions stay at 6.5% to 7.9% of logged
  decisions in every fit.

### Published examples

`docs/phase2/feature_importance_examples.md` and `.json` hold the required cases (forced mask, mask-driven
choice, Q-driven lesson, Q-driven exercise, challenge/checkpoint, a `sparsity_warning` case, and one case per
profile). Every record stores its public observation, the logged decision and the full explanation, so the
decision and the explanation can be regenerated; `tests/test_tutor_final_stage.py` does exactly that.

## Handoffs

- **Person 3:** import `tutor_observation`, `tutor_actions`, `tutor_state_key`, `tutor_feature_vector` from
  `src.agents.tutor`; the Tutor only ever chooses non-final actions. `tutor_training.run_episode` is the
  reference joint loop against a fixed Assessor and shows where the Assessor's decision interleaves.
- **Person 4:** import `TutorRewardConfig` and `tutor_reward` for the reward, and
  `src.agents.tutor_training.train_tutor` for a working tabular loop. Trained tables live in
  `outputs/phase2/tutor/policies/<representation>_<seed>.json` and load with `TutorPolicy.load`. A shared
  trainer table cannot be loaded as a Tutor table, and `TutorPolicy.load` says so explicitly.
- **Person 5:** read `outputs/phase2/tutor/episodes_test.csv` (one row per episode and policy: `policy`,
  `profile`, `seed`, `official`, `passed`, `exit`, `attempts`, `mastery_gain`, `repeats`, `voluntary`,
  `forced`, `tutor_return`, `steps`). The same seeds and profiles are used for every policy, so paired
  comparisons and confidence intervals are possible; this round reports means and fit-to-fit SD only.
- **Person 6:** the snippet below runs and uses a file that exists (the selected fit in this round).
  How to read the checks when you present them: stability (682/682 same action, 368/368 same top group and
  sign) and Shapley efficiency (5.33e-15) are strengths; faithfulness is moderate (67.1% of decisions); the
  randomization check is weak (10.3% of top groups changed), so the ranking is not a precise measure of what
  the policy learned; feature importance covers only the 40.9% of logged decisions that came from learned
  values, the rest are mask-driven or forced; `recent_trend`, `prerequisites_lessons` and `preferences` are
  zero only because the selected key ignores them. See "How to read these checks" above.

```python
from src.agents.tutor import TutorPolicy, tutor_actions
from src.xai.feature_importance import explain_tutor_decision
from src.simulator import LearningEnv

policy = TutorPolicy.load("outputs/phase2/tutor/policies/baseline_1200.json")
env = LearningEnv(record_trajectory=False)
obs, _ = env.reset(profile="beginner", seed=1_000_000)
done = False
while not done:
    if not tutor_actions(obs):
        break
    action = policy(obs)
    explanation = explain_tutor_decision(obs, action, policy)
    obs, _, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
```

## Reproduction

```bash
python scripts/tutor_harness.py declare      # writes the selection rule before anything runs
python scripts/tutor_harness.py pilot        # representation gate (seed-1200 fits)
python scripts/tutor_harness.py study        # train, select on validation, score the test set once
python scripts/tutor_harness.py reproduce    # re-train one fit and compare the table byte for byte
python scripts/tutor_harness.py audit        # table and decision audit
python scripts/tutor_harness.py examples     # XAI validation and the published examples
python scripts/tutor_harness.py partition    # does the richer key split the observations?
python scripts/tutor_harness.py demo         # one traced episode -> interaction_example.jsonl
python scripts/tutor_harness.py report       # renders outputs/phase2/tutor/results.md
```

Each command is resumable (`parts/` holds finished work) and takes `--workers`, `--episodes`,
`--validation-seeds`, `--test-seeds`, `--pilot-seeds`, `--max-seconds`, `--out` and `--docs`. On one CPU,
`study` needs about twenty minutes of wall clock at 2500 episodes per fit, so run it in `--max-seconds`
chunks.

## Limits

- Fixed Assessor only; no joint training with Person 4, no integrated multi-agent experiment.
- The three representations are indistinguishable on the test set (differences under one point, SDs that
  overlap) and the validation and test orderings disagree. Completing the epsilon schedule changed which
  representation the rule selects, which is a warning against reading small gaps as real.
- Pass rates are high for every policy because the Assessor decides when the final is taken; the Tutor only
  chooses which activity is practised. The rule and first-eligible baselines beat every learned Tutor here.
- A learned value of zero is indistinguishable from an untried action. On the selected representation 0.17%
  to 0.63% of logged decisions were decided that way (2.6% to 3.6% on the sparse `rich` table); the audit
  quantifies it and the policy is left unchanged.
- Non-monotone decisions (6.5% to 7.9%) are a property of the learned tables, reported, not corrected.
- The uncertainty representation carries no information beyond the baseline key in the visited states.
- Feature importance is a model explanation; the faithfulness win rate (67%) shows the top group is usually
  but not always the most influential under ablation.
