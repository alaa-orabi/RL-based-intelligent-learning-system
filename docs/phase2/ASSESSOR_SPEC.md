# Assessor agent | Phase 2 implementation and Phase 3 study

This component runs on the team's v1.3.0 Python Fundamentals project. At each environment step the Assessor decides whether to hand control to the Tutor or request the final. The simulator owns eligibility, the 60-attempt budget and final grading. The timing policy is learnable. The Phase 1 confidence rule remains available as a named baseline.

**Changed from the previous version:** the final stage adds three reward settings with a pilot gate, a boundary audit of the learned tables, an additive `boundary_warning` field and shorter educator sentences in the explainer, and a separate guarded variant. The frozen interface, the reference study in `outputs/phase2/assessor/` and all Phase 1 files are unchanged. New results are in `outputs/phase2/assessor_v2/`.

## State and available actions

Use the current public simulator observation. Project the three skills in the order variables_types, conditionals, loops. Keep the observed Beta mastery mean, evidence count, and the last two public practice scores. Read the live mastery threshold, remaining attempts, final availability, availability of a study activity, and official versus exit mode. The adapter may supply a ready-continue streak computed only from earlier Assessor decisions. Reset it at the beginning of each episode and whenever the preceding step was forced, not confident, or did not continue. Pass the terminal/truncated flag from the environment. Do not send the learner record, profile, answer keys or simulator's hidden state to either decision or explanation code.

The tabular key contains per-skill mastery bands (below target by more than 0.10, below target, at/above target), evidence bands (0–1, 2–3, 4+), remaining budget (0, 1–5, 6–15, 16+), the final-available flag and the streak (0, 1, 2+). A numeric vector additionally exposes the posterior variance and recent trend. With Beta(1,1) and unit evidence weights, posterior variance is m(1−m)/(n+3). Recent trend is the last score minus the previous score or zero when there are fewer than two scores.

| Situation | Actions | Attribution |
|---|---|---|
| Final locked, study available | CONTINUE | Forced by the eligibility mask |
| Official final unlocked, study available, positive budget | CONTINUE or TAKE_FINAL | Voluntary, learn and log a reward |
| Budget exhausted, FINAL001 eligible | TAKE_FINAL | Forced. The simulator distinguishes official final from exit evaluation |
| Final is the only eligible action | TAKE_FINAL | Forced by the action mask |
| Finished, truncated, or no actionable option | Empty list | Stop the loop |

TAKE_FINAL always maps to the eligible FINAL001. CONTINUE delegates an actual non-final activity to the Tutor. Keep checkpoints in the Tutor's action space. Confidence requires every skill to meet both the current mastery threshold and the four-item evidence floor. It governs the rule comparator and shapes rewards. An unlocked learned policy can choose either action while the choice is voluntary.

## Reward and training protocol

For a voluntary CONTINUE, subtract the attempt cost times the actual budget consumed, subtract a delay penalty if already confident, and add a small bonus for evidence that moves a skill toward the four-item minimum. For a voluntary TAKE_FINAL, use the terminal official-pass bonus or failure penalty and subtract the early-final penalty if the preceding observation was not confident. Only the aggregate final result is read. A forced action has reward zero and never updates an Assessor Q entry, including a forced pass or exit. The preceding voluntary transition still bears its own costs and bootstraps only when the next choice is voluntary. Tutor reward can reflect the value of a specific lesson or exercise. Assessor reward measures the timing of the assessment and the cost of waiting.

At each step project the observation, ask the Assessor first, then call the Tutor solely for CONTINUE. Execute one simulator action and record the Assessor transition. Write agent, step, observation_hash (SHA-256 of canonical projected JSON), action, reward, reason, forced, learning_signal, and the executed simulator action. For a forced exit classification use the simulator's final mode. Training exploration is flagged separately from a greedy policy decision. Evaluate greedily.

## Frozen integration interface

All functions below live in src/agents/assessor.py. Inputs and outputs use ordinary JSON-compatible Python values.

| Interface | Purpose |
|---|---|
| assessor_observation(obs, *, confident_continues=0, done=False) -> dict | Convert the public shared observation to an independent Assessor observation |
| assessor_actions(obs) -> list[str] | Authoritative abstract action mask, including an empty terminal mask |
| assessor_state_key(obs) -> str | Deterministic tabular key, shared by Q-learning and SARSA |
| assessor_feature_vector(obs) -> list[float] | Fixed-order numeric input for other policies |
| assessor_reward(transition, config) -> float | transition contains observation, action, next_observation |
| RuleAssessor()(obs), AlwaysFinalAssessor()(obs) -> str | Reproduce the confidence rule or take the earliest eligible final |
| AssessorPolicy(q_values, reward_config, training_metadata) | Greedy masked table, with conservative rule tie-break on equal values |
| policy.save(path), AssessorPolicy.load(path) | Versioned, JSON-safe interchange for Persons 3 and 4 |
| explain_assessor_decision(obs, action, policy) -> dict | Person 6 calls the same policy that made the decision |

Use the allowed actions from the environment after applying any upstream restrictions. Person 3 owns the two-agent loop. Person 4 owns joint Q-learning and SARSA training. The Person 1 harness uses the actual main v1.3 policy restricted to learning activities as the Tutor.

## Metrics for Person 5

Pass rate divides official passes by all episodes. Attempts are budgeted learning attempts per episode. For premature-final attribution use the pre-final state. Divide each split by all official finals, including passes and failures. Chosen too early counts voluntary official finals while not confident. Forced at budget counts non-confident official finals with zero remaining attempts. Report exit evaluations separately, including high-scoring exits. A forced, non-budget final from a custom action mask belongs in a separate audit column. Mean cumulative reward includes the sum of voluntary Assessor rewards per episode. Compare policies under a common reward configuration and record training-objective returns separately.

## Handoffs

Persons 3–4 receive this contract, reward code and a runnable log example. Person 5 receives the per-episode metrics and scoring conventions (`outputs/phase2/assessor_v2/episodes.csv` holds the rule, always-final and all 18 fits; `episodes_guarded.csv` holds the separate guarded rows). Person 6 receives 12 verified counterfactual examples, a runnable demo and an app snippet. The explanation dict gained two additive fields (`boundary_warning`, `smallest_change`); every earlier key keeps its meaning. The project-wide multi-agent demonstration and the team's final submission remain separate deliverables.

## Counterfactual search and the educator view

explain_assessor_decision(obs, action, policy) checks the logged action against the supplied deterministic policy. Pass exploratory=True when logging a random training draw. Forced decisions return the environment rule and an empty list. A voluntary decision with no flip in the search window has status no_witness.

For a voluntary state enumerate eligible ordinary practice forms in each skill, allowing future practice under the existing unlock. Forms with identical skill and item count have the same projection; use their first eligible identifier. Each binary item outcome updates the Beta mean and evidence count, appends a recent score and consumes one learning attempt. A multi-item exercise consumes all its items before the Assessor acts again. The standard search covers every such sequence of at most three counted attempts (configurable from one to four). It leaves at least one attempt, holds the current availability regime fixed, and never creates a forced final as a shortcut. Given an initial TAKE_FINAL, the intervention means hypothetically deferring the exam. Existing completed activities and past answers remain history.

Distance is the sum of the absolute changes in mastery, evidence count divided by 60, and mean of the last two scores for each skill, plus the change in remaining budget divided by 60, all divided by ten. Empty recent history has a neutral ranking value of 0.5. Ties at 12 decimal places prefer fewer changed features, then fewer attempts, then stable activity IDs and score order. Return the closest witness and up to two further distinct skill/direction patterns. Re-run the same policy on every returned observation. The nearest claim applies to this defined forward practice grid. A longer path, a checkpoint, or a changed curriculum may give a different answer. The detailed view (`why_not`) identifies the actual Q-value preference or the readiness rule, shows the changes that flip it, and labels hypothetical scores as a sensitivity example.

**Short educator sentence.** `sentence` now has one fixed shape: what the Assessor chose, the single smallest change that would flip it in learner terms, and a hypothetical label. Example: "The Assessor chose to continue learning. It would take the final instead after one more wrong answer in conditionals (hypothetical scores)." `smallest_change` carries the middle phrase alone. The earlier wording with the number of attempts left now lives only in `why_not`.

**Boundary warning.** `boundary_warning` is `None` unless a returned witness has at least one failed item, moves the decision from CONTINUE to TAKE_FINAL, and leaves the learner below the readiness requirement. It is then a dict with `kind`, `witness_index`, `failed_items`, `skills_below_threshold`, `skills_short_of_evidence`, `untried_actions` and `text`. `untried_actions` lists the actions that have no value in the table row of the witness. If one is untried, `text` reads "This switch after a failed item comes from sparse training data around this state; an educator may want to review it." If both were tried, `text` says the learned values are not monotone in mastery there. For a policy without a table the text names the supplied policy. The text is appended to `why_not`; when the closest witness is the flagged one, `sentence` also carries "Educator review suggested". The policy is never changed by the warning.

### Ten lines for Person 6

```python
from src.agents.assessor import AssessorPolicy, assessor_observation
from src.xai.counterfactual import explain_assessor_decision
from pathlib import Path
import json
folder = Path("outputs/phase2/assessor_v2")   # the selected table is byte-identical in outputs/phase2/assessor
choice = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
policy = AssessorPolicy.load(folder / "policies" / f"{choice['selected']}_{choice['representative_seed']}.json")
state = assessor_observation(shared_obs, confident_continues=streak)
decision = policy(state)
panel = explain_assessor_decision(state, decision, policy)
```

Use panel["sentence"] in the short view, panel["why_not"] and panel["counterfactuals"] in a details panel. When `panel["boundary_warning"]` is not None, show its `text` next to the sentence. Here shared_obs is the current v1.3 public observation and streak is the Assessor's episode-local memory. Skip the call on terminal states. The JSON and Markdown examples include the recorded observation, the original decision, concrete scored practice and the alternative action.

## Training, reward choice and interpretation

The local fixed-Tutor experiment uses one tabular Assessor per fit. Q-learning uses a 0.20 learning rate, a 0.95 discount and an epsilon-greedy schedule starting at 0.60, multiplied by 0.98 per episode down to 0.05. Each fit sees 120 episodes, rotating the three existing profiles. The three base training seeds are 1200, 21200 and 41200. Eighteen tables cover all three seeds and all six objectives. The nine tables of the reference study regenerate byte for byte and score identically (`reproduction_check.csv`). In the study the Tutor receives the actual v1.3 main policy and the non-final mask. Results describe this fixed-Tutor harness. Existing single-agent release results use a different decision path.

| Reward magnitude | balanced | early_strict (selected) | delay_strict | costly_attempts | harsh_failure | small_pass |
|---|---:|---:|---:|---:|---:|---:|
| Official pass | +8 | +8 | +8 | +8 | +8 | **+3** |
| Official failure | −6 | −6 | −6 | −6 | **−14** | −6 |
| Per counted learning attempt | −0.10 | −0.10 | −0.10 | **−0.50** | −0.10 | −0.10 |
| Voluntary final below confidence | −2 | **−6** | −2 | −2 | −2 | −2 |
| Voluntary CONTINUE while already confident | −0.45 | −0.45 | **−1.50** | −0.45 | −0.45 | −0.45 |
| Each new evidence item up to four per skill | +0.15 | +0.15 | +0.15 | +0.15 | +0.15 | +0.15 |

Bold marks the one weight that differs from balanced. The first three columns are the reference study. The last three were added in the final stage. Terminal rewards value the course outcome. Attempt cost prices the actual number of attempts, including multiple items in one exercise. Delay discourages waiting after readiness. The early penalty discourages elective, poorly supported finals. Capping the evidence bonus prevents farming it by repeating mastered work. For example, the selected objective awards +2 for a voluntary official pass taken below confidence. The same terminal pass while confident earns +8. During a compulsory action the Assessor earns zero. For the selected weights use policy.reward_config after loading the selected table. The default reward object is the common balanced scoring scale for apples-to-apples evaluation.

### Why three settings were added, and one was rejected

In the reference study balanced and delay_strict produced identical decisions, so the study effectively compared two settings. Before the full run a pilot trained one fit per candidate (seed 1200) and compared greedy decisions with balanced on every voluntary state visited on 30 pilot episodes (seeds from 3,000,000, disjoint from training, validation and test). Results are in `pilot.csv`:

| Candidate | Decisions changed vs balanced |
|---|---:|
| costly_attempts (attempt cost 0.50) | 137 of 224 (61.2%) |
| harsh_failure (failure −14) | 54 of 224 (24.1%) |
| small_pass (pass +3) | 37 of 224 (16.5%) |
| early_strict, delay_strict (reference) | 0 of 224 each |
| delay_extreme (delay 5.0) | 0 of 224, rejected |

delay_extreme changes no decision, so it was not carried into the study. The delay penalty does change Q-values (4 of 17 rows in the balanced versus delay_strict seed-1200 tables) but in no row does it flip the greedy action, and the two settings have identical outcomes on all 900 test episodes in all three seeds. Raising the weight further therefore does not make the setting informative. Two further facts from the same files: early_strict_1200 also makes the same decisions as balanced_1200 on the pilot states and on all 900 test episodes, so the early_strict advantage comes from seeds 21200 and 41200 only; and the six settings give 4, 4 and 5 distinct behaviours in seeds 1200, 21200 and 41200 (balanced and delay_strict coincide in every seed).

### Selection and results

The selection rule is unchanged: highest mean validation completion, then lowest chosen-early rate, forced-at-budget rate and attempts, then configuration order. The validation set uses 30 seeds beginning at 2,000,000 in each of the three profiles. The untouched test set has 300 seeds beginning at 1,000,000 per profile, matching the Phase 1 cases exactly, and was scored only after selection.

| Setting | Validation pass (mean of 3 fits) | Test pass (mean ± SD) | Test attempts | Chosen early | Forced early at budget |
|---|---:|---:|---:|---:|---:|
| balanced | 72.22% | 72.63% ± 3.19 pp | 38.16 ± 2.13 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp |
| early_strict | **80.37%** | 77.44% ± 1.85 pp | 42.00 ± 1.47 | 9.12% ± 12.09 pp | 21.64% ± 4.52 pp |
| delay_strict | 72.22% | 72.63% ± 3.19 pp | 38.16 ± 2.13 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp |
| costly_attempts | 69.26% | 70.30% ± 2.35 pp | 36.49 ± 0.94 | 53.01% ± 10.98 pp | 4.93% ± 4.19 pp |
| harsh_failure | 77.78% | 77.22% ± 2.31 pp | 41.49 ± 2.90 | 29.93% ± 17.62 pp | 13.77% ± 2.20 pp |
| small_pass | 77.41% | 76.74% ± 1.87 pp | 43.01 ± 1.35 | 16.55% ± 12.34 pp | 19.68% ± 6.60 pp |
| rule (reference) | n/a | 78.00% | 42.38 | 0.00% | 23.24% |
| always_final (reference) | n/a | 66.67% | 34.63 | 63.73% | 1.29% |

**No new setting won validation, so early_strict stays selected** and the representative fit is still seed 1200 (fixed in advance). harsh_failure and small_pass are within the fit-to-fit SD of early_strict on the test set, so three fits cannot separate them. costly_attempts clearly trades pass rate for fewer attempts. The representative early_strict_1200 fit achieved 75.33% official completion with 40.32 attempts per learner; the rule reached 78.00% with 42.38, and the earliest final 66.67% with 34.63. Across the 852 official finals of the representative fit, 195 were chosen below confidence and 140 were forced below confidence at zero budget; the rule's counts were 0 and 198.

### What the results do and do not show

- **The learned Assessor does not beat the confidence rule on pass rate.** The representative fit is 2.67 points lower (75.33% against 78.00%) and the three-fit mean is 0.56 points lower (77.44%). The other two early_strict fits are 0.78 and 0.22 points above the rule, inside the fit-to-fit SD of 1.85 points.
- **Its advantage is fewer attempts, and that advantage is small and not uniform.** The representative fit uses 2.05 fewer attempts than the rule (40.32 against 42.38). The three-fit mean saves only 0.38 attempts (42.00), less than the 1.47 SD, and the two other fits use slightly more attempts than the rule. This is a trade-off, not a win: the representative fit buys about two attempts per learner with 2.67 points of pass rate.
- **Training used a fixed Tutor.** Joint training with Person 4's trainer is still pending, so these numbers say nothing yet about two agents learning together.
- Rates come from simulated learners. Three fits per setting give only a rough sense of variability, and no confidence intervals are claimed here.

### Boundary audit of the learned tables

Hypothetical failed items sometimes move a learned decision toward the final even though the learner would still be below readiness. The audit (`boundary_audit.csv`, `boundary_examples.csv`, section "Boundary audit" of `results.md`) never edits a table. It scans all 18 tables, then replays every fit greedily on the 90 validation episodes and runs the production explainer on each distinct voluntary CONTINUE state.

| Fit | Rows | Final below target | …sparse | Non-monotone (supported) | CONTINUE states | Failed-item flips | …sparse |
|---|---:|---:|---:|---:|---:|---:|---:|
| early_strict_1200 (selected) | 16 | 3 | 2 | 1 | 352 | 143 (40.6%) | 135 |
| early_strict_21200 | 17 | 1 | 0 | 0 | 577 | 1 (0.2%) | 0 |
| early_strict_41200 | 20 | 4 | 4 | 1 | 539 | 3 (0.6%) | 3 |
| early_strict_guarded (3 fits) | n/a | n/a | n/a | n/a | 515, 577, 545 | 0, 0, 0 | 0 |

"Final below target" counts table rows whose greedy choice is TAKE_FINAL while a skill is below target. "Sparse" means at least one of the two actions has never been tried in that row, so the other action wins against the default value 0. "Non-monotone (supported)" means a neighbour with higher mastery or evidence in one skill has its own row and continues. Across all 18 tables 16 contain at least one supported non-monotone row (27 rows in total), and every one of the 18 fits has at least one flagged state. The values for the other fits are in `results.md`.

The example that prompted the audit is explained by the table itself: after the hypothetical failed conditionals item the learner lands in a row that stores only a CONTINUE value of −0.024. TAKE_FINAL was never tried there, so its default value 0 wins. This is sparse training data, which is why the warning says so only when the row confirms it. The representative fit is the worst of the three early_strict fits on this measure.

### Guarded variant (separate, not selected)

`GuardedAssessor` in `src/agents/assessor.py` wraps a learned table and vetoes a voluntary TAKE_FINAL while any skill is not ready. Forced decisions pass through and the table is not modified. It is scored as a separate row after selection and was not eligible for selection. Test results for the three early_strict fits are 78.00%, 78.78% and 78.22% official pass (mean 78.33% ± 0.40 pp) with 42.38, 43.09 and 42.81 attempts, and its audit shows no failed-item flip in any fit. However, its test outcomes equal the confidence rule's on 100% of episodes for seed 1200 and on 88.8% and 84.1% for the others. The guard therefore removes the illogical boundary by turning the learned policy into a near copy of the rule, and with it the small attempt saving. An educator who wants no early finals should use the rule or this wrapper; the learned table stays the policy under study.

### Checks on the examples

`python scripts/assessor_harness.py examples` regenerates `counterfactual_examples.{md,json}`: the nine original case types (same instances as before), two boundary-warning cases and one no_witness case. Perturbing loops mastery by 0.000000001 preserved the decision, status and top witness in 12 of 12 examples. The labelled policy reproduced the original decision in 12 of 12 and all 24 of 24 witness observations flipped it (`witness_verification.csv`); `tests/test_assessor_final_stage.py` repeats this independently and regenerates each stored explanation from its stored observation.

All figures, fitted policies and per-episode results are in [the final-stage experiment folder](../../outputs/phase2/assessor_v2/results.md). The three-setting reference study remains in [outputs/phase2/assessor](../../outputs/phase2/assessor/results.md). Cases are matched within each profile and seed. To share a trajectory, the harness reuses identical learning prefixes and forks the simulator at differing stopping times. A regression test checks the grouped and independent runs agree.

### Person 4 dependency and reproduction

The supplied v1.3.0 archive contains the single-agent trainer. The team's joint Q-learning/SARSA training script and a learned Phase 2 Tutor were not supplied. The completed reward study above trains the Assessor **with a fixed existing Tutor**. The joint-trainer rerun is pending Person 4's integration. Person 4 can use the frozen projection, mask, reward and JSON policy interfaces from their shared trainer, then export compatible Assessor tables named SETTING_SEED.json: nine for the reference study (balanced, early_strict, delay_strict) or 18 for the final-stage study (adding costly_attempts, harsh_failure, small_pass). The metadata must include the actual training seed. The harness can import those tables and compare them against the same fixed Tutor and held-out seeds. Measuring two simultaneously trained agents requires Person 3's joint environment and Person 5's evaluation.

From full_project with Python 3.12 (the final-stage study takes about three minutes on one core):

```text
python -m pip install -r requirements.txt
python scripts/assessor_harness.py demo
python -m pytest tests/test_assessor.py tests/test_assessor_final_stage.py -q
python scripts/validate.py
python -m pytest tests -q
python run_all.py --checks-only
python scripts/assessor_harness.py pilot
python scripts/assessor_harness.py study --workers 3
python scripts/assessor_harness.py audit
python scripts/assessor_harness.py examples
```

`study`, `pilot`, `audit`, `examples` and `report` default to `--study v2` (six settings, `outputs/phase2/assessor_v2/`). The study writes the audit itself, so `audit` alone is only needed to re-scan existing tables. To regenerate the three-setting reference study into a scratch folder use `--study v1 --out SOME_FOLDER`; its tables and result files match `outputs/phase2/assessor/` byte for byte, except that `comparison.csv` gains one guarded row. `examples` also writes `docs/phase2/counterfactual_examples.{md,json}`.

For imported tables use a separate output directory to preserve the reference studies. Example command:

```text
python scripts/assessor_harness.py study --models path/to/person4_tables --out outputs/phase2/person4_assessor_check
```

The Assessor, harness and explainer use the Python standard library and existing project modules. Dependencies for the original app and the test suite are already pinned in requirements.txt. The committed-release baseline exposed 29 public names in src/api.py (the original 27 plus export and deletion helpers). All original project files are preserved. When committing the team result, note that the original repository ignores generated outputs by default. Include the shipped outputs/phase2/assessor/ and outputs/phase2/assessor_v2/ results in the handoff. Logs of the final-stage test runs are in outputs/phase2/assessor_v2/verification/.

### تسليم الجزء بتاعك

لو معاك مشروع v1.3 بالفعل، فكّ ملف إضافات Person 1 داخل فولدر full_project اللي فيه src وscripts. لو استخدمت نسخة المشروع الكاملة، الجزء مدموج فيها. من نفس الفولدر شغّل أمر الديمو اللي فوق. الشخص 3 و4 يستلموا مواصفات القرار والمكافأة والكود، والشخص 5 يستلم جدول النتائج وتعريف المقامات (فولدر assessor_v2)، والشخص 6 يستلم ملف الأمثلة ومقتطف الدمج وحقل boundary_warning الجديد. الـ Assessor المتعلَّم مش بيتفوق على قاعدة الـ confidence في نسبة النجاح، وميزته محاولات أقل (صغيرة وغير ثابتة بين الـ fits)، والتدريب كان بـ Tutor ثابت وتدريب Person 4 المشترك لسه معلّق. في المناقشة اعرض مثال اختيار حر ومثال نفدت فيه المحاولات. سؤال الفريق المفتوح هو هل يفضل اختيار checkpoint ضمن صلاحية الـTutor، وده الاختيار المستخدم علشان كل نشاط يتنفّذ ويتحسب مرة واحدة.
