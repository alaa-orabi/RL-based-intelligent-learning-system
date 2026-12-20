# Person 3 delivery: multi-agent environment (Phase 2)

All results come from a simulator, not real students. The Assessor and the Tutor were each trained against a fixed
partner; no joint training has been done yet (Person 4's job). Phase 3 (stress tests, final documentation) was not
started.

## 1. Delivered files (one line each, paths relative to `full_project`)

Code
- `src/multiagent/__init__.py`: exports the environment classes.
- `src/multiagent/env.py`: `MultiAgentEnv`, two-agent wrapper of `LearningEnv` (own view, mask, reward, `forced`, `learning_signal` per agent).
- `src/multiagent/loop.py`: `run_joint_episode`, `write_interaction_log`, `split_for_seed`, the 14-field log schema.
- `src/multiagent/metrics.py`: Wilson interval, premature-final flags, McNemar, paired bootstrap, convergence helpers.

Tests
- `tests/test_multiagent_env.py`: 19 tests (equivalence with `run_episode`, forced decisions, masks, seeds, hidden data, determinism, streak default, metrics, evaluation smoke test).

Scripts
- `scripts/run_multiagent_demo.py`: plays one episode per profile and writes the interaction log and `demo_summary.json`.
- `scripts/evaluate_multiagent.py`: evaluates fixed Assessor/Tutor pairs (outcome metrics, paired comparison, learning-curve convergence, charts).
- `scripts/print_trainer_hyperparameters.py`: reads the trainer hyperparameters from code and writes them to JSON.
- `scripts/check_p3_docs.py`: runs the commands and code blocks of my two docs and checks their claims.
- `scripts/_p3_sanity.py`: loads the frozen policies and plays one episode.

Docs
- `docs/phase2/MULTIAGENT_ENV.md`: design, review of the first design (F1-F13), open questions.
- `docs/phase2/HANDOFF_PERSON3_TO_PERSON4.md`: what Person 4 needs for joint training.
- `docs/phase2/PERSON3_DELIVERY.md`: this file.

Saved outputs (`outputs/phase2/multiagent/`)
- `interaction_log.jsonl`, `demo_summary.json`, `demo_stdout.txt`: demo run.
- `trainer_hyperparameters.json`: hyperparameters read from the code.
- `equivalence_count.txt`: how many episode pairs the equivalence test compares.
- `pytest_new_tests.txt`, `pytest_before_packaging.txt`: pytest summaries.
- `docs_check.txt`: output of `scripts/check_p3_docs.py`.
- `outputs/phase2/multiagent_eval_test30/`: nine files from a 30-episode test run of the evaluation script (a smoke test, not the final evaluation).

## 2. Commands (project root, Windows PowerShell, venv active)

```powershell
cd full_project
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q
python -m pytest tests\test_multiagent_env.py -q
python scripts\run_multiagent_demo.py
python scripts\print_trainer_hyperparameters.py
python scripts\evaluate_multiagent.py --episodes 300 --policy rule=rule,rule --policy learned=selected,learned
python scripts\check_p3_docs.py
```

The last evaluation command is the full run; it writes to `outputs/phase2/multiagent_eval/` by default.
It has not been run for this package (see section 5). I could not run any
PowerShell-only line (`Set-ExecutionPolicy`, `Activate.ps1`); the Python lines were run on Linux with `/` separators.

## 3. Test count

`python -m pytest tests -q`: **403 passed** (384 existing + 19 new), run 2026-12-15 08:53 UTC on a Linux copy
(`outputs/phase2/multiagent/pytest_before_packaging.txt`). Not yet run on Windows.

## 4. New files (compared by SHA-256 against the original upload; nothing changed, nothing deleted)

- `docs/phase2/HANDOFF_PERSON3_TO_PERSON4.md`
- `docs/phase2/MULTIAGENT_ENV.md`
- `docs/phase2/PERSON3_DELIVERY.md`
- `outputs/phase2/multiagent/demo_stdout.txt`
- `outputs/phase2/multiagent/demo_summary.json`
- `outputs/phase2/multiagent/docs_check.txt`
- `outputs/phase2/multiagent/equivalence_count.txt`
- `outputs/phase2/multiagent/interaction_log.jsonl`
- `outputs/phase2/multiagent/pytest_before_packaging.txt`
- `outputs/phase2/multiagent/pytest_new_tests.txt`
- `outputs/phase2/multiagent/trainer_hyperparameters.json`
- `outputs/phase2/multiagent_eval_test30/convergence_by_seed.csv`
- `outputs/phase2/multiagent_eval_test30/convergence_summary.csv`
- `outputs/phase2/multiagent_eval_test30/episodes.csv`
- `outputs/phase2/multiagent_eval_test30/learning_curves.png`
- `outputs/phase2/multiagent_eval_test30/paired_comparisons.csv`
- `outputs/phase2/multiagent_eval_test30/pass_rate.png`
- `outputs/phase2/multiagent_eval_test30/results.md`
- `outputs/phase2/multiagent_eval_test30/summary.csv`
- `outputs/phase2/multiagent_eval_test30/summary.json`
- `scripts/_p3_sanity.py`
- `scripts/check_p3_docs.py`
- `scripts/evaluate_multiagent.py`
- `scripts/print_trainer_hyperparameters.py`
- `scripts/run_multiagent_demo.py`
- `src/multiagent/__init__.py`
- `src/multiagent/env.py`
- `src/multiagent/loop.py`
- `src/multiagent/metrics.py`
- `tests/test_multiagent_env.py`

Total: 30 new files. Changed: 0. Deleted: 0. No file in `src/agents`, `src/xai`, `src/simulator`, `src/rl` or any existing test was edited.

## 5. Known limits

- Simulator only; nothing here says anything about real students.
- Behaviour is identical to `run_episode`, not to `scripts/assessor_harness.py`: the Assessor streak is 0 by default (`carry_streak=False`). Which one the team wants is open.
- `iter_transitions` and `finalize_tutor_transition` are not written; the Tutor bootstrap rule is open.
- Upper bounds of the test and validation seed ranges are my reading of the task rule (next split's start).
- The full 300-episode evaluation (`outputs/phase2/multiagent_eval/`) was not run, and there is no `REPORT_SECTION_ENVIRONMENT.md`; neither file is part of this delivery.
- In the existing Tutor training log `outputs/phase2/tutor/training_curves.csv`, the `baseline` and `uncertainty` rows are identical; I did not investigate why.
- No PowerShell was available to me; Windows-specific commands are unverified.

## 6. Still open

- Joint training of Assessor and Tutor (Person 4).
- Q-learning vs SARSA comparison.
- Phase 3: stress tests and final documentation.
