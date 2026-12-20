# Person 6 Delivery (Phase 2): application, demo and report

All results come from a simulator, not real students.

## 1. What is delivered

| Item | Path |
|---|---|
| Two-agent demo with both XAI methods (app page) | `app/pages/multiagent_demo.py` |
| Phase 2 results page (Person 5's evaluation and the published XAI examples) | `app/pages/phase2_results.py` |
| Shared look of both Phase 2 pages | `app/ui/phase2_style.py` |
| One visual system for the whole app | `app/ui/theme.py` (see the table below) |
| Explained-episode engine used by the page and the script | `src/final_eval/joint_demo.py` |
| Command-line demo | `scripts/run_phase2_demo.py` |
| Tests (17) | `tests/test_person6_phase2.py` |
| Demo outputs and screenshots | `outputs/phase2/person6/` |
| Implementation Report (the PDF's required sections) | `docs/phase2/Phase2_Implementation_Report.docx` / `.pdf` |

### Team files changed (visual only)

The whole application now shares one look: the same page title, section headings and cards on every page, a
grouped sidebar that highlights the current page, and one stylesheet for Streamlit's own tables, metrics, alerts,
forms and charts. The pages' logic, labels, widget keys and tests did not change; all 446 tests pass.

| File | Owner | Change |
|---|---|---|
| `app/ui/theme.py` | Persons 1-2 | One stylesheet for all pages; page and section headers without the old banner card |
| `app/ui/state_manager.py` | Persons 1-2 | Sidebar links grouped (Learner / Educator and institution / Results) with an icon per page, current page highlighted |
| `app/main.py` | Persons 1-2 | Home page reorganised: six destination cards, then the selected learner, then the curriculum |
| `app/pages/educator_view.py` | Phase 1 | Shared header, section headings, three metrics at the top |
| `app/pages/institution_view.py` | Phase 1 | Shared header and section headings; controls on one row |
| `app/pages/responsible_use.py` | Phase 1 | Shared header; the three paragraphs shown as three cards |

The code reuses `run_joint_episode` (Person 3), `load_saved_pair` and the saved policies (Person 4),
`explain_assessor_decision` (Person 1), `explain_tutor_decision` (Person 2) and the result files of Person 5,
without changing them.

## 2. How to run (PowerShell, from the `full_project` folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app/main.py        # then "Phase 2: Two-Agent Demo" / "Phase 2: Results"
.\.venv\Scripts\python scripts/run_phase2_demo.py          # command-line demo, a few minutes with the coverage table
.\.venv\Scripts\python scripts/run_phase2_demo.py --coverage 0   # demo only, a few seconds
.\.venv\Scripts\python -m pytest tests -q                  # 446 tests
```

## 3. What the demo shows

The page shows one learner's episode: a learner card (result, attempt budget, mastery per skill, what each agent did),
an episode strip with one cell per step, the Assessor (violet) and Tutor (teal) panels with both explanations for
the selected step (Previous / Next), and the same learner with the three techniques. Both Phase 2 pages share the
style in `app/ui/phase2_style.py`.

- Pick a technique (Q-learning, SARSA, Double DQN), a training seed, a profile and a held-out test learner.
- The two agents play the learner with Person 4's saved policies. Every Assessor decision gets a counterfactual
  explanation, and every Tutor decision gets feature importance, on the exact observation the agent saw.
- The same learner is played by all three techniques side by side.
- The default case (Q-learning, seed 1200, intermediate learner 1,000,038) passes, and at step 21 both methods
  explain the same step.

## 4. Checks

- The demo episode reproduces Person 5's recorded row (pass, steps, attempts, both rewards) for the same policy and
  learner: 27 of 27 cases checked, and three of them are kept as tests.
- Explaining a decision never changes it (tested).
- Tutor attributions sum to the decision margin (tested).
- Both pages run headless without errors (tested), and they were checked in a browser.

## 5. Notes for the team

- Person 5's evaluation scores the Assessor reward with the environment's default early-final penalty (2.0), while
  Person 4 trained with 6.0. Decisions, pass rates, lengths and times are identical under both settings; only the
  Assessor reward column changes. The demo uses the same setting as Person 5, so its numbers match the tables.
- The Phase 1 single-agent number (84.7%) came from an earlier simulator. On the Phase 2 simulator the same code gives
  77.0%, which is the figure the report uses.
- Feature importance needs a Q-table, so the DQN Tutor's decisions are shown without attribution.
- The live student flow of the app still uses the Phase 1 single policy. Connecting it to the two agents is listed as
  Phase 3 work.
