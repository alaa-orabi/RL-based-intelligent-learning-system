# Personalized Learning Path Recommendation

A Python and Streamlit teaching prototype for Python Fundamentals. The guided student path, educator oversight, institution indicators, responsible-use controls and fitted policies run locally. The release was validated with **280 passing tests**. The unmodified Phase 1 baseline passed **257 tests**. [Verification](DELIVERY.md)

## Start the app

Open a terminal in `full_project`. Use Python 3.12 and the matching interpreter throughout.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/main.py
```

Open the local address printed by Streamlit. Trained policies, comparison tables and charts ship in `outputs/`. Use the sidebar to move between perspectives. New live records use random learner codes. The guided app offers a diagnostic or an unassessed baseline. To load the two fictional demonstration learners into the dashboard, run `python scripts/run_two_student_demo.py` with the virtual environment's interpreter.

## Reproduce the work

After activating the environment, use the commands below. You can also substitute the full Python path used above.

```bash
python run_all.py --checks-only
python run_all.py --workers 4
```

The complete command validates content, runs tests and the static scan, trains both policies and ablations, selects reward settings on validation cases, evaluates all policies, generates tables/charts, refreshes simulator samples, replays the demos and builds the final report. The checks-only option leaves fitted policies and experiment outputs in place. All dependencies used directly by the release are pinned. A CI workflow runs validation and pytest on Linux, macOS and Windows.

For an independent Phase 1 replay, clone the included history to a separate folder, check out the `phase1` tag there, then run `python scripts/replay_phase1.py PATH_TO_PHASE1_CHECKOUT` from the current project. The archived original episode tables and the measured baseline replay are in `outputs/evaluation_v1/`.

## Deliverables

| File | Purpose |
|---|---|
| [FINAL_REPORT.md](FINAL_REPORT.md) | Architecture, RL formulation, primary and stress results, limitations |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | Five-minute presentation |
| [DECISIONS.md](DECISIONS.md) | Defaults and people who should confirm them |
| [integration_contract.md](integration_contract.md) | Schema, public interfaces, evidence, budget and privacy |
| [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md) | PDF requirement → code → test |
| [DELIVERY.md](DELIVERY.md) | Work packages, exact checks and release comparison |
| [FILE_CHANGES.md](FILE_CHANGES.md) | Source and output inventory relative to Phase 1 |
| [outputs/final_results/](outputs/final_results/) | CSV, JSON, Markdown tables and PNG charts |

Runtime records default to `.runtime/learner_states/`. Set `PLS_DEMO_STATE_DIR` to choose another directory. The compiled curriculum is supplied in `data/` and the validated educator settings are in `data/curriculum/settings.json`. The app is intended for a trusted local operator with simulated or pseudonymous demo records.
