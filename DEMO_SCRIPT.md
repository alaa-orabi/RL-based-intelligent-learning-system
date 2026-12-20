# Five-minute demonstration

Start from `full_project`. Run `python scripts/run_two_student_demo.py` once to populate the two fictional demo records. Run `python -m streamlit run app/main.py` and open its local address. The measured policies and results are already included.

| Time | What to show | What to say or verify |
|---|---|---|
| 0:00–0:55 | Student Learning App → Initialize Learner → Begin with a default baseline. Open **Why this?** and **What else could I do?**. Finish the first lesson. | A new learner has zero evidence. Reading uses one attempt. The first scored activity updates the skill estimate. Point out optional pace, reading and practice preferences. |
| 0:55–1:50 | Results & Two-Student Demo → compare DEMO-A and DEMO-B. Open the Progress Dashboard for either learner. | Show the identical overall diagnostic scores alongside the different posterior gap sets and first recommendations. The charts plot actual scored attempts and recorded mastery. |
| 1:50–2:40 | Educator View → select the newly created code → pin an eligible activity from the alternatives → choose EDU-01 and a reason → Save guidance. Return to Student Learning App. | The student sees Recommended by educator. Show the time and reason in Guidance history. Clear guidance afterwards. The curriculum editor displays the graph, objective, cut-off and confirmation status. |
| 2:40–3:25 | Open `outputs/demo/journey.json` or run `python scripts/journey_demo.py`. | Follow conditional-statement review and later challenge for the beginner. Compare when the advanced learner reaches the challenge. A free revision leaves the activity budget unchanged. |
| 3:25–4:05 | Institution Indicators → Saved learners, then Simulated demonstration. | Show suppression for a small group. The simulation tab supplies a larger cohort with mastery quartiles, failures, repeats and item discrimination. All results on this page are aggregate. |
| 4:05–5:00 | Results & Two-Student Demo → policy comparison. Open FINAL_REPORT.md, then Responsible Use. | Compare completion and repetition with Phase 1, point out the budget-forced finals and simulator stress test. Show the progress export and deletion control on a disposable learner. |
