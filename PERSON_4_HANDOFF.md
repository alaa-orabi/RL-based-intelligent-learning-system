# RL engine handoff

Both delivered policies use tabular Q-learning. The public state definition, reward settings, eligibility check, validation selection rule and fitted parameters are documented in [the final report](FINAL_REPORT.md). The current selection is recorded in [selection.json](outputs/experiments/selection.json). Use `python scripts/experiments.py train` to reproduce training. Use `app.student_flow.next_recommendation` when integrating a learner-facing page.
