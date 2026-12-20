# Simulator handoff

Use `src.simulator.LearningEnv` with `reset(profile=..., seed=...)` and `step(action_id)`. The policy receives only the returned public observation. The simulator delegates scoring and state transitions to the same learner API as the guided app. Training and streaming evaluation may use `record_trajectory=False` to avoid storing an entire path in memory. Full trajectories and their reproducible samples remain available through `scripts/generate_sample_trajectories.py`.

The [current contract](integration_contract.md) covers activity costs, checkpoints and challenge learning. Guesses, slips and learning rates are adjustable in `DynamicsConfig`. The uneven profile is held out of the training rotation. Hidden snapshots are for offline measurement. Analysis definitions, seed ranges and observed results are in [the final report](FINAL_REPORT.md).
