"""Generate the sample trajectories shared with Person 4 and Person 5 (Person 3).

Usage (from the project root):
    python scripts/generate_sample_trajectories.py

Writes agent-safe trajectories (no hidden true mastery) plus manifest.json into
data/simulator_samples/. Re-running overwrites the files with identical content
because every episode is seeded.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simulator import (  # noqa: E402
    PROFILE_NAMES, GapTargetingDemoPolicy, LearningEnv, RandomPolicy,
    SIMULATOR_SCHEMA_VERSION, run_episode, validate_trajectory, write_trajectory,
)

OUT_DIR = ROOT / "data" / "simulator_samples"
# (policy name, seed) pairs generated for every profile.
RUNS = (("heuristic", 0), ("heuristic", 1), ("random", 0))


def main() -> int:
    manifest = {"schema_version": SIMULATOR_SCHEMA_VERSION, "files": []}
    for profile in PROFILE_NAMES:
        for policy_name, seed in RUNS:
            env = LearningEnv(profile=profile, seed=seed)
            policy = (GapTargetingDemoPolicy(env.action_table) if policy_name == "heuristic"
                      else RandomPolicy(seed=seed))
            trajectory = run_episode(env, policy, profile=profile, seed=seed)
            validate_trajectory(trajectory)
            name = f"sample_{profile}_{policy_name}_seed{seed}.json"
            write_trajectory(trajectory, OUT_DIR / name)
            outcome = trajectory["outcome"]
            manifest["files"].append({
                "file": name, "profile": profile, "demo_policy": policy_name, "seed": seed,
                "num_steps": outcome["num_steps"], "attempts_used": outcome["attempts_used"],
                "termination_reason": outcome["termination_reason"],
                "course_completed": outcome["course_completed"],
            })
            print(f"{name:<44} steps={outcome['num_steps']:>3} attempts={outcome['attempts_used']:>2} "
                  f"-> {outcome['termination_reason']}")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote {len(manifest['files'])} trajectories + manifest.json to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
