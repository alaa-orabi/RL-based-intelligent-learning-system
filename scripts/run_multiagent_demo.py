"""Demo: one episode per profile on MultiAgentEnv with RuleAssessor + RuleTutor.

Writes outputs/phase2/multiagent/interaction_log.jsonl (one JSON object per agent decision) and
demo_summary.json, and prints the summary. Each episode is also replayed with `run_episode` and compared,
so the printed "identical" flag is a saved, reproducible check. Run: python scripts/run_multiagent_demo.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.assessor import RuleAssessor
from src.agents.tutor import RuleTutor
from src.agents.tutor_training import run_episode
from src.multiagent.env import MultiAgentEnv
from src.multiagent.loop import run_joint_episode, write_interaction_log
from src.simulator import PROFILE_NAMES, LearningEnv

OUT = ROOT / "outputs/phase2/multiagent"
SEED = 1_000_000                      # first test seed; every profile uses it


def same_trace(events, reference) -> bool:
    """Every field `run_episode` traced (except its raw `observation`) must exist and match in the new event."""
    def match(new, old):
        old = {k: v for k, v in old.items() if k != "observation"}
        return set(old) <= set(new) and all(new[k] == v for k, v in old.items())
    return len(events) == len(reference) and all(match(e, r) for e, r in zip(events, reference))


def main() -> None:
    env, log, summary = MultiAgentEnv(), [], []
    for profile in PROFILE_NAMES:
        events, reference = [], []
        row = run_joint_episode(env, RuleAssessor(), RuleTutor(), profile=profile, seed=SEED, trace=events.append)
        expected = run_episode(LearningEnv(record_trajectory=False), RuleTutor(), RuleAssessor(), profile=profile,
                               seed=SEED, trace=reference.append)
        log.extend(events)
        summary.append(dict(row, events=len(events), identical_row=row == expected, identical_trace=same_trace(events, reference)))
    path = write_interaction_log(log, OUT / "interaction_log.jsonl")
    (OUT / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for item in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in item.items()})
    print(f"wrote {len(log)} events to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
