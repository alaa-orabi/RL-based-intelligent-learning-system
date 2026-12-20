"""Person 3 sanity check: load frozen Tutor + Assessor policies and play one episode."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.assessor import AssessorPolicy
from src.agents.tutor_training import build_tutor, run_episode
from src.simulator import LearningEnv

tutor = build_tutor("learned", ROOT / "outputs/phase2/tutor/policies/baseline_1200.json")
sel = json.loads((ROOT / "outputs/phase2/assessor_v2/selection.json").read_text(encoding="utf-8"))
a_path = ROOT / "outputs/phase2/assessor_v2/policies" / f"{sel['selected']}_{sel['representative_seed']}.json"
assessor = AssessorPolicy.load(a_path)
row = run_episode(LearningEnv(), tutor, assessor, profile="beginner", seed=1_000_000)
print("assessor policy:", a_path.name)
print(row)
