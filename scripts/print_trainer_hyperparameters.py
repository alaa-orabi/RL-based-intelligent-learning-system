"""Write the hyperparameters the two existing trainers use, read from code and from saved policies (no retyping).

* Tutor / shared trainer: `shared_hyperparameters()` in src/agents/tutor_training.py, which reads the defaults of
  `train_q_learning` in src/rl/training.py.
* Assessor: the harness (scripts/assessor_harness.py) uses its own literals and records them in each saved
  policy's `training_metadata`; they are read back from the selected policy here.
Output: outputs/phase2/multiagent/trainer_hyperparameters.json. Run: python scripts/print_trainer_hyperparameters.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.assessor import AssessorPolicy
from src.agents.tutor import TutorPolicy
from src.agents.tutor_training import shared_hyperparameters

selection = json.loads((ROOT / "outputs/phase2/assessor_v2/selection.json").read_text(encoding="utf-8"))
assessor_file = ROOT / "outputs/phase2/assessor_v2/policies" / f"{selection['selected']}_{selection['representative_seed']}.json"
tutor_file = ROOT / "outputs/phase2/tutor/policies/baseline_1200.json"
result = dict(
    tutor_and_shared_trainer=dict(source="shared_hyperparameters() in src/agents/tutor_training.py",
                                  values={k: float(v) for k, v in shared_hyperparameters().items()}),
    tutor_saved_policy=dict(file=str(tutor_file.relative_to(ROOT)),
                            training_metadata=TutorPolicy.load(tutor_file).training_metadata),
    assessor_saved_policy=dict(file=str(assessor_file.relative_to(ROOT)),
                               training_metadata=AssessorPolicy.load(assessor_file).training_metadata),
)
out = ROOT / "outputs/phase2/multiagent/trainer_hyperparameters.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(result, indent=2, sort_keys=True))
print("wrote", out.relative_to(ROOT))
