"""Check Person 3's documents against the code: paths exist, commands run, code blocks run, claims hold.

Run from the project root:  python scripts/check_p3_docs.py [--full]
`--full` also runs the full test suite (slow); the evaluation command is shrunk to 3 episodes and written to a temp folder.
PowerShell-only lines (cd, Set-ExecutionPolicy, Activate.ps1, Get-FileHash, ...) are listed as NOT RUN: this script cannot test PowerShell.
Exit code 1 if anything fails. Save the output with:  python scripts/check_p3_docs.py > outputs/phase2/multiagent/docs_check.txt
"""
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DOCS = [ROOT / "docs/phase2" / n for n in ("HANDOFF_PERSON3_TO_PERSON4.md", "MULTIAGENT_ENV.md", "PERSON3_DELIVERY.md")]
DOCS = [d for d in DOCS if d.exists()]
GENERATED = ("outputs/phase2/multiagent_eval/", "outputs/phase2/multiagent_eval_smoke", "outputs/phase2/multiagent/docs_check.txt")            # created by the full evaluation command, not shipped
failures = []


def report(ok: bool, what: str, note: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  [{note}]" if note else ""))
    if not ok:
        failures.append(what)


def blocks(doc: Path, *langs):
    return [b for lang, b in re.findall(r"```(\w*)\n(.*?)```", doc.read_text(encoding="utf-8"), re.S) if lang in langs]


def check_paths() -> None:
    print("\n== 1. paths mentioned in the documents")
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        found = {m.rstrip(".,);:`") for m in re.findall(r"(?<![\w/.\\-])((?:src|scripts|tests|docs|outputs)[/\\][^\s`|'\"(),;]+)", text)}
        for raw in sorted(found):
            if any(c in raw for c in "<>*") or raw.endswith("..."):
                continue
            path = re.sub(r":\d+(-\d+)?$", "", raw.replace("\\", "/"))
            if path.startswith(GENERATED):
                report(True, f"{doc.name}: {path}", "created by the full evaluation command")
            else:
                report((ROOT / path).exists(), f"{doc.name}: {path}")


def check_commands(full: bool) -> None:
    print("\n== 2. commands in PowerShell blocks (python lines run here with / separators; cwd = project root)")
    for doc in DOCS:
        for block in blocks(doc, "powershell"):
            for line in re.sub(r"`\s*\n\s*", " ", block).splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if not line.startswith("python "):
                    report(True, f"{doc.name}: {line}", "NOT RUN: PowerShell-only line")
                    continue
                if "check_p3_docs.py" in line:
                    report(True, f"{doc.name}: {line}", "this script itself")
                    continue
                if "pytest tests -q" in line and not full:
                    report(True, f"{doc.name}: {line}", "NOT RUN here (use --full); the suite is run separately")
                    continue
                args = [a.replace("\\", "/") for a in line.split()[1:]]
                note = ""
                if "--episodes" in args:                      # shrink the long evaluation run
                    args[args.index("--episodes") + 1] = "3"
                    tmp = tempfile.mkdtemp()
                    args = [a for i, a in enumerate(args) if not (a == "--output-dir" or (i and args[i - 1] == "--output-dir"))]
                    args += ["--output-dir", tmp]
                    note = "shrunk to 3 episodes, temp output"
                proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=900)
                tail = (proc.stdout.strip().splitlines() or proc.stderr.strip().splitlines() or [""])[-1][:100]
                report(proc.returncode == 0, f"{doc.name}: {line}", f"{note}; last line: {tail}".strip("; "))


def check_python_blocks() -> None:
    print("\n== 3. python code blocks")
    from src.agents.assessor import assessor_state_key
    from src.agents.tutor import tutor_state_key
    handoff, env_doc = DOCS[0], DOCS[1]
    ns = {}
    for code in [b for b in blocks(handoff, "python") if "MultiAgentEnv(carry_streak=True)" in b or "assessor_state_key" in b]:
        exec(compile(code, "handoff block", "exec"), ns)       # blocks 3.1 and 3.3 share variables
    report("a_key" in ns and "t_key" in ns, "HANDOFF 3.1 + 3.3 blocks run", f"example Assessor key: {ns.get('a_key')}")
    recipe = [b for b in blocks(handoff, "python") if "pending, done" in b][0]
    counts = dict(assessor=0, tutor=0, tutor_bootstrapped=0)
    rng = random.Random(0)
    from src.multiagent import MultiAgentEnv
    local = dict(
        env=MultiAgentEnv(carry_streak=True),
        choose_assessor=lambda v: v.allowed_actions[0] if len(v.allowed_actions) == 1 else rng.choice(v.allowed_actions),
        choose_tutor=lambda v: rng.choice(v.allowed_actions))

    def update_assessor(o, bootstrap):
        assessor_state_key(o.observation); counts["assessor"] += 1

    def update_tutor(o, bootstrap):
        for rep in ("baseline", "uncertainty", "rich"):
            tutor_state_key(o.observation, rep)
        counts["tutor"] += 1; counts["tutor_bootstrapped"] += int(bootstrap)
    local.update(update_assessor=update_assessor, update_tutor=update_tutor)
    for profile, seed in (("beginner", 3), ("intermediate", 4), ("advanced", 5)):
        exec(recipe, dict(local, profile=profile, seed=seed))
    report(counts["assessor"] > 0 and counts["tutor"] > 0, "HANDOFF 3.5 recipe runs with stand-in policies", str(counts))
    example = [b for b in blocks(env_doc, "python") if "run_joint_episode(env, RuleAssessor()" in b][0]
    ns2 = {}
    exec(example, ns2)
    report(len(ns2["rows"]) == 2, "MULTIAGENT_ENV section 12 example runs", f"printed above; passed flag of first row: {ns2['rows'][0]['passed']}")


def check_claims() -> None:
    print("\n== 4. factual claims made in the documents")
    from src.agents.assessor import AssessorPolicy
    from src.agents.tutor_training import build_tutor, run_episode
    from src.agents.assessor import RuleAssessor
    from src.multiagent import MultiAgentEnv
    from src.multiagent.loop import LOG_FIELDS, run_joint_episode
    from src.simulator import LearningEnv, PROFILE_NAMES
    sel = json.loads((ROOT / "outputs/phase2/assessor_v2/selection.json").read_text(encoding="utf-8"))
    table = json.loads((ROOT / f"outputs/phase2/assessor_v2/policies/{sel['selected']}_{sel['representative_seed']}.json").read_text(encoding="utf-8"))
    streaks = sorted({int(k.rsplit(",", 1)[1]) for k in table["q_values"]})
    report(any(s > 0 for s in streaks), "the selected learned Assessor table has states with streak above 0", f"streak values present: {streaks}")
    rng = random.Random(0); state = rng.getstate(); rng.choice(["x"])
    report(rng.getstate() != state, "random.Random.choice on a one-element list consumes randomness (RandomTutor must be called when forced)")
    report(len(LOG_FIELDS) == 14, "interaction log events have 14 fields", str(len(LOG_FIELDS)))
    hp = json.loads((ROOT / "outputs/phase2/multiagent/trainer_hyperparameters.json").read_text(encoding="utf-8"))
    shared, harness = hp["tutor_and_shared_trainer"]["values"], hp["assessor_saved_policy"]["training_metadata"]
    report(shared["learning_rate"] != harness["learning_rate"] and shared["discount_factor"] != harness["discount"],
           "Assessor harness and shared trainer use different hyperparameters", "values: outputs/phase2/multiagent/trainer_hyperparameters.json")
    same, total = 0, 0
    for profile in PROFILE_NAMES:
        for seed in (1_000_000, 1_000_001, 1_000_002):
            old = run_episode(LearningEnv(record_trajectory=False), build_tutor("main"), RuleAssessor(), profile=profile, seed=seed)
            new = run_joint_episode(MultiAgentEnv(), RuleAssessor(), build_tutor("main"), profile=profile, seed=seed)
            total += 1; same += int(old == new)
    report(same == total, "the 'main' baseline Tutor works on the projected observation and matches run_episode", f"{same} of {total} episodes identical")


if __name__ == "__main__":
    full = "--full" in sys.argv
    print("Check of Person 3 documents:", ", ".join(d.name for d in DOCS))
    check_paths()
    check_commands(full)
    check_python_blocks()
    check_claims()
    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILED: ' + str(len(failures)) + ' check(s)'}")
    sys.exit(1 if failures else 0)
