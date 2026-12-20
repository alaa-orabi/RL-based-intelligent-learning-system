"""Rebuild the release from the project root with the current Python interpreter."""

import argparse
import ast
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
VERIFY = ROOT / "outputs" / "verification"


def run(args, log=None):
    command = [sys.executable, *args]
    env = {**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1"}
    if log:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        (VERIFY / log).write_text(result.stdout, encoding="utf-8")
        print(
            result.stdout
            if result.returncode
            else result.stdout.strip().splitlines()[-1],
            flush=True,
        )
        result.check_returncode()
    else:
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def scan():
    scanned = []
    for folder in ("src", "app"):
        for p in sorted((ROOT / folder).rglob("*.py")):
            scanned.append(p)
            code = p.read_text(encoding="utf-8")
            if re.search(r"\bTODO\b|\bsubprocess\b|\b(?:eval|exec)\s*\(", code):
                raise ValueError(f"Unexpected source marker in {p.relative_to(ROOT)}")
            ast.parse(code)
    message = f"Static scan: clean ({len(scanned)} Python files in src/ and app/)."
    (VERIFY / "static-scan.txt").write_text(message + "\n")
    print(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    VERIFY.mkdir(parents=True, exist_ok=True)
    run(["scripts/validate.py"], "final-validation.txt")
    run(["-m", "pytest", "tests", "-q", "--disable-warnings"], "final-tests.txt")
    scan()
    if args.checks_only:
        return
    for stage in ("train", "analyze"):
        run(["scripts/experiments.py", stage, "--workers", str(args.workers)])
    run(["scripts/evaluate_policies.py", "--workers", str(args.workers)])
    run(["scripts/final_results_table.py"])
    run(["scripts/generate_sample_trajectories.py"])
    run(["scripts/run_two_student_demo.py"])
    run(["scripts/journey_demo.py"])
    run(["scripts/verifytask5.py"], "policy-verification.txt")
    run(["scripts/build_report.py"])


if __name__ == "__main__":
    main()
