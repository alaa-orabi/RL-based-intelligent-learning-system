"""Content loading — Phase 0/2. Loads JSON files only. No scoring, no state logic."""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_json(path: str | Path) -> dict | list:
    """Load a JSON file. Raises FileNotFoundError / ValueError (invalid JSON)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Content file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def load_all_content(data_dir: str | Path | None = None) -> dict:
    """Load the complete Phase 1/2 content bank. Returns a dict of lists/dicts."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    curriculum = base / "curriculum"
    assessments = base / "assessments"
    return {
        "learning_outcome": load_json(curriculum / "learning_outcome.json"),
        "topics": load_json(curriculum / "topics.json")["topics"],
        "prerequisites": load_json(curriculum / "prerequisites.json")["prerequisite_map"],
        "lessons": load_json(curriculum / "lessons.json")["lessons"],
        "exercises": load_json(curriculum / "exercises.json")["exercises"],
        "diagnostic_questions": load_json(assessments / "diagnostic_questions.json")["questions"],
        "practice_questions": load_json(assessments / "practice_questions.json")["questions"],
        "final_questions": load_json(assessments / "final_questions.json")["questions"],
        "learners": load_json(base / "learners" / "sample_learner.json")["learners"],
    }
