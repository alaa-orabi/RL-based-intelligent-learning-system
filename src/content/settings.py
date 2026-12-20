"""Validated, atomically published teaching configuration shared by app and simulator."""

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from src.common.constants import SKILL_IDS
from src.content.loader import DATA_DIR

CONFIG_FILE = DATA_DIR / "curriculum" / "settings.json"


def validate_settings(value):
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("objective"), str)
        or not value["objective"].strip()
    ):
        raise ValueError("Enter a learning objective.")
    threshold = value.get("mastery_threshold")
    if type(threshold) not in (float, int) or not 0 < threshold < 1:
        raise ValueError("The mastery threshold must be between zero and one.")
    if type(value.get("confirmed_by_educator")) is not bool:
        raise ValueError("Confirmation must be yes or no.")
    graph = value.get("prerequisites")
    if not isinstance(graph, dict) or set(graph) != set(SKILL_IDS):
        raise ValueError("The map must cover each curriculum skill.")
    for skill, parents in graph.items():
        if (
            not isinstance(parents, list)
            or not all(isinstance(p, str) and p in graph for p in parents)
            or len(set(parents)) != len(parents)
        ):
            raise ValueError("Each prerequisite must be a distinct curriculum skill.")

    def visit(skill, path):
        if skill in path:
            raise ValueError("The prerequisite map contains a cycle.")
        for parent in graph[skill]:
            visit(parent, path | {skill})

    for skill in graph:
        visit(skill, set())
    return deepcopy(value)


@lru_cache(maxsize=4)
def _read(path, stamp):
    return validate_settings(json.loads(path.read_text(encoding="utf-8")))


def curriculum_settings(path=None):
    path = Path(path or CONFIG_FILE)
    return deepcopy(_read(path, path.stat().st_mtime_ns))


def save_settings(value, path=None):
    path = Path(path or CONFIG_FILE)
    content = json.dumps(validate_settings(value), indent=2, ensure_ascii=False)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        f.write(content)
        temp = Path(f.name)
    try:
        os.replace(temp, path)
        _read.cache_clear()
    finally:
        temp.unlink(missing_ok=True)
