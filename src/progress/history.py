"""Plot only snapshots that were actually stored for that attempt."""


def mastery_history(state):
    rows = []
    for index, attempt in enumerate(state.get("attempt_history", []), 1):
        for skill, value in attempt.get("mastery_after", {}).items():
            if value is not None:
                rows.append({"Attempt": index, "Skill": skill, "Mastery": value})
    return rows
