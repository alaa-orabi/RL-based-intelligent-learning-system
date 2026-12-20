"""Shared dynamic learner selection, persistence, and cross-page synchronization.

All three Streamlit pages consume the exact same authoritative learner state
via this module. Original files in ``data/learners/`` are never mutated; any
runtime updates to sample or demonstration learners are persisted into the
writable demo directory (overridable via ``PLS_DEMO_STATE_DIR``).
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.content.settings import curriculum_settings
from src.api import (  # noqa: E402
    generate_progress_summary,
    get_eligible_activities,
    get_exercises,
    get_feedback,
    get_learning_outcome,
    get_lessons,
    get_topics,
    identify_gaps,
    initialize_learner_state,
    load_learner_state,
    save_learner_state,
)
from src.common.constants import (  # noqa: E402
    CURRICULUM_ID,
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    SKILL_IDS,
)
from src.content.loader import load_all_content  # noqa: E402

MAX_LEARNER_ID_LENGTH = 32
_LEARNER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_DEMO_DIR = _ROOT / ".runtime" / "learner_states"
_SELECTED_LEARNER_KEY = "selected_learner_id"
_SNAPSHOTS_KEY = "pls_learner_snapshots"
_SUBMISSIONS_KEY = "pls_last_submissions"


def validate_learner_id(learner_id: str) -> str:
    """Validate and canonically normalize a learner ID to uppercase ASCII."""
    if not isinstance(learner_id, str):
        raise ValueError("Learner ID must be a non-empty string")
    trimmed = learner_id.strip()
    if not trimmed:
        raise ValueError("Learner ID must not be empty")
    if "/" in trimmed or "\\" in trimmed or ".." in trimmed:
        raise ValueError(
            "Learner ID must not contain path separators or traversal sequences"
        )
    if len(trimmed) > MAX_LEARNER_ID_LENGTH:
        raise ValueError(
            f"Learner ID exceeds maximum length of {MAX_LEARNER_ID_LENGTH} characters"
        )
    if not _LEARNER_ID_PATTERN.fullmatch(trimmed):
        raise ValueError(
            "Learner ID may only contain ASCII letters, digits, hyphens (-), and underscores (_)"
        )
    return trimmed.upper()


def get_demo_state_dir(base_dir: str | Path | None = None) -> Path:
    """Return the writable directory used for persisted demonstration states."""
    if base_dir is not None:
        return Path(base_dir)
    env_dir = os.environ.get("PLS_DEMO_STATE_DIR")
    return Path(env_dir) if env_dir else _DEFAULT_DEMO_DIR


def get_demo_state_path(learner_id: str, base_dir: str | Path | None = None) -> Path:
    """Return the persisted JSON file path for a strictly validated learner ID."""
    canonical_id = validate_learner_id(learner_id)
    return get_demo_state_dir(base_dir) / f"{canonical_id}_state.json"


def _sample_learners_map() -> dict[str, dict]:
    return {
        validate_learner_id(item["learner_id"]): deepcopy(item)
        for item in load_all_content()["learners"]
        if isinstance(item, dict) and item.get("learner_id")
    }


def _find_case_insensitive_state_path(canonical_id: str, demo_dir: Path) -> Path | None:
    """Locate any state file matching ``canonical_id`` case-insensitively on any OS."""
    target_name = f"{canonical_id}_state.json".lower()
    if not demo_dir.exists():
        return None
    for path in sorted(demo_dir.glob("*_state.json")):
        if path.name.lower() == target_name:
            return path
    return None


def _load_verified_learner_state(state_path: Path, expected_id: str) -> dict:
    """Load a persisted JSON state and verify its internal ``learner_id`` matches."""
    loaded = load_learner_state(state_path)
    stored_raw = loaded.get("learner_id")
    try:
        stored_id = validate_learner_id(stored_raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid internal learner_id '{stored_raw}' in persisted file '{state_path.name}'"
        ) from exc
    if stored_id != expected_id:
        raise ValueError(
            f"Learner ID mismatch in '{state_path.name}': "
            f"expected '{expected_id}', found '{stored_id}'"
        )
    return loaded


def list_available_learners(base_dir: str | Path | None = None) -> list[dict]:
    """Dynamically discover all sample and persisted demonstration learners."""
    demo_dir = get_demo_state_dir(base_dir)
    samples = _sample_learners_map()

    persisted: dict[str, Path] = {}
    if demo_dir.exists():
        for path in sorted(demo_dir.glob("*_state.json")):
            try:
                loaded = load_learner_state(path)
                lid = validate_learner_id(loaded["learner_id"])
            except (OSError, ValueError, TypeError, KeyError):
                continue
            expected_filename = f"{lid}_state.json".lower()
            if path.name.lower() != expected_filename:
                continue
            if lid not in persisted:
                persisted[lid] = path

    entries: list[dict] = []
    seen: set[str] = set()
    for lid in samples:
        seen.add(lid)
        if lid in persisted:
            entries.append({
                "learner_id": lid,
                "source": "persisted_from_sample",
                "source_label": "Persisted Demo (Sample Baseline)",
                "state_path": persisted[lid],
            })
        else:
            entries.append({
                "learner_id": lid,
                "source": "sample_learner",
                "source_label": "Sample Learner (Read-Only Baseline)",
                "state_path": get_demo_state_path(lid, base_dir),
            })

    for lid, path in sorted(persisted.items()):
        if lid not in seen:
            entries.append({
                "learner_id": lid,
                "source": "persisted_demo",
                "source_label": "Persisted Demo Learner",
                "state_path": path,
            })

    if not entries:
        entries.append({
            "learner_id": "DEMO001",
            "source": "new_demo",
            "source_label": "New Demo Learner",
            "state_path": get_demo_state_path("DEMO001", base_dir),
        })
    return entries


def get_active_learner_state(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> tuple[dict, Path, str]:
    """Load the authoritative state for ``learner_id`` without mutating ``data/``.

    Returns ``(state, writable_state_path, source_label)``.
    """
    canonical_id = validate_learner_id(learner_id)
    demo_dir = get_demo_state_dir(base_dir)
    state_path = get_demo_state_path(canonical_id, base_dir)
    existing_path = (
        state_path
        if state_path.exists()
        else _find_case_insensitive_state_path(canonical_id, demo_dir)
    )
    samples = _sample_learners_map()

    if existing_path is not None and existing_path.exists():
        loaded = _load_verified_learner_state(existing_path, canonical_id)
        label = (
            "Persisted Demo (Sample Baseline)"
            if canonical_id in samples
            else "Persisted Demo Learner"
        )
        return loaded, existing_path, label

    if canonical_id in samples:
        sample = samples[canonical_id]
        if "skills" in sample:
            baseline = deepcopy(sample)
            baseline.setdefault("persistence", {})["revision"] = "absent"
            return baseline, state_path, "Sample Learner (Read-Only Baseline)"

    fresh = initialize_learner_state(canonical_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(fresh, state_path)
    return (
        _load_verified_learner_state(state_path, canonical_id),
        state_path,
        "Persisted Demo Learner",
    )


def commit_learner_state(
    updated_state: dict,
    state_path: str | Path,
) -> dict:
    """Persist ``updated_state`` atomically and reload the verified state."""
    expected_id = validate_learner_id(updated_state["learner_id"])
    save_learner_state(updated_state, state_path)
    return _load_verified_learner_state(Path(state_path), expected_id)


def reset_learner_state(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> tuple[dict, Path, str]:
    """Reset a learner back to its baseline (sample baseline or zero-evidence state)."""
    canonical_id = validate_learner_id(learner_id)
    demo_dir = get_demo_state_dir(base_dir)
    state_path = get_demo_state_path(canonical_id, base_dir)
    existing_path = state_path if state_path.exists() else _find_case_insensitive_state_path(canonical_id, demo_dir)
    samples = _sample_learners_map()
    if canonical_id in samples:
        if existing_path is not None and existing_path.exists():
            existing_path.unlink()
        return deepcopy(samples[canonical_id]), state_path, "Sample Learner (Read-Only Baseline)"
    fresh = initialize_learner_state(canonical_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(fresh, state_path)
    return _load_verified_learner_state(state_path, canonical_id), state_path, "Persisted Demo Learner"


def create_new_demo_learner(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> tuple[dict, Path, str]:
    """Initialize and persist a new zero-evidence demonstration learner."""
    canonical_id = validate_learner_id(learner_id)
    samples = _sample_learners_map()
    if canonical_id in samples:
        raise ValueError(f"{canonical_id} is a reserved sample learner ID; choose a new demo ID")

    demo_dir = get_demo_state_dir(base_dir)
    state_path = get_demo_state_path(canonical_id, base_dir)
    existing_path = state_path if state_path.exists() else _find_case_insensitive_state_path(canonical_id, demo_dir)
    if existing_path is not None and existing_path.exists():
        raise ValueError(
            f"Learner ID '{canonical_id}' already exists (case-insensitive match with '{existing_path.stem.removesuffix('_state')}')"
        )

    if demo_dir.exists():
        for path in sorted(demo_dir.glob("*_state.json")):
            try:
                loaded = load_learner_state(path)
                existing_id = validate_learner_id(loaded.get("learner_id", ""))
            except (OSError, ValueError, TypeError):
                continue
            if existing_id == canonical_id:
                raise ValueError(
                    f"Learner ID '{canonical_id}' already exists in '{path.name}'"
                )

    fresh = initialize_learner_state(canonical_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(fresh, state_path)
    return _load_verified_learner_state(state_path, canonical_id), state_path, "Persisted Demo Learner"


def build_full_activity_catalog(
    lessons: list[dict] | None = None,
    exercises: list[dict] | None = None,
) -> list[dict]:
    """Return the canonical full activity catalog consumed by eligibility & summary."""
    lesson_list = lessons if lessons is not None else get_lessons()
    exercise_list = exercises if exercises is not None else get_exercises()
    activities = [
        {**lesson, "activity_id": lesson["lesson_id"], "activity_type": "lesson"}
        for lesson in lesson_list
    ]
    activities.extend(
        {**ex, "activity_id": ex["exercise_id"], "activity_type": "practice"}
        for ex in exercise_list
    )
    activities.extend([
        {
            "activity_id": DIAGNOSTIC_ASSESSMENT_ID,
            "assessment_id": DIAGNOSTIC_ASSESSMENT_ID,
            "activity_type": "diagnostic",
        },
        {
            "activity_id": FINAL_ASSESSMENT_ID,
            "assessment_id": FINAL_ASSESSMENT_ID,
            "activity_type": "final",
            "assessment_mode": "official_final",
        },
        {
            "activity_id": FINAL_ASSESSMENT_ID,
            "assessment_id": FINAL_ASSESSMENT_ID,
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
        },
    ])
    return activities


def build_assessment_catalog() -> list[dict]:
    """Return descriptors for diagnostic, individual PRAC assessments, and final."""
    catalog: list[dict] = [
        {
            "activity_id": DIAGNOSTIC_ASSESSMENT_ID,
            "assessment_id": DIAGNOSTIC_ASSESSMENT_ID,
            "activity_type": "diagnostic",
            "title": "Diagnostic Assessment (DIAG001)",
            "skill_ids": list(SKILL_IDS),
        }
    ]
    prac_entries: list[tuple[str, dict]] = []
    for exercise in get_exercises():
        for qid in exercise.get("question_ids", []):
            prac_id = f"PRAC{int(qid[2:]):03d}"
            prac_entries.append((prac_id, exercise))
    for prac_id, exercise in sorted(prac_entries, key=lambda item: item[0]):
        catalog.append({
            "activity_id": exercise["exercise_id"],
            "assessment_id": prac_id,
            "exercise_id": exercise["exercise_id"],
            "lesson_id": exercise["lesson_id"],
            "skill_id": exercise["skill_id"],
            "skill_ids": [exercise["skill_id"]],
            "activity_type": "practice",
            "title": f"{prac_id} — {exercise['title']} ({exercise['exercise_id']})",
        })
    catalog.extend([
        {
            "activity_id": FINAL_ASSESSMENT_ID,
            "assessment_id": FINAL_ASSESSMENT_ID,
            "activity_type": "final",
            "assessment_mode": "official_final",
            "title": "Official Final Assessment (FINAL001)",
            "skill_ids": list(SKILL_IDS),
        },
        {
            "activity_id": FINAL_ASSESSMENT_ID,
            "assessment_id": FINAL_ASSESSMENT_ID,
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
            "title": "Exit Evaluation (FINAL001)",
            "skill_ids": list(SKILL_IDS),
        },
    ])
    return catalog


def compute_learner_snapshot(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> dict:
    """Load active learner state, eligible activities, and canonical progress summary."""
    state, state_path, source_label = get_active_learner_state(learner_id, base_dir)
    topics = get_topics()
    lessons = get_lessons()
    exercises = get_exercises()
    outcome = get_learning_outcome()
    catalog = build_full_activity_catalog(lessons, exercises)
    eligible = get_eligible_activities(
        catalog,
        state,
        curriculum_settings()["prerequisites"],
        lessons,
        {},
        exercises=exercises,
    )
    summary = generate_progress_summary(state, topics, lessons, exercises, eligible)
    return {
        "learner_id": state["learner_id"],
        "state": state,
        "state_path": state_path,
        "source_label": source_label,
        "topics": topics,
        "lessons": lessons,
        "exercises": exercises,
        "learning_outcome": outcome,
        "eligible": eligible,
        "summary": summary,
    }


def get_selected_learner_id(default: str | None = None, base_dir: str | Path | None = None) -> str:
    """Get the shared selected learner ID from Streamlit session state."""
    import streamlit as st

    available = [item["learner_id"] for item in list_available_learners(base_dir)]
    current = st.session_state.get(_SELECTED_LEARNER_KEY)
    if current:
        try:
            current_norm = validate_learner_id(current)
        except ValueError:
            current_norm = None
        if current_norm and current_norm in available:
            st.session_state[_SELECTED_LEARNER_KEY] = current_norm
            return current_norm
    chosen = available[0]
    if default:
        try:
            default_norm = validate_learner_id(default)
        except ValueError:
            default_norm = None
        if default_norm and default_norm in available:
            chosen = default_norm
    st.session_state[_SELECTED_LEARNER_KEY] = chosen
    return chosen


def set_selected_learner_id(learner_id: str) -> None:
    """Persist the selected learner ID into shared Streamlit session state."""
    import streamlit as st

    st.session_state[_SELECTED_LEARNER_KEY] = validate_learner_id(learner_id)


def record_session_submission(learner_id: str, outcome: dict) -> None:
    """Store learner-isolated last submission & before/after mastery snapshot."""
    import streamlit as st

    canonical_id = validate_learner_id(learner_id)
    submissions = st.session_state.setdefault(_SUBMISSIONS_KEY, {})
    submissions[canonical_id] = outcome
    if "before_state" in outcome and "state" in outcome:
        snaps = st.session_state.setdefault(_SNAPSHOTS_KEY, {})
        learner_snaps = snaps.setdefault(canonical_id, [])
        learner_snaps.append({
            "attempt_id": outcome.get("attempt_id"),
            "assessment_id": outcome.get("score_result", {}).get("assessment_id"),
            "before_skills": deepcopy(outcome["before_state"]["skills"]),
            "after_skills": deepcopy(outcome["state"]["skills"]),
            "before_gaps": deepcopy(outcome.get("before_gaps", [])),
            "after_gaps": deepcopy(outcome.get("gaps", [])),
        })


def get_last_session_submission(learner_id: str) -> dict | None:
    """Return the latest submission outcome for ``learner_id`` in this session."""
    import streamlit as st

    try:
        canonical_id = validate_learner_id(learner_id)
    except ValueError:
        return None
    return st.session_state.get(_SUBMISSIONS_KEY, {}).get(canonical_id)


def list_persisted_submissions(learner_state: dict) -> list[dict]:
    """Return verified persisted assessment submissions from ``learner_state`` (newest first)."""
    if not isinstance(learner_state, dict):
        return []
    persistence = learner_state.get("persistence", {})
    if persistence.get("persisted") is not True:
        return []
    records = learner_state.get("submission_records", [])
    if not isinstance(records, list):
        return []
    return [deepcopy(rec) for rec in reversed(records) if isinstance(rec, dict) and rec.get("persisted") is True]


def build_persisted_submission_outcome(
    learner_state: dict,
    attempt_id: str | None = None,
) -> dict | None:
    """Reconstruct an assessment outcome from persisted ``learner_state`` via backend APIs."""
    records = list_persisted_submissions(learner_state)
    if not records:
        return None
    target = None
    if attempt_id is not None:
        target = next((rec for rec in records if rec.get("attempt_id") == attempt_id), None)
    else:
        target = records[0]
    if target is None:
        return None

    learner_id = validate_learner_id(learner_state["learner_id"])
    assessment_id = target.get("assessment_id")
    target_attempt_id = target.get("attempt_id")
    answers = target.get("answers") or {}
    if not assessment_id or not target_attempt_id:
        return None

    try:
        if assessment_id == FINAL_ASSESSMENT_ID:
            aggregate = get_feedback(
                learner_id,
                FINAL_ASSESSMENT_ID,
                target_attempt_id,
                submission_store=learner_state,
            )
            feedback_payload = {"mode": "aggregate_only", "summary": aggregate}
        else:
            items = [
                get_feedback(
                    learner_id,
                    assessment_id,
                    target_attempt_id,
                    qid,
                    learner_state,
                )
                for qid in answers
            ]
            feedback_payload = {"mode": "per_question", "items": items}
    except Exception:
        return None

    raw_res = deepcopy(target.get("activity_result") or {})
    norm_score = float(raw_res.get("normalized_score", raw_res.get("score", 0.0)))
    pct = float(raw_res.get("percentage", norm_score * 100.0))
    if assessment_id == FINAL_ASSESSMENT_ID:
        # Final feedback/results are strictly aggregate-only: omit per-question breakdown.
        raw_res.pop("question_results", None)
    q_results = raw_res.get("question_results")
    score_result = {
        "assessment_id": assessment_id,
        "normalized_score": norm_score,
        "percentage": pct,
        "total_earned_points": raw_res.get("total_earned_points"),
        "total_max_points": raw_res.get("total_max_points"),
        "question_results": q_results if isinstance(q_results, list) else [],
        "skill_scores": deepcopy(raw_res.get("skill_scores", {})),
        "passed": raw_res.get("passed"),
        "question_count": len(answers),
    }

    attempt_meta = next(
        (item for item in learner_state.get("attempt_history", []) if item.get("attempt_id") == target_attempt_id),
        {},
    )
    return {
        "source": "persisted",
        "state": deepcopy(learner_state),
        "activity_id": attempt_meta.get("activity_id") or assessment_id,
        "activity_type": target.get("assessment_type") or attempt_meta.get("activity_type", ""),
        "assessment_id": assessment_id,
        "attempt_id": target_attempt_id,
        "created_at": target.get("created_at") or attempt_meta.get("created_at"),
        "score_result": score_result,
        "feedback": feedback_payload,
        "mastery_deltas": None,
        "gap_changes": None,
        "gaps": identify_gaps(learner_state),
    }


def clear_learner_session_cache(learner_id: str) -> None:
    """Clear only session UI caches scoped to ``learner_id``."""
    import streamlit as st

    canonical_id = validate_learner_id(learner_id)
    st.session_state.get(_SUBMISSIONS_KEY, {}).pop(canonical_id, None)
    st.session_state.get(_SNAPSHOTS_KEY, {}).pop(canonical_id, None)
    for key in list(st.session_state.keys()):
        if f"::{canonical_id}::" in key or key.endswith(f"::{canonical_id}"):
            del st.session_state[key]


NAV_GROUPS = [
    ("Learner", [
        ("home", "main.py", "Home", ":material/home:"),
        ("student", "pages/student_app.py", "Student Learning App", ":material/school:"),
        ("assessment", "pages/assessment_demo.py", "Assessments & Scoring", ":material/quiz:"),
        ("progress", "pages/progress_dashboard.py", "Progress Dashboard", ":material/monitoring:"),
    ]),
    ("Educator and institution", [
        ("educator", "pages/educator_view.py", "Educator View", ":material/person:"),
        ("institution", "pages/institution_view.py", "Institution Indicators", ":material/apartment:"),
        ("privacy", "pages/responsible_use.py", "Responsible Use", ":material/shield:"),
    ]),
    ("Results", [
        ("results", "pages/results_and_demo.py", "Phase 1 Results", ":material/bar_chart:"),
        ("multiagent", "pages/multiagent_demo.py", "Phase 2 Two-Agent Demo", ":material/hub:"),
        ("phase2_results", "pages/phase2_results.py", "Phase 2 Results", ":material/leaderboard:"),
    ]),
]


def render_navigation(current_page):
    """Grouped page links with icons; the current page is highlighted.

    Everything sits in one keyed container, so the theme controls its spacing (class `st-key-pls_nav`).
    """
    import html as _html

    import streamlit as st

    with st.container(key="pls_nav"):
        st.markdown(
            '<div class="pls-brand"><span class="pls-brand-mark">PL</span>'
            '<span><span class="pls-brand-name">Personalized Learning</span>'
            '<span class="pls-brand-sub">Python fundamentals</span></span></div>',
            unsafe_allow_html=True,
        )
        for group, items in NAV_GROUPS:
            st.markdown(f'<div class="pls-nav-group">{_html.escape(group)}</div>', unsafe_allow_html=True)
            for key, target, label, icon in items:
                holder = st.container(key="pls_nav_active") if key == current_page else st.container()
                with holder:
                    if hasattr(st, "page_link"):
                        try:
                            st.page_link(target, label=label, icon=icon)
                        except Exception:
                            st.caption(label)


def render_shared_sidebar(
    current_page: str, base_dir: str | Path | None = None
) -> dict:
    """Render shared navigation, learner selector, creation, and reset controls."""
    import streamlit as st

    learners = list_available_learners(base_dir)
    learner_ids = [item["learner_id"] for item in learners]
    selected_id = get_selected_learner_id(base_dir=base_dir)

    with st.sidebar:
        render_navigation(current_page)
        st.markdown('<div class="pls-nav-group pls-learner-head">Active learner</div>', unsafe_allow_html=True)
        widget_key = f"sidebar_learner_select::{current_page}"
        chosen = st.selectbox(
            "Select learner",
            options=learner_ids,
            index=learner_ids.index(selected_id),
            key=widget_key,
        )
        if chosen != selected_id:
            set_selected_learner_id(chosen)
            st.rerun()

        with st.expander("Create New Demo Learner"):
            st.caption(
                "A random learner code keeps names and contact details out of progress records."
            )
            if st.button(
                "Initialize Learner",
                key=f"create_learner_btn::{current_page}",
                width="stretch",
            ):
                try:
                    from secrets import token_hex

                    created, _, _ = create_new_demo_learner(
                        "STU-" + token_hex(5).upper(), base_dir
                    )
                    set_selected_learner_id(created["learner_id"])
                    st.success(f"Initialized {created['learner_id']}.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        snapshot = compute_learner_snapshot(chosen, base_dir)
        summary = snapshot["summary"]
        budget = summary["activity_budget"]

        st.caption(f"Source: {snapshot['source_label']}")
        st.caption(f"Status: {summary['learning_status'].title()}")
        st.metric("Attempts Used", f"{budget['used']} / {budget['limit']}")

        with st.expander("Reset Learner Progress"):
            st.caption(
                "Resets demonstration progress for the currently selected learner."
            )
            confirmed = st.checkbox(
                f"Confirm reset for {chosen}",
                value=False,
                key=f"confirm_reset::{current_page}::{chosen}",
            )
            if st.button(
                "Reset Selected Learner",
                key=f"reset_btn::{current_page}::{chosen}",
                disabled=not confirmed,
                width="stretch",
            ):
                reset_learner_state(chosen, base_dir)
                clear_learner_session_cache(chosen)
                st.success(f"Reset {chosen} to baseline.")
                st.rerun()

    return snapshot
