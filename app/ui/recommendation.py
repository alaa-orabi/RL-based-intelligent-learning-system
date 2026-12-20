"""Student- and educator-facing details for a checked recommendation."""


def show_reason_panels(rec, state):
    import streamlit as st
    from src.api import get_lessons

    with st.expander("Why this?", expanded=True):
        st.write(rec["explanation"])
        data = rec["evidence"]
        st.caption(
            " · ".join(code.replace("_", " ").lower() for code in rec["reason_codes"])
        )
        if data.get("difficulty"):
            st.caption(
                f"Activity difficulty {data['difficulty']}/3 · practice target {data['target_difficulty']}/3 · {data['attempts_per_distinct_activity']:.2f} attempts per distinct activity."
            )
        lesson_id = rec.get("review_lesson_id")
        if lesson_id and lesson_id in state.get("completed_lessons", []):
            lesson = next(l for l in get_lessons() if l["lesson_id"] == lesson_id)
            st.markdown(f"**Free revision · {lesson['title']}**")
            st.write(lesson["content"])
    with st.expander("What else could I do?"):
        if not rec["alternatives"]:
            st.caption("There is one eligible choice under your current guidance.")
        for a in rec["alternatives"]:
            st.write(f"{a['title']} · {a['kind']} · {a['action_id']}")
