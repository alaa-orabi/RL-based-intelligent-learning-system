from concurrent.futures import ThreadPoolExecutor
from src.api import generate_attempt_id, initialize_learner_state


def test_concurrent_allocations_from_same_snapshot_are_distinct():
    state = initialize_learner_state("STU020")
    with ThreadPoolExecutor(12) as pool:
        ids = list(pool.map(lambda _: generate_attempt_id(state), range(100)))
    assert len(set(ids)) == 100
    assert all(
        x.startswith("ATT-STU020-") and x.rsplit("-", 1)[1].isdigit() for x in ids
    )
