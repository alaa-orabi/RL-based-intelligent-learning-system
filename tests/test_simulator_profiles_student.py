"""Unit tests: profiles and simulated student (Person 3)."""
import pytest

from src.api import get_assessment_questions, score_assessment_by_id
from src.common.constants import SKILL_IDS
from src.simulator.config import DynamicsConfig
from src.simulator.profiles import PROFILE_NAMES, get_profile, sample_true_mastery
from src.simulator.student import SimulatedStudent, probability_correct


def test_three_profiles_exist():
    assert PROFILE_NAMES == ("beginner", "intermediate", "advanced")


def test_unknown_profile_rejected():
    with pytest.raises(ValueError):
        get_profile("expert")


def test_profile_lookup_is_case_insensitive():
    assert get_profile(" Beginner ").name == "beginner"


def test_true_mastery_defined_for_every_skill_and_in_range():
    for name in PROFILE_NAMES:
        values = sample_true_mastery(get_profile(name), seed=3)
        assert set(values) == set(SKILL_IDS)
        assert all(0.0 <= v <= 1.0 for v in values.values())


def test_profile_ordering_beginner_below_intermediate_below_advanced():
    for skill in SKILL_IDS:
        b, i, a = (get_profile(n).base_mastery[skill] for n in PROFILE_NAMES)
        assert b < i < a


def test_same_seed_gives_same_learner_and_different_seed_differs():
    profile = get_profile("intermediate")
    assert sample_true_mastery(profile, 5) == sample_true_mastery(profile, 5)
    assert sample_true_mastery(profile, 5) != sample_true_mastery(profile, 6)


def test_seed_must_be_integer():
    with pytest.raises(TypeError):
        sample_true_mastery(get_profile("beginner"), "1")


def test_probability_increases_with_mastery_and_decreases_with_difficulty():
    assert probability_correct(0.9, 2, 0.25) > probability_correct(0.2, 2, 0.25)
    assert probability_correct(0.6, 1, 0.25) > probability_correct(0.6, 3, 0.25)


def test_answers_are_reproducible_for_same_seed():
    a = SimulatedStudent(get_profile("intermediate"), seed=11)
    b = SimulatedStudent(get_profile("intermediate"), seed=11)
    assert a.answer_assessment("DIAG001") == b.answer_assessment("DIAG001")
    assert a.answer_assessment("FINAL001") == b.answer_assessment("FINAL001")


def test_answers_cover_all_questions_and_are_plain_values():
    student = SimulatedStudent(get_profile("beginner"), seed=1)
    answers = student.answer_assessment("FINAL001")
    expected_ids = {q["question_id"] for q in get_assessment_questions("FINAL001")}
    assert set(answers) == expected_ids
    assert all(isinstance(v, (str, int, float)) for v in answers.values())


def test_answers_are_accepted_by_the_existing_scorer():
    student = SimulatedStudent(get_profile("advanced"), seed=2)
    result = score_assessment_by_id("DIAG001", student.answer_assessment("DIAG001"))
    assert 0.0 <= result["normalized_score"] <= 1.0
    assert set(result["skill_scores"]) == set(SKILL_IDS)


def test_strong_learner_scores_higher_than_weak_learner_on_average():
    def mean_score(profile):
        total = 0.0
        for seed in range(40):
            s = SimulatedStudent(get_profile(profile), seed=seed)
            total += score_assessment_by_id("FINAL001", s.answer_assessment("FINAL001"))["normalized_score"]
        return total / 40
    assert mean_score("advanced") > mean_score("intermediate") > mean_score("beginner")


def test_both_correct_and_incorrect_answers_occur():
    outcomes = set()
    student = SimulatedStudent(get_profile("intermediate"), seed=4,
                               true_mastery_override={s: 0.5 for s in SKILL_IDS})
    for _ in range(30):
        for assessment in ("DIAG001", "FINAL001"):
            result = score_assessment_by_id(assessment, student.answer_assessment(assessment))
            outcomes.update(q["correct"] for q in result["question_results"])
    assert outcomes == {True, False}


def test_wrong_answers_never_equal_the_key():
    student = SimulatedStudent(get_profile("beginner"), seed=9,
                               true_mastery_override={s: 0.02 for s in SKILL_IDS})
    questions = {q["question_id"]: q for q in get_assessment_questions("FINAL001")}
    for _ in range(25):
        for qid, question in questions.items():
            wrong = student._wrong_answer(question)
            assert str(wrong).strip().lower() != str(question["correct_answer"]).strip().lower()


def test_learning_gain_raises_true_mastery_and_is_bounded():
    student = SimulatedStudent(get_profile("beginner"), seed=1)
    before = student._snapshot_true_mastery()["loops"]
    student.learn_from_lesson("loops")
    after = student._snapshot_true_mastery()["loops"]
    assert after > before
    for _ in range(200):
        student.learn_from_lesson("loops")
    assert student._snapshot_true_mastery()["loops"] <= 0.99


def test_learning_can_be_disabled():
    student = SimulatedStudent(get_profile("beginner"), seed=1, dynamics=DynamicsConfig(enabled=False))
    before = student._snapshot_true_mastery()
    student.learn_from_lesson("loops")
    student.learn_from_practice("loops")
    assert student._snapshot_true_mastery() == before


def test_true_mastery_override_is_validated():
    with pytest.raises(ValueError):
        SimulatedStudent(get_profile("beginner"), seed=1, true_mastery_override={"loops": 0.5})
    with pytest.raises(ValueError):
        SimulatedStudent(get_profile("beginner"), seed=1,
                         true_mastery_override={s: 1.5 for s in SKILL_IDS})
