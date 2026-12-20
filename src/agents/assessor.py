"""Timing decisions for the second-phase Assessor. All inputs are public."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.common.constants import MAX_LEARNING_ACTIVITY_ATTEMPTS, SKILL_IDS
from src.rl.adaptive import MIN_EVIDENCE, confident
from src.simulator.actions import build_action_table
from src.simulator.config import FINAL_ACTION_ID
from src.simulator.observation import assert_no_hidden_information

CONTINUE, TAKE_FINAL = "CONTINUE", "TAKE_FINAL"
SCHEMA = "assessor/1"
BUDGET = MAX_LEARNING_ACTIVITY_ATTEMPTS


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _prob(value, name):
    value = _finite(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return value


@lru_cache(maxsize=1)
def _practice_catalog():
    return {a: (m["skill_id"], len(m["assessment_ids"]))
            for a, m in build_action_table(include_question_actions=True).items()
            if m["action_type"] in ("exercise", "practice_question")}


def assessor_observation(obs: dict, *, confident_continues: int = 0, done: bool = False) -> dict:
    """Project a shared v1.3 observation and the agent's own public memory."""
    assert_no_hidden_information(obs)
    remaining = _count(obs["attempts_remaining"], "attempts_remaining")
    if remaining > BUDGET:
        raise ValueError("Remaining budget exceeds the curriculum limit")
    eligible = set(obs["eligible_actions"])
    skills, recent = {}, {}
    for sid in SKILL_IDS:
        item = obs["skills"][sid]
        skills[sid] = dict(mastery_estimate=_prob(item["mastery_estimate"], sid),
                           evidence_count=_count(item["evidence_count"], sid))
        recent[sid] = [_prob(x, "recent score") for x in obs["recent_scores"][sid][-2:]]
    final = obs.get("final_assessment")
    if final is not None:
        if final["mode"] not in ("official_final", "exit_evaluation") or type(final["passed"]) is not bool:
            raise ValueError("Invalid public final outcome")
        final = {"mode": final["mode"], "passed": final["passed"]}
    final_eligible = FINAL_ACTION_ID in eligible
    exiting = obs["learning_status"] == "terminated"
    # One public representative per (skill, number of scored items) is enough for XAI.
    options = {}
    for action in sorted(eligible.intersection(_practice_catalog())):
        options.setdefault(_practice_catalog()[action], action)
    return dict(schema=SCHEMA, skills=skills, recent_scores=recent,
                mastery_threshold=_prob(obs["mastery_threshold"], "threshold"),
                attempts_remaining=remaining, final_eligible=final_eligible,
                study_available=bool(eligible - {FINAL_ACTION_ID}) and remaining > 0 and not exiting,
                exit_only=exiting, finished=bool(done or final is not None),
                final_assessment=final,
                confident_continues=_count(confident_continues, "confident_continues"),
                practice_options=[dict(skill=s, items=n, action_id=a)
                                  for (s, n), a in sorted(options.items())])


def public_state(obs: dict) -> dict:
    if obs.get("schema") != SCHEMA:
        return assessor_observation(obs)
    assert_no_hidden_information(obs)
    if _count(obs["attempts_remaining"], "attempts_remaining") > BUDGET:
        raise ValueError("Remaining budget exceeds the curriculum limit")
    _count(obs["confident_continues"], "confident_continues")
    _prob(obs["mastery_threshold"], "mastery_threshold")
    for sid in SKILL_IDS:
        _count(obs["skills"][sid]["evidence_count"], sid)
        _prob(obs["skills"][sid]["mastery_estimate"], sid)
        for score in obs["recent_scores"][sid]:
            _prob(score, "recent score")
    for option in obs["practice_options"]:
        if _practice_catalog().get(option["action_id"]) != (option["skill"], option["items"]):
            raise ValueError("Practice option does not match the published activity catalogue")
    return obs


def _actions(s):
    if s["finished"]:
        return []
    study = s["study_available"] and s["attempts_remaining"] > 0 and not s["exit_only"]
    return ([CONTINUE] if study else []) + ([TAKE_FINAL] if s["final_eligible"] else [])


def assessor_actions(obs: dict) -> list[str]:
    return _actions(public_state(obs))


def decision_reason(s):
    if s["finished"]:
        return "episode_finished"
    if not _actions(s):
        return "no_eligible_action"
    if not s["final_eligible"]:
        return "final_locked"
    if s["exit_only"]:
        return "required_exit_evaluation"
    if s["attempts_remaining"] == 0:
        return "budget_exhausted_official_final"
    if not s["study_available"]:
        return "only_final_eligible"
    return "policy_choice"


def next_streak(s, action):
    if action == CONTINUE and len(_actions(s)) == 2 and confident(s):
        return s["confident_continues"] + 1
    return 0


def _key(s):
    features = []
    for sid in SKILL_IDS:
        v = s["skills"][sid]
        margin = v["mastery_estimate"] - s["mastery_threshold"]
        n = v["evidence_count"]
        features.extend((int(margin >= -.1 - 1e-12) + int(margin >= -1e-12),
                         int(n >= 2) + int(n >= MIN_EVIDENCE)))
    r = s["attempts_remaining"]
    features.extend((int(r > 0) + int(r > 5) + int(r > 15),
                     int(s["final_eligible"]), min(2, s["confident_continues"])))
    return ",".join(map(str, features))


def assessor_state_key(obs: dict) -> str:
    return _key(public_state(obs))


def assessor_feature_vector(obs: dict) -> list[float]:
    s = public_state(obs)
    vector = []
    for sid in SKILL_IDS:
        v = s["skills"][sid]
        m, n = v["mastery_estimate"], v["evidence_count"]
        scores = s["recent_scores"][sid]
        vector.extend((m, n / (n + 1), m * (1 - m) / (n + 3),
                       scores[-1] - scores[-2] if len(scores) == 2 else 0.))
    return vector + [s["attempts_remaining"] / BUDGET, float(s["final_eligible"]),
                     min(2, s["confident_continues"]) / 2, s["mastery_threshold"]]


def observation_hash(obs: dict) -> str:
    payload = json.dumps(public_state(obs), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class AssessorRewardConfig:
    final_pass: float = 8.
    final_fail: float = -6.
    attempt_cost: float = .10
    early_penalty: float = 2.
    delay_penalty: float = .45
    evidence_bonus: float = .15

    def __post_init__(self):
        for k, v in asdict(self).items():
            _finite(v, k)
            if (k == "final_fail" and v >= 0) or (k == "final_pass" and v <= 0):
                raise ValueError(f"Invalid terminal sign for {k}")
            if k not in ("final_fail", "final_pass") and v < 0:
                raise ValueError(f"{k} must be nonnegative")


def _reward(s, a, after, cfg):
    allowed = _actions(s)
    if a not in allowed:
        raise ValueError("Action is not eligible for this Assessor state")
    if len(allowed) == 1:
        return 0.
    if a == TAKE_FINAL:
        result = after["final_assessment"]
        if not result or result["mode"] != "official_final":
            raise ValueError("A voluntary final requires a recorded official outcome")
        return (cfg.final_pass if result["passed"] else cfg.final_fail) - cfg.early_penalty * (not confident(s))
    spent = s["attempts_remaining"] - after["attempts_remaining"]
    if spent < 0:
        raise ValueError("Remaining budget cannot increase")
    gain = sum(min(MIN_EVIDENCE, after["skills"][k]["evidence_count"])
               - min(MIN_EVIDENCE, s["skills"][k]["evidence_count"]) for k in SKILL_IDS)
    if any(after["skills"][k]["evidence_count"] < s["skills"][k]["evidence_count"] for k in SKILL_IDS):
        raise ValueError("Accumulated evidence cannot decrease")
    return cfg.evidence_bonus * gain - cfg.attempt_cost * spent - cfg.delay_penalty * confident(s)


def assessor_reward(transition: dict, config: AssessorRewardConfig = AssessorRewardConfig()) -> float:
    assert_no_hidden_information(transition)
    return _reward(public_state(transition["observation"]), transition["action"],
                   public_state(transition["next_observation"]), config)


class RuleAssessor:
    def __call__(self, obs: dict) -> str:
        s = public_state(obs)
        actions = _actions(s)
        if not actions:
            raise ValueError("No Assessor decision is available")
        if len(actions) == 1:
            return actions[0]
        return TAKE_FINAL if confident(s) else CONTINUE


class AlwaysFinalAssessor:
    def __call__(self, obs: dict) -> str:
        actions = assessor_actions(obs)
        if not actions:
            raise ValueError("No Assessor decision is available")
        return actions[-1]


class AssessorPolicy:
    """A masked greedy table. Unseen states and exact ties use the confidence rule."""
    def __init__(self, q_values=None, reward_config=None, training_metadata=None):
        self.q_values = {}
        for key, row in (q_values or {}).items():
            if not isinstance(key, str) or not set(row) <= {CONTINUE, TAKE_FINAL}:
                raise ValueError("Invalid state or Assessor action in Q-table")
            self.q_values[key] = {a: _finite(v, "Q-value") for a, v in row.items()}
        self.reward_config = reward_config if reward_config is not None else AssessorRewardConfig()
        self.training_metadata = dict(training_metadata or {})

    def __call__(self, obs: dict) -> str:
        s = public_state(obs)
        allowed = _actions(s)
        if not allowed:
            raise ValueError("No Assessor decision is available")
        if len(allowed) == 1:
            return allowed[0]
        row = self.q_values.get(_key(s), {})
        preferred = TAKE_FINAL if confident(s) else CONTINUE
        return max(allowed, key=lambda a: (row.get(a, 0.), a == preferred))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(schema=SCHEMA, actions=[CONTINUE, TAKE_FINAL], q_values=self.q_values,
                       reward_config=asdict(self.reward_config), training_metadata=self.training_metadata)
        content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        with NamedTemporaryFile(dir=p.parent, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            staged.write_text(content, encoding="utf-8")
            staged.replace(p)
        finally:
            staged.unlink(missing_ok=True)
        return p

    @classmethod
    def load(cls, path: str | Path) -> AssessorPolicy:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA or payload.get("actions") != [CONTINUE, TAKE_FINAL]:
            raise ValueError("Incompatible Assessor policy artifact")
        return cls(payload["q_values"], AssessorRewardConfig(**payload["reward_config"]),
                   payload["training_metadata"])


class GuardedAssessor:
    """Post-hoc variant: a learned table that never takes a *voluntary* final before readiness.

    The wrapped table is not modified and is not replaced in the selected path. Forced decisions
    (locked final, exhausted budget, exit evaluation) are passed through unchanged because the
    environment, not the table, makes them. Not serialisable: rebuild it from the base policy.
    """
    def __init__(self, base: AssessorPolicy):
        if not isinstance(base, AssessorPolicy):
            raise TypeError("GuardedAssessor wraps a learned AssessorPolicy")
        self.base = base

    @property
    def reward_config(self):
        return self.base.reward_config

    @property
    def training_metadata(self):
        return dict(self.base.training_metadata, variant="guarded")

    def __call__(self, obs: dict) -> str:
        s = public_state(obs)
        allowed = _actions(s)
        if len(allowed) == 2 and not confident(s):
            return CONTINUE
        return self.base(s)

