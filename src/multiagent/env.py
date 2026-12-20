"""Two-agent environment around one LearningEnv (Person 3), as specified in docs/phase2/MULTIAGENT_ENV.md.

Per agent: own observation, own action mask, own reward, `forced` and `learning_signal`. Exactly one
simulator action is executed per `step()`: FINAL001 for TAKE_FINAL, otherwise the Tutor's activity.
All logic is delegated to the frozen assessor/1 and tutor/1 functions; the order of calls mirrors
`run_episode` (src/agents/tutor_training.py), so a joint loop reproduces its row exactly.
The environment never calls a policy. Rewards are computed here from public inputs only.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from src.agents.assessor import (
    CONTINUE, TAKE_FINAL, AssessorRewardConfig, assessor_actions, assessor_observation,
    assessor_reward, decision_reason, next_streak,
)
from src.agents.tutor import TABLE, TutorRewardConfig, tutor_actions, tutor_observation, tutor_reward
from src.simulator import LearningEnv
from src.simulator.config import DEFAULT_DYNAMICS, DEFAULT_MAX_STEPS, FINAL_ACTION_ID, DynamicsConfig
from src.simulator.observation import assert_no_hidden_information

SCHEMA = "multiagent/1"
ASSESSOR, TUTOR = "assessor", "tutor"
# (first seed, first seed that is NOT in the split). Seeds in [100000, 1000000) belong to no split.
SPLITS = {"train": (0, 100_000), "test": (1_000_000, 2_000_000),
          "validation": (2_000_000, 3_000_000), "pilot": (3_000_000, None)}


@dataclass(frozen=True)
class AgentView:
    """What one agent may see before it decides."""
    observation: dict
    allowed_actions: list
    acts_if: dict | None = None      # Tutor: acts only if the Assessor chose CONTINUE


@dataclass(frozen=True)
class AgentOutcome:
    """One agent decision, i.e. one training transition before any bootstrap rule is applied."""
    agent: str
    step: int
    action: str
    forced: bool
    learning_signal: bool
    reward: float
    observation: dict
    allowed_actions: list
    next_observation: dict
    next_allowed_actions: list       # [] when the episode is done
    done: bool


@dataclass(frozen=True)
class StepResult:
    views: dict                      # next decision point; empty masks when done
    outcomes: dict                   # "assessor" always; "tutor" only if it acted
    terminated: bool
    truncated: bool
    done: bool
    info: dict


class MultiAgentEnv:
    """Assessor (timing) and Tutor (activity) acting on one simulated learner."""

    def __init__(self, *, assessor_config: AssessorRewardConfig | None = None,
                 tutor_config: TutorRewardConfig | None = None, carry_streak: bool = False,
                 max_steps: int = DEFAULT_MAX_STEPS, dynamics: DynamicsConfig = DEFAULT_DYNAMICS,
                 record_trajectory: bool = False, check_hidden: bool = True) -> None:
        self._acfg = assessor_config or AssessorRewardConfig()
        self._tcfg = tutor_config or TutorRewardConfig()
        self._carry = bool(carry_streak)     # False = identical to run_episode (streak always 0)
        self._check = bool(check_hidden)
        self._sim = LearningEnv(max_steps=max_steps, dynamics=dynamics,
                                include_question_actions=False, record_trajectory=record_trajectory)
        self._raw: dict | None = None        # raw shared observation: private, never returned
        self._a_obs: dict | None = None      # Assessor observation as last shown to the Assessor
        self._a_mask: list = []
        self._prev_a_mask: list = []
        self._t_mask: list = []
        self._streak = 0                     # Assessor public memory (only fed to it if carry_streak)
        self._meta: dict = {}
        self._done = True

    @property
    def agents(self) -> tuple:
        return (ASSESSOR, TUTOR)

    @property
    def episode_meta(self) -> dict:
        """Offline labels (profile, seed, split) for logging. NOT agent-visible: `profile` is a forbidden key."""
        return dict(self._meta)

    # ------------------------------------------------------------------ public API
    def reset(self, *, profile: str, seed: int, split: str) -> tuple:
        """Start an episode for (profile, seed). Returns (views, info). Deterministic."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLITS)}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        low, high = SPLITS[split]
        if seed < low or (high is not None and seed >= high):
            raise ValueError(f"Seed {seed} is outside the {split!r} split "
                             f"[{low}, {'inf' if high is None else high})")
        raw, sim_info = self._sim.reset(profile=profile, seed=seed)
        self._streak, self._done = 0, False          # per-agent public memory starts empty
        self._meta = dict(profile=profile, seed=seed, split=split)
        views = self._advance(raw, done=False, streak=0)
        info = dict(seed=seed, split=split, episode_id=sim_info["episode_id"],
                    num_actions=sim_info["num_actions"])
        self._guard(info)
        return views, info

    def step(self, actions: dict) -> StepResult:
        """Execute one joint decision: {"assessor": a} plus {"tutor": t} when a == CONTINUE."""
        if self._raw is None or self._done:
            raise RuntimeError("Call reset() before step(), and again after the episode is done.")
        if ASSESSOR not in actions:
            raise KeyError("actions must contain 'assessor'")
        unknown = set(actions) - {ASSESSOR, TUTOR}
        if unknown:
            raise ValueError(f"Unknown agents in actions: {sorted(unknown)}")
        a_action = actions[ASSESSOR]
        self._require(ASSESSOR, a_action, self._a_mask)
        raw, state, step = self._raw, self._a_obs, int(self._raw["step_index"])
        a_forced, t_obs, t_mask = len(self._a_mask) == 1, self._tutor_obs(raw), list(self._t_mask)
        t_action = actions.get(TUTOR)
        if a_action == TAKE_FINAL:
            if t_action is not None:
                raise ValueError("The Tutor does not act when the Assessor takes the final (TAKE_FINAL)")
            sim_action = FINAL_ACTION_ID
        else:
            if t_action is None:
                raise ValueError("The Assessor chose CONTINUE, so a Tutor action is required")
            self._require(TUTOR, t_action, t_mask)
            sim_action, meta = t_action, TABLE[t_action]
            lessons_before = set(raw["completed_lessons"])
        new_raw, _, terminated, truncated, sim = self._sim.step(sim_action)
        done = bool(terminated or truncated)
        signals = sim["signals"]
        self._guard(signals)
        # Assessor reward: built AFTER the simulator step from before/after public states, as run_episode does.
        streak_after = next_streak(state, a_action)
        after = assessor_observation(new_raw, confident_continues=streak_after, done=done)
        a_reward = 0.0 if a_forced else assessor_reward(
            dict(observation=state, action=a_action, next_observation=after), self._acfg)
        info = dict(seed=self._meta["seed"], split=self._meta["split"], step=step,
                    simulator_action=sim_action, signals=signals, repeat=None,
                    termination_reason=sim["termination_reason"],
                    reason=decision_reason(state) if a_forced else "policy_choice")
        outcomes = {}
        views = self._advance(new_raw, done=done, streak=streak_after)
        a_next = views[ASSESSOR]
        outcomes[ASSESSOR] = AgentOutcome(
            ASSESSOR, step, a_action, a_forced, not a_forced, a_reward, deepcopy(state),
            list(self._prev_a_mask), a_next.observation, a_next.allowed_actions, done)
        if a_action == CONTINUE:
            t_forced = len(t_mask) == 1
            info["repeat"] = bool(signals.get("is_retake")) or int(signals.get("prior_visits", 0)) > 0 or (
                meta["action_type"] == "lesson" and meta["content_id"] in lessons_before)
            t_reward = 0.0 if t_forced else tutor_reward({"forced": False, "signals": signals}, self._tcfg)
            t_next = views[TUTOR]
            outcomes[TUTOR] = AgentOutcome(
                TUTOR, step, t_action, t_forced, not t_forced, t_reward, t_obs, t_mask,
                t_next.observation, t_next.allowed_actions, done)
        self._guard(info)
        self._done = done
        return StepResult(views, outcomes, bool(terminated), bool(truncated), done, info)

    # ------------------------------------------------------------------ internals
    def _guard(self, payload) -> None:
        if self._check:
            assert_no_hidden_information(payload)

    @staticmethod
    def _require(agent: str, action, mask: list) -> None:
        if action not in mask:
            raise ValueError(f"{agent} action {action!r} is outside its mask {mask}")

    def _tutor_obs(self, raw: dict) -> dict:
        return tutor_observation(raw)       # Tutor memory is always {} in run_episode

    def _advance(self, raw: dict, *, done: bool, streak: int) -> dict:
        """Store the new raw observation and build both views (masks are empty when done)."""
        self._prev_a_mask = list(self._a_mask)
        self._streak = streak if self._carry else 0
        a_obs = assessor_observation(raw, confident_continues=self._streak, done=done)
        a_mask = assessor_actions(a_obs)
        t_obs = self._tutor_obs(raw)
        t_mask = [] if done else tutor_actions(t_obs)
        if not done:
            if not a_mask:
                raise RuntimeError("An active learner has no Assessor action")
            if (CONTINUE in a_mask) != bool(t_mask):
                raise RuntimeError(f"Mask mismatch: Assessor {a_mask} vs Tutor {t_mask}")
        self._raw, self._a_obs, self._a_mask, self._t_mask = raw, a_obs, a_mask, t_mask
        views = {ASSESSOR: AgentView(deepcopy(a_obs), list(a_mask), None),
                 TUTOR: AgentView(deepcopy(t_obs), list(t_mask), dict(agent=ASSESSOR, action=CONTINUE))}
        for view in views.values():
            self._guard(view.observation)
        return views
