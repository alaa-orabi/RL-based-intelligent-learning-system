from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np

from src.agents.assessor import (
    CONTINUE,
    TAKE_FINAL,
    AssessorRewardConfig,
    assessor_actions,
    assessor_feature_vector,
    public_state,
)
from src.agents.tutor import (
    TABLE,
    TutorRewardConfig,
    tutor_actions,
    tutor_feature_vector,
    tutor_observation,
    tutor_state_key,
)
from src.rl.adaptive import confident, fit_priority, preference_priority
from src.rl.policy import _tie_break_priority

ASSESSOR_DQN_SCHEMA = "assessor-dqn/1"
TUTOR_DQN_SCHEMA = "tutor-dqn/1"
ASSESSOR_ACTIONS = (CONTINUE, TAKE_FINAL)
TUTOR_ACTIONS = tuple(sorted(a for a, m in TABLE.items() if m["action_type"] != "final"))


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._items = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def push(self, transition: tuple) -> None:
        self._items.append(transition)

    def sample(self, batch_size: int) -> list:
        return self._rng.sample(list(self._items), batch_size)


class MLPQNetwork:
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: tuple[int, ...] = (64, 64),
        learning_rate: float = 0.001,
        seed: int = 0,
    ) -> None:
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.learning_rate = float(learning_rate)
        rng = np.random.default_rng(seed)
        dims = (self.input_dim, *self.hidden_sizes, self.output_dim)
        self.weights = [
            (rng.standard_normal((dims[i], dims[i + 1])) * math.sqrt(2.0 / dims[i])).astype(np.float64)
            for i in range(len(dims) - 1)
        ]
        self.biases = [np.zeros(dims[i + 1], dtype=np.float64) for i in range(len(dims) - 1)]
        self._m_w = [np.zeros_like(w) for w in self.weights]
        self._v_w = [np.zeros_like(w) for w in self.weights]
        self._m_b = [np.zeros_like(b) for b in self.biases]
        self._v_b = [np.zeros_like(b) for b in self.biases]
        self._step = 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64)
        for i in range(len(self.weights) - 1):
            h = np.maximum(0.0, h @ self.weights[i] + self.biases[i])
        return h @ self.weights[-1] + self.biases[-1]

    def _forward_cache(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [np.asarray(x, dtype=np.float64)]
        pre_acts = []
        h = activations[0]
        for i in range(len(self.weights) - 1):
            z = h @ self.weights[i] + self.biases[i]
            pre_acts.append(z)
            h = np.maximum(0.0, z)
            activations.append(h)
        z_out = h @ self.weights[-1] + self.biases[-1]
        pre_acts.append(z_out)
        activations.append(z_out)
        return activations, pre_acts

    def train_batch(
        self,
        states: np.ndarray,
        action_indices: np.ndarray,
        targets: np.ndarray,
        max_grad_norm: float = 5.0,
    ) -> float:
        activations, pre_acts = self._forward_cache(states)
        batch_size = states.shape[0]
        q_pred = activations[-1]
        rows = np.arange(batch_size)
        errors = q_pred[rows, action_indices] - targets
        abs_err = np.abs(errors)
        loss = float(np.mean(np.where(abs_err <= 1.0, 0.5 * errors * errors, abs_err - 0.5)))
        grad_selected = np.clip(errors, -1.0, 1.0) / float(batch_size)
        grad = np.zeros_like(q_pred)
        grad[rows, action_indices] = grad_selected

        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        for i in range(len(self.weights) - 1, -1, -1):
            grad_w[i] = activations[i].T @ grad
            grad_b[i] = np.sum(grad, axis=0)
            if i > 0:
                grad = (grad @ self.weights[i].T) * (pre_acts[i - 1] > 0.0)

        norm_sq = sum(float(np.sum(gw * gw) + np.sum(gb * gb)) for gw, gb in zip(grad_w, grad_b))
        norm = math.sqrt(norm_sq)
        if norm > max_grad_norm:
            scale = max_grad_norm / norm
            grad_w = [gw * scale for gw in grad_w]
            grad_b = [gb * scale for gb in grad_b]

        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1 ** self._step
        bc2 = 1.0 - beta2 ** self._step
        lr = self.learning_rate

        for i in range(len(self.weights)):
            self._m_w[i] = beta1 * self._m_w[i] + (1.0 - beta1) * grad_w[i]
            self._v_w[i] = beta2 * self._v_w[i] + (1.0 - beta2) * (grad_w[i] * grad_w[i])
            self._m_b[i] = beta1 * self._m_b[i] + (1.0 - beta1) * grad_b[i]
            self._v_b[i] = beta2 * self._v_b[i] + (1.0 - beta2) * (grad_b[i] * grad_b[i])
            m_w_hat = self._m_w[i] / bc1
            v_w_hat = self._v_w[i] / bc2
            m_b_hat = self._m_b[i] / bc1
            v_b_hat = self._v_b[i] / bc2
            self.weights[i] -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            self.biases[i] -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

        return loss

    def copy_from(self, other: MLPQNetwork) -> None:
        self.weights = [w.copy() for w in other.weights]
        self.biases = [b.copy() for b in other.biases]

    def clone(self) -> MLPQNetwork:
        dup = MLPQNetwork(
            self.input_dim,
            self.output_dim,
            self.hidden_sizes,
            self.learning_rate,
            seed=0,
        )
        dup.copy_from(self)
        return dup

    def to_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_sizes": list(self.hidden_sizes),
            "weights": [np.round(w, 8).tolist() for w in self.weights],
            "biases": [np.round(b, 8).tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: dict, learning_rate: float = 0.001) -> MLPQNetwork:
        net = cls(
            input_dim=int(data["input_dim"]),
            output_dim=int(data["output_dim"]),
            hidden_sizes=tuple(int(h) for h in data["hidden_sizes"]),
            learning_rate=learning_rate,
        )
        net.weights = [np.asarray(w, dtype=np.float64) for w in data["weights"]]
        net.biases = [np.asarray(b, dtype=np.float64) for b in data["biases"]]
        for w in net.weights:
            if not np.all(np.isfinite(w)):
                raise ValueError("Non-finite DQN weight detected")
        for b in net.biases:
            if not np.all(np.isfinite(b)):
                raise ValueError("Non-finite DQN bias detected")
        return net


class DQNTrainerAgent:
    def __init__(
        self,
        input_dim: int,
        action_list: tuple[str, ...],
        hidden_sizes: tuple[int, ...] = (64, 64),
        learning_rate: float = 0.001,
        discount_factor: float = 0.98,
        batch_size: int = 32,
        buffer_capacity: int = 8000,
        target_update_steps: int = 150,
        min_replay_size: int = 128,
        double_dqn: bool = True,
        seed: int = 0,
    ) -> None:
        self.action_list = tuple(action_list)
        self.action_to_idx = {a: i for i, a in enumerate(self.action_list)}
        self.discount_factor = float(discount_factor)
        self.batch_size = int(batch_size)
        self.target_update_steps = int(target_update_steps)
        self.min_replay_size = int(min_replay_size)
        self.double_dqn = bool(double_dqn)
        self.online = MLPQNetwork(input_dim, len(self.action_list), hidden_sizes, learning_rate, seed=seed)
        self.target = self.online.clone()
        self.buffer = ReplayBuffer(buffer_capacity, seed=seed)
        self.updates = 0
        self.losses = []

    def q_values_for(self, features: list[float]) -> np.ndarray:
        return self.online.predict(np.asarray(features, dtype=np.float64))

    def select_action(
        self,
        features: list[float],
        allowed_actions: list[str],
        epsilon: float,
        rng: random.Random,
    ) -> str:
        if len(allowed_actions) == 1:
            return allowed_actions[0]
        if rng.random() < epsilon:
            return rng.choice(allowed_actions)
        q = self.q_values_for(features)
        best = max(float(q[self.action_to_idx[a]]) for a in allowed_actions)
        tied = [a for a in allowed_actions if float(q[self.action_to_idx[a]]) == best]
        return rng.choice(tied)

    def observe(
        self,
        state: list[float],
        action: str,
        reward: float,
        next_state: list[float],
        next_allowed_actions: list[str],
        bootstrap: bool,
    ) -> None:
        mask_idx = tuple(self.action_to_idx[a] for a in next_allowed_actions) if bootstrap else ()
        self.buffer.push(
            (
                np.asarray(state, dtype=np.float64),
                self.action_to_idx[action],
                float(reward),
                np.asarray(next_state, dtype=np.float64),
                mask_idx,
                bool(bootstrap and mask_idx),
            )
        )

    def update(self) -> float | None:
        if len(self.buffer) < max(self.min_replay_size, self.batch_size):
            return None
        batch = self.buffer.sample(self.batch_size)
        states = np.stack([b[0] for b in batch], axis=0)
        actions = np.asarray([b[1] for b in batch], dtype=np.int64)
        rewards = np.asarray([b[2] for b in batch], dtype=np.float64)
        next_states = np.stack([b[3] for b in batch], axis=0)
        q_next_target = self.target.predict(next_states)
        q_next_online = self.online.predict(next_states) if self.double_dqn else q_next_target
        targets = rewards.copy()
        for i, item in enumerate(batch):
            mask_idx, do_boot = item[4], item[5]
            if do_boot and mask_idx:
                if self.double_dqn:
                    best_idx = max(mask_idx, key=lambda idx: float(q_next_online[i, idx]))
                    next_val = float(q_next_target[i, best_idx])
                else:
                    next_val = max(float(q_next_target[i, idx]) for idx in mask_idx)
                targets[i] = rewards[i] + self.discount_factor * next_val
        loss = self.online.train_batch(states, actions, targets)
        self.updates += 1
        self.losses.append(loss)
        if self.updates % self.target_update_steps == 0:
            self.target.copy_from(self.online)
        return loss


def _atomic_write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_text(content, encoding="utf-8")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


class AssessorDQNPolicy:
    def __init__(
        self,
        network: MLPQNetwork,
        reward_config: AssessorRewardConfig | None = None,
        training_metadata: dict | None = None,
    ) -> None:
        self.network = network
        self.reward_config = reward_config or AssessorRewardConfig()
        self.training_metadata = dict(training_metadata or {})
        self.actions = list(ASSESSOR_ACTIONS)
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}

    def __call__(self, obs: dict) -> str:
        s = public_state(obs)
        allowed = assessor_actions(s)
        if not allowed:
            raise ValueError("No Assessor decision is available")
        if len(allowed) == 1:
            return allowed[0]
        q = self.network.predict(np.asarray(assessor_feature_vector(s), dtype=np.float64))
        preferred = TAKE_FINAL if confident(s) else CONTINUE
        return max(allowed, key=lambda a: (float(q[self.action_to_idx[a]]), a == preferred))

    def save(self, path: str | Path) -> Path:
        payload = {
            "schema": ASSESSOR_DQN_SCHEMA,
            "actions": self.actions,
            "network": self.network.to_dict(),
            "reward_config": asdict(self.reward_config),
            "training_metadata": self.training_metadata,
        }
        return _atomic_write_json(Path(path), payload)

    @classmethod
    def load(cls, path: str | Path) -> AssessorDQNPolicy:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != ASSESSOR_DQN_SCHEMA or payload.get("actions") != list(ASSESSOR_ACTIONS):
            raise ValueError("Incompatible Assessor DQN policy artifact")
        lr = float(payload.get("training_metadata", {}).get("learning_rate", 0.001))
        return cls(
            MLPQNetwork.from_dict(payload["network"], learning_rate=lr),
            AssessorRewardConfig(**payload["reward_config"]),
            payload.get("training_metadata", {}),
        )


class TutorDQNPolicy:
    def __init__(
        self,
        network: MLPQNetwork,
        reward_config: TutorRewardConfig | None = None,
        training_metadata: dict | None = None,
        representation: str = "baseline",
        actions: tuple[str, ...] = TUTOR_ACTIONS,
    ) -> None:
        self.network = network
        self.reward_config = reward_config or TutorRewardConfig()
        self.training_metadata = dict(training_metadata or {})
        self.representation = representation
        self.actions = list(actions)
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}

    def choose(self, obs: dict) -> dict:
        s = obs if obs.get("schema") == "tutor/1" else tutor_observation(obs)
        acts = tutor_actions(s)
        if not acts:
            return {"action": None, "forced": False, "mask_reason": "no_eligible_learning_action"}
        if len(acts) == 1:
            return {
                "action": acts[0],
                "forced": True,
                "mask_reason": "only_one_action_survives_authoritative_mask",
            }
        feats = np.asarray(tutor_feature_vector(s, self.representation), dtype=np.float64)
        q = self.network.predict(feats)
        key = tutor_state_key(s, self.representation)

        def rank(a: str):
            meta = TABLE[a]
            q_val = float(q[self.action_to_idx[a]]) if a in self.action_to_idx else 0.0
            return (
                q_val,
                preference_priority(s, meta),
                _tie_break_priority(a, s, TABLE),
                fit_priority(a, s, TABLE) if self.representation == "baseline" else 0,
            )

        chosen = max(acts, key=rank)
        chosen_q = float(q[self.action_to_idx[chosen]]) if chosen in self.action_to_idx else 0.0
        return {
            "action": chosen,
            "forced": False,
            "mask_reason": None,
            "q_value": chosen_q,
            "state_key": key,
            "decision_source": "dqn",
        }

    def __call__(self, obs: dict) -> str | None:
        return self.choose(obs)["action"]

    def save(self, path: str | Path) -> Path:
        payload = {
            "schema_version": TUTOR_DQN_SCHEMA,
            "representation": self.representation,
            "actions": self.actions,
            "network": self.network.to_dict(),
            "reward_config": asdict(self.reward_config),
            "training_metadata": self.training_metadata,
        }
        return _atomic_write_json(Path(path), payload)

    @classmethod
    def load(cls, path: str | Path) -> TutorDQNPolicy:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != TUTOR_DQN_SCHEMA:
            raise ValueError(f"Unsupported Tutor DQN policy schema: {payload.get('schema_version')!r}")
        lr = float(payload.get("training_metadata", {}).get("learning_rate", 0.001))
        return cls(
            MLPQNetwork.from_dict(payload["network"], learning_rate=lr),
            TutorRewardConfig(**payload["reward_config"]),
            payload.get("training_metadata", {}),
            payload.get("representation", "baseline"),
            tuple(payload.get("actions", TUTOR_ACTIONS)),
        )
