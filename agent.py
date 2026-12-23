"""Tabular Q-learning agent with epsilon-greedy exploration and persistence."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Default Q-Learning Hyperparameters
# ---------------------------------------------------------------------------
AGENT_CONFIG: dict[str, float] = {
    "alpha": 0.08,          # Learning rate
    "gamma": 0.98,          # Discount factor
    "epsilon_start": 1.0,   # Initial exploration rate
    "epsilon_min": 0.001,   # Floor for exploration rate
    "epsilon_decay": 0.998, # Multiplicative decay per episode
}


class QLearningAgent:
    """Standard tabular Q-learning agent backed by a Python dict + NumPy arrays."""

    def __init__(
        self,
        n_actions: int = 2,
        alpha: float = AGENT_CONFIG["alpha"],
        gamma: float = AGENT_CONFIG["gamma"],
        epsilon_start: float = AGENT_CONFIG["epsilon_start"],
        epsilon_min: float = AGENT_CONFIG["epsilon_min"],
        epsilon_decay: float = AGENT_CONFIG["epsilon_decay"],
        seed: int | None = None,
    ) -> None:
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon = float(epsilon_start)
        self.rng = np.random.default_rng(seed)

        self.q_table: dict[tuple[int, ...], np.ndarray] = {}

    @property
    def num_states(self) -> int:
        """Number of visited discrete states currently stored in the Q-table."""
        return len(self.q_table)

    def _ensure_state(self, state: tuple[int, ...]) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions, dtype=np.float64)
        return self.q_table[state]

    def get_q_values(
        self,
        state: tuple[int, ...],
        readonly: bool = True,
    ) -> np.ndarray:
        """Return Q-values [Q(s, 0), Q(s, 1)] for a state.

        When readonly=True, unvisited states return zeros without growing the Q-table.
        """
        if readonly:
            values = self.q_table.get(state)
            if values is None:
                return np.zeros(self.n_actions, dtype=np.float64)
            return values.copy()
        return self._ensure_state(state)

    def select_action(self, state: tuple[int, ...], greedy: bool = False) -> int:
        """Select an action using epsilon-greedy exploration (or pure greedy)."""
        if not greedy and float(self.rng.random()) < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))

        q_values = self.get_q_values(state, readonly=True)
        # Prefer coasting (0) on exact ties so unvisited states don't spam-flap.
        if q_values[0] == q_values[1]:
            return 0
        return int(np.argmax(q_values))

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        terminated: bool,
    ) -> float:
        """Apply one tabular Q-learning TD update and return the TD error.

        Note: Pass `terminated` (actual collision), NOT `done` (which includes
        max-step truncation), so truncated episodes still bootstrap future value.
        """
        q_values = self._ensure_state(state)
        if terminated:
            best_next = 0.0
        else:
            best_next = float(np.max(self.get_q_values(next_state, readonly=True)))

        td_target = float(reward) + self.gamma * best_next
        td_error = td_target - float(q_values[action])
        q_values[action] += self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> float:
        """Decay exploration rate once per episode and return the updated value."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save the Q-table, hyperparameters, and optional metadata to .pkl or .npy."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "q_table": self.q_table,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "metadata": dict(metadata) if metadata else {},
        }

        suffix = target.suffix.lower()
        if suffix == ".npy":
            np.save(target, np.array(payload, dtype=object), allow_pickle=True)
        elif suffix in (".pkl", ".pickle", ""):
            if suffix == "":
                target = target.with_suffix(".pkl")
            with target.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            raise ValueError(f"Unsupported file format {target.suffix!r}; use .pkl or .npy.")

        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        seed: int | None = None,
    ) -> tuple["QLearningAgent", dict[str, Any]]:
        """Load a saved QLearningAgent and its metadata from .pkl or .npy."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Q-table file not found: {source}")

        suffix = source.suffix.lower()
        if suffix == ".npy":
            raw = np.load(source, allow_pickle=True)
            payload = raw.item() if isinstance(raw, np.ndarray) else raw
        elif suffix in (".pkl", ".pickle"):
            with source.open("rb") as fh:
                payload = pickle.load(fh)
        else:
            raise ValueError(f"Unsupported file format {source.suffix!r}; use .pkl or .npy.")

        if not isinstance(payload, dict) or "q_table" not in payload:
            raise ValueError(f"Invalid Q-table checkpoint format in {source}.")

        agent = cls(
            n_actions=int(payload.get("n_actions", 2)),
            alpha=float(payload.get("alpha", AGENT_CONFIG["alpha"])),
            gamma=float(payload.get("gamma", AGENT_CONFIG["gamma"])),
            epsilon_start=float(payload.get("epsilon_start", AGENT_CONFIG["epsilon_start"])),
            epsilon_min=float(payload.get("epsilon_min", AGENT_CONFIG["epsilon_min"])),
            epsilon_decay=float(payload.get("epsilon_decay", AGENT_CONFIG["epsilon_decay"])),
            seed=seed,
        )
        agent.epsilon = float(payload.get("epsilon", agent.epsilon_min))
        agent.q_table = {
            tuple(int(x) for x in k): np.asarray(v, dtype=np.float64).copy()
            for k, v in payload["q_table"].items()
        }
        metadata = dict(payload.get("metadata", {}))
        return agent, metadata
