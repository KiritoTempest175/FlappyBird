"""Tabular Q-learning agent with epsilon-greedy exploration and persistence."""

from __future__ import annotations

import csv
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
        """Save the Q-table to .csv (human-readable), .pkl, or .npy."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        suffix = target.suffix.lower()
        if suffix == "":
            target = target.with_suffix(".csv")
            suffix = ".csv"

        if suffix == ".csv":
            use_vy = bool((metadata or {}).get("state_config", {}).get("use_vy", False))
            if self.q_table:
                first_key = next(iter(self.q_table))
                use_vy = len(first_key) == 3

            header = (
                ["dx_bin", "dy_bin", "vy_bin", "q_do_nothing", "q_flap", "best_action", "action_name"]
                if use_vy
                else ["dx_bin", "dy_bin", "q_do_nothing", "q_flap", "best_action", "action_name"]
            )
            with target.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                for state, q_vals in sorted(self.q_table.items()):
                    q0, q1 = float(q_vals[0]), float(q_vals[1])
                    best = 0 if q0 >= q1 else 1
                    name = "Do Nothing" if best == 0 else "Flap"
                    writer.writerow([*state, f"{q0:.6f}", f"{q1:.6f}", best, name])
            return target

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

        if suffix == ".npy":
            np.save(target, np.array(payload, dtype=object), allow_pickle=True)
        elif suffix in (".pkl", ".pickle"):
            with target.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            raise ValueError(f"Unsupported file format {target.suffix!r}; use .csv, .pkl, or .npy.")

        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        seed: int | None = None,
    ) -> tuple["QLearningAgent", dict[str, Any]]:
        """Load a saved QLearningAgent and its metadata from .csv, .pkl, or .npy."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Q-table file not found: {source}")

        suffix = source.suffix.lower()
        if suffix == ".csv":
            with source.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                fieldnames = reader.fieldnames or []
                if "dx_bin" not in fieldnames or "dy_bin" not in fieldnames:
                    raise ValueError(f"Invalid CSV Q-table header in {source}: {fieldnames}")
                use_vy = "vy_bin" in fieldnames
                agent = cls(seed=seed)
                agent.epsilon = agent.epsilon_min
                for row in reader:
                    state = (
                        (int(row["dx_bin"]), int(row["dy_bin"]), int(row["vy_bin"]))
                        if use_vy
                        else (int(row["dx_bin"]), int(row["dy_bin"]))
                    )
                    agent.q_table[state] = np.array(
                        [float(row["q_do_nothing"]), float(row["q_flap"])],
                        dtype=np.float64,
                    )
            return agent, {"state_config": {"use_vy": use_vy}}

        if suffix == ".npy":
            raw = np.load(source, allow_pickle=True)
            payload = raw.item() if isinstance(raw, np.ndarray) else raw
        elif suffix in (".pkl", ".pickle"):
            with source.open("rb") as fh:
                payload = pickle.load(fh)
        else:
            raise ValueError(f"Unsupported file format {source.suffix!r}; use .csv, .pkl, or .npy.")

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
