"""Decoupled 2D Flappy Bird environment for tabular Q-learning.

Pure Python + NumPy (no rendering imports) so training can run headless at
high speed. All physics, state-discretization, and reward-shaping settings
are exposed as top-level configuration dictionaries for easy RL experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. Physics Configuration (Simplified 2D plane: X = forward, Y = altitude)
# ---------------------------------------------------------------------------
PHYSICS_CONFIG: dict[str, float | int] = {
    "dt": 0.05,              # 20 Hz logic steps (2D visualizer interpolates to 60 FPS)
    "ground_y": 0.0,         # Top surface of the ground
    "ceiling_y": 10.0,       # Upper boundary of play area
    "bird_x": 0.0,           # Bird stays at fixed X; pipes scroll left
    "bird_radius": 0.35,     # Circular/box hitbox half-size
    "gravity": -24.0,        # Downward acceleration (units/s^2)
    "flap_velocity": 6.5,    # Instantaneous upward velocity on flap
    "max_fall_speed": -9.0,  # Terminal downward velocity
    "pipe_speed": 4.0,       # Horizontal scroll speed (units/s)
    "pipe_width": 1.2,       # Pipe shaft width along X
    "pipe_gap": 2.8,         # Vertical opening between bottom and top pipes
    "pipe_spacing": 6.5,     # Center-to-center distance between consecutive pipes
    "first_pipe_x": 7.0,     # Spawn X of the first pipe on episode reset
    "gap_min_y": 2.4,        # Lowest allowed gap center Y
    "gap_max_y": 7.6,        # Highest allowed gap center Y
    "despawn_x": -6.0,       # Recycle pipe once its X drops below this
    "num_pipes": 4,          # Number of active pipes in the world
}

# ---------------------------------------------------------------------------
# 2. Compact State Discretization Configuration
# ---------------------------------------------------------------------------
STATE_CONFIG: dict[str, float | bool] = {
    # Horizontal distance to next pipe center: dx = next_pipe.x - bird_x
    "dx_bin_size": 0.75,
    "dx_min": -1.0,
    "dx_max": 7.0,
    # Signed vertical distance to gap center: dy = bird_y - next_pipe.gap_y
    "dy_bin_size": 0.5,
    "dy_min": -5.5,
    "dy_max": 5.5,
    # Optional 3rd feature: vertical velocity (compare 2-feature vs 3-feature)
    "use_vy": False,
    "vy_bin_size": 2.5,
    "vy_min": -9.0,
    "vy_max": 7.0,
}

# ---------------------------------------------------------------------------
# 3. Isolated Reward Shaping Configuration
# ---------------------------------------------------------------------------
REWARD_CONFIG: dict[str, float | bool] = {
    "alive_reward": 0.1,               # Small survival reward per step
    "pass_pipe_reward": 10.0,          # Bonus when clearing a pipe
    "collision_penalty": -100.0,       # Terminal penalty on pipe/ground/ceiling hit
    "use_gap_alignment_bonus": False,  # Toggle optional dense shaping term
    "gap_alignment_bonus": 0.2,        # Max per-step bonus when centered in gap
    "gap_alignment_scale": 1.5,        # |dy| distance where bonus decays to 0
}


@dataclass
class Pipe:
    """Represents a vertical pipe pair with a horizontal opening."""

    x: float
    gap_y: float
    passed: bool = False

    def gap_bottom(self, pipe_gap: float) -> float:
        return self.gap_y - pipe_gap / 2.0

    def gap_top(self, pipe_gap: float) -> float:
        return self.gap_y + pipe_gap / 2.0


def _discretize(value: float, low: float, high: float, bin_size: float) -> int:
    """Clamp a continuous value to [low, high] and map to an integer bin."""
    clamped = min(max(value, low), high)
    return int(round(clamped / bin_size))


class FlappyBirdEnv:
    """Headless Simplified Flappy Bird RL environment."""

    ACTION_NOOP = 0
    ACTION_FLAP = 1
    ACTION_NAMES = {0: "Do Nothing", 1: "Flap"}

    def __init__(
        self,
        state_config: dict[str, Any] | None = None,
        reward_config: dict[str, Any] | None = None,
        physics_config: dict[str, Any] | None = None,
        max_steps: int | None = 3000,
        seed: int | None = None,
    ) -> None:
        self.physics_config: dict[str, Any] = dict(PHYSICS_CONFIG)
        if physics_config:
            self.physics_config.update(physics_config)

        self.state_config: dict[str, Any] = dict(STATE_CONFIG)
        if state_config:
            self.state_config.update(state_config)

        self.reward_config: dict[str, Any] = dict(REWARD_CONFIG)
        if reward_config:
            self.reward_config.update(reward_config)

        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.n_actions = 2

        # Runtime state initialized in reset()
        self.bird_y: float = 0.0
        self.bird_vy: float = 0.0
        self.pipes: list[Pipe] = []
        self.score: int = 0
        self.steps: int = 0
        self.done: bool = False
        self.last_action: int = self.ACTION_NOOP
        self.last_collision: str | None = None

        self.reset()

    @property
    def dt(self) -> float:
        return float(self.physics_config["dt"])

    def _sample_gap_y(self) -> float:
        return float(
            self.rng.uniform(
                self.physics_config["gap_min_y"],
                self.physics_config["gap_max_y"],
            )
        )

    def reset(self) -> tuple[int, ...]:
        """Reset the bird, pipes, and counters to start a new episode."""
        p = self.physics_config
        self.bird_y = (float(p["ground_y"]) + float(p["ceiling_y"])) / 2.0
        self.bird_vy = 0.0
        self.score = 0
        self.steps = 0
        self.done = False
        self.last_action = self.ACTION_NOOP
        self.last_collision = None

        first_x = float(p["first_pipe_x"])
        spacing = float(p["pipe_spacing"])
        num_pipes = int(p["num_pipes"])
        self.pipes = [
            Pipe(x=first_x + i * spacing, gap_y=self._sample_gap_y(), passed=False)
            for i in range(num_pipes)
        ]
        return self.get_state()

    def get_next_pipe(self) -> Pipe:
        """Return the closest upcoming pipe whose trailing edge hasn't cleared the bird."""
        p = self.physics_config
        bird_left = float(p["bird_x"]) - float(p["bird_radius"])
        half_width = float(p["pipe_width"]) / 2.0

        candidates = [pipe for pipe in self.pipes if pipe.x + half_width >= bird_left]
        if candidates:
            return min(candidates, key=lambda pipe: pipe.x)
        return min(self.pipes, key=lambda pipe: pipe.x)

    def get_state(self) -> tuple[int, ...]:
        """Discretize continuous observations into a compact tuple.

        Returns:
            (dx_bin, dy_bin) when state_config['use_vy'] is False, or
            (dx_bin, dy_bin, vy_bin) when state_config['use_vy'] is True.
        """
        p = self.physics_config
        sc = self.state_config

        next_pipe = self.get_next_pipe()
        dx = next_pipe.x - float(p["bird_x"])
        dy = self.bird_y - next_pipe.gap_y  # + above center, - below center

        dx_bin = _discretize(
            dx, float(sc["dx_min"]), float(sc["dx_max"]), float(sc["dx_bin_size"])
        )
        dy_bin = _discretize(
            dy, float(sc["dy_min"]), float(sc["dy_max"]), float(sc["dy_bin_size"])
        )

        if sc["use_vy"]:
            vy_bin = _discretize(
                self.bird_vy,
                float(sc["vy_min"]),
                float(sc["vy_max"]),
                float(sc["vy_bin_size"]),
            )
            return (dx_bin, dy_bin, vy_bin)

        return (dx_bin, dy_bin)

    def _check_collision(self) -> str | None:
        """Return collision type ('ground', 'ceiling', 'pipe') or None."""
        p = self.physics_config
        bird_x = float(p["bird_x"])
        r = float(p["bird_radius"])
        ground_y = float(p["ground_y"])
        ceiling_y = float(p["ceiling_y"])
        half_width = float(p["pipe_width"]) / 2.0
        pipe_gap = float(p["pipe_gap"])

        if self.bird_y - r <= ground_y:
            return "ground"
        if self.bird_y + r >= ceiling_y:
            return "ceiling"

        bird_left = bird_x - r
        bird_right = bird_x + r
        bird_bottom = self.bird_y - r
        bird_top = self.bird_y + r

        for pipe in self.pipes:
            if bird_right > pipe.x - half_width and bird_left < pipe.x + half_width:
                if bird_bottom < pipe.gap_bottom(pipe_gap) or bird_top > pipe.gap_top(pipe_gap):
                    return "pipe"
        return None

    def _compute_reward(
        self,
        terminated: bool,
        passed_this_step: bool,
        next_pipe: Pipe,
    ) -> float:
        """Compute step reward strictly from self.reward_config."""
        rc = self.reward_config
        if terminated:
            return float(rc["collision_penalty"])

        reward = float(rc["alive_reward"])
        if passed_this_step:
            reward += float(rc["pass_pipe_reward"])

        if rc["use_gap_alignment_bonus"]:
            dist = abs(self.bird_y - next_pipe.gap_y)
            scale = max(float(rc["gap_alignment_scale"]), 1e-6)
            alignment = max(0.0, 1.0 - dist / scale)
            reward += float(rc["gap_alignment_bonus"]) * alignment

        return reward

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool, dict[str, Any]]:
        """Advance the simulation by one discrete timestep (dt)."""
        if action not in (self.ACTION_NOOP, self.ACTION_FLAP):
            raise ValueError(f"Invalid action {action!r}; expected 0 (noop) or 1 (flap).")

        if self.done:
            raise RuntimeError("Cannot call step() on a finished episode. Call reset() first.")

        p = self.physics_config
        dt = float(p["dt"])
        self.last_action = int(action)

        # 1. Bird vertical kinematics
        if action == self.ACTION_FLAP:
            self.bird_vy = float(p["flap_velocity"])
        else:
            self.bird_vy = max(
                float(p["max_fall_speed"]),
                self.bird_vy + float(p["gravity"]) * dt,
            )
        self.bird_y += self.bird_vy * dt

        # 2. Scroll pipes left
        scroll_dx = float(p["pipe_speed"]) * dt
        for pipe in self.pipes:
            pipe.x -= scroll_dx

        # 3. Score detection when trailing edge clears bird's trailing edge
        bird_left = float(p["bird_x"]) - float(p["bird_radius"])
        half_width = float(p["pipe_width"]) / 2.0
        passed_this_step = False
        for pipe in self.pipes:
            if not pipe.passed and pipe.x + half_width < bird_left:
                pipe.passed = True
                self.score += 1
                passed_this_step = True

        # 4. Recycle pipes that moved past the left despawn boundary
        despawn_x = float(p["despawn_x"])
        spacing = float(p["pipe_spacing"])
        for pipe in self.pipes:
            if pipe.x < despawn_x:
                rightmost_x = max(other.x for other in self.pipes)
                pipe.x = rightmost_x + spacing
                pipe.gap_y = self._sample_gap_y()
                pipe.passed = False

        # 5. Collision check and reward calculation
        collision = self._check_collision()
        self.last_collision = collision
        terminated = collision is not None

        next_pipe = self.get_next_pipe()
        reward = self._compute_reward(terminated, passed_this_step, next_pipe)

        # 6. Episode truncation check (prevents infinite training episodes)
        self.steps += 1
        truncated = (
            (not terminated)
            and (self.max_steps is not None)
            and (self.steps >= self.max_steps)
        )
        self.done = terminated or truncated

        next_state = self.get_state()
        info = {
            "score": self.score,
            "steps": self.steps,
            "terminated": terminated,
            "truncated": truncated,
            "collision": collision,
            "bird_y": self.bird_y,
            "bird_vy": self.bird_vy,
            "passed_pipe": passed_this_step,
            "dx": next_pipe.x - float(p["bird_x"]),
            "dy": self.bird_y - next_pipe.gap_y,
        }
        return next_state, float(reward), self.done, info

    def get_snapshot(self) -> dict[str, Any]:
        """Return a lightweight copy of continuous positions for smooth 2D interpolation."""
        next_pipe = self.get_next_pipe()
        return {
            "bird_y": float(self.bird_y),
            "bird_vy": float(self.bird_vy),
            "pipes": [(float(pipe.x), float(pipe.gap_y), bool(pipe.passed)) for pipe in self.pipes],
            "score": int(self.score),
            "next_pipe_x": float(next_pipe.x),
            "next_pipe_gap_y": float(next_pipe.gap_y),
        }

    def describe_state_space(self) -> dict[str, Any]:
        """Return bin counts and theoretical maximum Q-table state count."""
        sc = self.state_config
        dx_min_bin = _discretize(sc["dx_min"], sc["dx_min"], sc["dx_max"], sc["dx_bin_size"])
        dx_max_bin = _discretize(sc["dx_max"], sc["dx_min"], sc["dx_max"], sc["dx_bin_size"])
        dx_bins = dx_max_bin - dx_min_bin + 1

        dy_min_bin = _discretize(sc["dy_min"], sc["dy_min"], sc["dy_max"], sc["dy_bin_size"])
        dy_max_bin = _discretize(sc["dy_max"], sc["dy_min"], sc["dy_max"], sc["dy_bin_size"])
        dy_bins = dy_max_bin - dy_min_bin + 1

        info: dict[str, Any] = {
            "features": ("dx", "dy", "vy") if sc["use_vy"] else ("dx", "dy"),
            "dx_bins": dx_bins,
            "dy_bins": dy_bins,
            "total_states": dx_bins * dy_bins,
        }
        if sc["use_vy"]:
            vy_min_bin = _discretize(sc["vy_min"], sc["vy_min"], sc["vy_max"], sc["vy_bin_size"])
            vy_max_bin = _discretize(sc["vy_max"], sc["vy_min"], sc["vy_max"], sc["vy_bin_size"])
            vy_bins = vy_max_bin - vy_min_bin + 1
            info["vy_bins"] = vy_bins
            info["total_states"] = dx_bins * dy_bins * vy_bins
        return info
