"""Gymnasium golf task controlled by a 10-by-5 relative-angle schedule."""

from __future__ import annotations

import math
from typing import Sequence

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from golf_env import ACTION_JOINT_NAMES, GolfEnvironment


N_CONTROLLED_JOINTS = 5
N_TIME_BINS = 10
EPISODE_DURATION_S = 10.0
TIME_BIN_S = EPISODE_DURATION_S / N_TIME_BINS
JOINT_SPEED_RAD_S = 0.75
MAX_RELATIVE_ROTATION_RAD = JOINT_SPEED_RAD_S * TIME_BIN_S
FALLBACK_JOINT_LIMIT_RAD = 2.0 * math.pi

ACTION_NAMES = tuple(
    f"{name}_relative_rotation_rad" for name in ACTION_JOINT_NAMES
)
FEATURE_NAMES = tuple(
    f"time_{second:.0f}_to_{second + TIME_BIN_S:.0f}_s"
    for second in np.arange(0.0, EPISODE_DURATION_S, TIME_BIN_S)
)
DEFAULT_MATRIX = np.zeros(
    (N_TIME_BINS, N_CONTROLLED_JOINTS), dtype=np.float64
)

CONTACT_REWARD = 10.0
LAUNCH_SPEED_REWARD = 10.0
LAUNCH_DIRECTION_REWARD = 10.0
TARGET_LAUNCH_SPEED_M_S = 2.0
CENTRAL_HIT_REWARD = 40.0
DISTANCE_REWARD = 40.0
SUNK_REWARD = 30.0
PROXIMITY_REWARD_MAX = 8.0
SMOOTHNESS_PENALTY_WEIGHT = 0.20
MOVEMENT_PENALTY_WEIGHT = 0.02
COLLISION_EVENT_PENALTY = 20.0
COLLISION_TIME_PENALTY_PER_S = 50.0
COLLISION_PENALTY_CAP = 250.0
BALL_SETTLE_SPEED_M_S = 0.03
BALL_SETTLE_TIME_S = 0.50


def positive_shot_reward(distance_m: float, ball_hit: bool,
                         impact_centrality: float, ball_sunk: bool,
                         launch_speed_m_s: float = 0.0,
                         launch_direction_quality: float = 0.0) -> dict:
    """Return terminal positive components (maximum 140 points)."""
    distance = float(distance_m)
    centrality = float(impact_centrality)
    launch_speed = float(launch_speed_m_s)
    direction = float(launch_direction_quality)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("distance_m must be finite and nonnegative")
    if not math.isfinite(centrality) or not 0.0 <= centrality <= 1.0:
        raise ValueError("impact_centrality must be between zero and one")
    if not math.isfinite(launch_speed) or launch_speed < 0:
        raise ValueError("launch_speed_m_s must be finite and nonnegative")
    if not math.isfinite(direction) or not 0.0 <= direction <= 1.0:
        raise ValueError("launch_direction_quality must be between zero and one")
    hit = bool(ball_hit)
    return {
        "contact": CONTACT_REWARD if hit else 0.0,
        "launch_speed": (
            LAUNCH_SPEED_REWARD
            * min(1.0, launch_speed / TARGET_LAUNCH_SPEED_M_S)
            if hit else 0.0
        ),
        "launch_direction": LAUNCH_DIRECTION_REWARD * direction if hit else 0.0,
        "central_hit": CENTRAL_HIT_REWARD * centrality if hit else 0.0,
        "distance": DISTANCE_REWARD / (1.0 + 4.0 * distance) if hit else 0.0,
        "sunk": SUNK_REWARD if hit and ball_sunk else 0.0,
    }


def distance_reward(distance_m: float) -> float:
    """Backward-compatible access to the distance component of a hit."""
    return positive_shot_reward(distance_m, True, 0.0, False)["distance"]


class MatrixGolfPolicy:
    """Regular ProPS schedule: one relative angle for each time/joint cell."""

    def __init__(self, matrix: Sequence[Sequence[float]] | np.ndarray = DEFAULT_MATRIX):
        self.update(matrix)

    def update(self, matrix: Sequence[Sequence[float]] | np.ndarray) -> None:
        candidate = np.asarray(matrix, dtype=np.float64)
        expected = (len(FEATURE_NAMES), len(ACTION_NAMES))
        if candidate.shape != expected:
            raise ValueError(f"matrix must have shape {expected}")
        if not np.all(np.isfinite(candidate)):
            raise ValueError("matrix entries must be finite")
        self.matrix = candidate.copy()

    def action(self, observation: np.ndarray) -> np.ndarray:
        time_row = np.asarray(observation, dtype=np.float64)
        if time_row.shape != (N_TIME_BINS,) or not np.all(np.isfinite(time_row)):
            raise ValueError("observation must be a finite ten-element time row")
        return np.clip(
            time_row @ self.matrix,
            -MAX_RELATIVE_ROTATION_RAD,
            MAX_RELATIVE_ROTATION_RAD,
        ).astype(np.float32)


class GolfRLEnv(gym.Env):
    """Open-loop five-joint golf shot using Gymnasium's current API.

    Joint0 (the base) is mechanically locked. At the start of each one-second
    row, the five action values become relative rotations from the measured
    current joint positions. Position targets are then ramped at the fixed
    environment speed; ProPS cannot alter torque, servo gains, or speed.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, duration_s: float = EPISODE_DURATION_S,
                 frame_skip: int = 20, render_mode: str | None = None,
                 camera: str = "overview"):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if not math.isclose(float(duration_s), EPISODE_DURATION_S):
            raise ValueError("the golf task has a fixed 10-second duration")
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.render_mode = render_mode
        self.camera = camera
        self.sim = GolfEnvironment()
        self.duration_s = EPISODE_DURATION_S
        self.frame_skip = frame_skip
        bounds = np.full(
            N_CONTROLLED_JOINTS, MAX_RELATIVE_ROTATION_RAD, dtype=np.float32
        )
        self.action_space = spaces.Box(low=-bounds, high=bounds, dtype=np.float32)
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(N_TIME_BINS,), dtype=np.float32
        )
        self._joint_ranges = np.array([
            self.sim.model.joint(name).range
            if self.sim.model.joint(name).limited
            else (-FALLBACK_JOINT_LIMIT_RAD, FALLBACK_JOINT_LIMIT_RAD)
            for name in ACTION_JOINT_NAMES
        ], dtype=np.float64)
        self._renderer = None
        self._done = False

    def _time_bin(self) -> int:
        return min(N_TIME_BINS - 1, int(self.sim.data.time / TIME_BIN_S))

    def _features(self) -> np.ndarray:
        features = np.zeros(N_TIME_BINS, dtype=np.float32)
        features[self._time_bin()] = 1.0
        return features

    def _reward_components(self) -> dict:
        positive = self._terminal_components.copy()
        return {
            **positive,
            "proximity": self._proximity_reward,
            "smoothness_penalty": -self._smoothness_penalty,
            "movement_penalty": -self._movement_penalty,
            "collision_penalty": -self._collision_penalty,
            "total": (
                sum(positive.values()) + self._proximity_reward
                - self._smoothness_penalty - self._movement_penalty
                - self._collision_penalty
            ),
        }

    def _info(self) -> dict:
        observation = self.sim.observe()
        return {
            **observation,
            "active_time_row": self._time_bin(),
            "fixed_joint_speed_rad_s": JOINT_SPEED_RAD_S,
            "current_row_goal_rad": tuple(float(v) for v in self._row_goal),
            "ball_settled": self._settled_after_hit_s >= BALL_SETTLE_TIME_S,
            "reward_components": self._reward_components(),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        observation = self.sim.reset()
        positions = np.asarray(observation["controlled_joint_angles_rad"])
        self._position_command = positions.copy()
        self._row_goal = positions.copy()
        self._active_time_bin = -1
        self._previous_row_action = np.zeros(N_CONTROLLED_JOINTS)
        self._smoothness_penalty = 0.0
        self._movement_penalty = 0.0
        self._collision_penalty = 0.0
        self._proximity_reward = 0.0
        self._initial_club_distance = max(
            observation["closest_club_head_distance_m"], 1e-9
        )
        self._last_min_club_distance = observation["closest_club_head_distance_m"]
        self._last_collision_events = 0
        self._last_collision_time_s = 0.0
        self._settled_after_hit_s = 0.0
        self._terminal_components = {
            "contact": 0.0, "launch_speed": 0.0,
            "launch_direction": 0.0, "central_hit": 0.0,
            "distance": 0.0, "sunk": 0.0,
        }
        self._done = False
        return self._features(), self._info()

    def _begin_time_row(self, values: np.ndarray) -> tuple[float, float]:
        """Latch one relative-angle row and return its two penalty increments."""
        current = np.asarray(
            self.sim.observe()["controlled_joint_angles_rad"], dtype=np.float64
        )
        self._row_goal = np.clip(
            current + values, self._joint_ranges[:, 0], self._joint_ranges[:, 1]
        )
        normalized = values / MAX_RELATIVE_ROTATION_RAD
        normalized_delta = (
            values - self._previous_row_action
        ) / (2.0 * MAX_RELATIVE_ROTATION_RAD)
        smoothness = SMOOTHNESS_PENALTY_WEIGHT * float(
            normalized_delta @ normalized_delta
        )
        movement = MOVEMENT_PENALTY_WEIGHT * float(normalized @ normalized)
        self._smoothness_penalty += smoothness
        self._movement_penalty += movement
        self._previous_row_action = values.copy()
        self._active_time_bin = self._time_bin()
        return smoothness, movement

    def step(self, action):
        if self._done:
            raise RuntimeError("episode ended; call reset() before step()")
        values = np.asarray(action, dtype=np.float64)
        if values.shape != (N_CONTROLLED_JOINTS,) or not np.all(np.isfinite(values)):
            raise ValueError("action must contain five finite relative angles")
        values = np.clip(
            values, -MAX_RELATIVE_ROTATION_RAD, MAX_RELATIVE_ROTATION_RAD
        )

        smoothness_delta = movement_delta = 0.0
        if self._time_bin() != self._active_time_bin:
            smoothness_delta, movement_delta = self._begin_time_row(values)

        dt = float(self.sim.model.opt.timestep)
        max_target_step = JOINT_SPEED_RAD_S * dt
        for _ in range(self.frame_skip):
            remaining = self._row_goal - self._position_command
            self._position_command += np.clip(
                remaining, -max_target_step, max_target_step
            )
            observation = self.sim.step(self._position_command)
            if (observation["ball_hit"]
                    and observation["ball_speed_m_s"] <= BALL_SETTLE_SPEED_M_S):
                self._settled_after_hit_s += dt
            else:
                self._settled_after_hit_s = 0.0
            if (observation["time_s"] >= self.duration_s
                    or observation["ball_sunk"]
                    or self._settled_after_hit_s >= BALL_SETTLE_TIME_S):
                break

        new_min = observation["closest_club_head_distance_m"]
        raw_proximity_delta = PROXIMITY_REWARD_MAX * max(
            0.0, self._last_min_club_distance - new_min
        ) / self._initial_club_distance
        new_proximity_total = min(
            PROXIMITY_REWARD_MAX, self._proximity_reward + raw_proximity_delta
        )
        proximity_delta = new_proximity_total - self._proximity_reward
        self._proximity_reward = new_proximity_total
        self._last_min_club_distance = new_min

        new_events = self.sim.collision_events - self._last_collision_events
        new_collision_time = self.sim.collision_time_s - self._last_collision_time_s
        raw_collision_delta = (
            COLLISION_EVENT_PENALTY * new_events
            + COLLISION_TIME_PENALTY_PER_S * new_collision_time
        )
        new_collision_total = min(
            COLLISION_PENALTY_CAP,
            self._collision_penalty + raw_collision_delta,
        )
        collision_delta = new_collision_total - self._collision_penalty
        self._collision_penalty = new_collision_total
        self._last_collision_events = self.sim.collision_events
        self._last_collision_time_s = self.sim.collision_time_s

        info = self._info()
        terminated = bool(info["ball_sunk"] or info["ball_settled"])
        truncated = not terminated and info["time_s"] >= self.duration_s
        self._done = terminated or truncated
        reward = (
            proximity_delta - smoothness_delta - movement_delta - collision_delta
        )
        if self._done:
            self._terminal_components = positive_shot_reward(
                info["distance_to_hole_m"], info["ball_hit"],
                info["impact_centrality"], info["ball_sunk"],
                info["launch_speed_m_s"], info["launch_direction_quality"],
            )
            reward += sum(self._terminal_components.values())
            info = self._info()
        return self._features(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.sim.model, height=480, width=640
            )
        self._renderer.update_scene(self.sim.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.sim = None


gym.register(id="GolfSwing-v0", entry_point="golf_rl_env:GolfRLEnv")
