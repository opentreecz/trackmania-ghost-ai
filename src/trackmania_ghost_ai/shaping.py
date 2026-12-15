"""Driving penalties computed from a transition's own observations.

The replay memory applies them when it samples, so they also apply to older
checkpoints and to recorded or elite laps, and changing a weight never
invalidates recordings. Keep this module free of tmrl imports.

A transition is ``(prev_obs, action, reward, obs, terminated, truncated)``
where an observation is ``(speed, [progress,] lidar_frames, *previous_actions)``
and its last element is the action that led to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LIDAR_BEAMS = 19
# A crash this many times the threshold or harder costs the most.
MAX_CRASH_SEVERITY = 3.0
# While braking, a step must lose this many times more speed to be a crash.
BRAKING_TOLERANCE = 2.0


@dataclass(frozen=True)
class Shaping:
    crash_speed_drop: float = 0.0
    crash_penalty: float = 0.0
    wall_distance: float = 0.0
    wall_penalty: float = 0.0
    steer_change_penalty: float = 0.0

    @classmethod
    def from_config(cls, reward) -> Shaping:
        return cls(
            crash_speed_drop=reward.crash_speed_drop,
            crash_penalty=reward.crash_penalty,
            wall_distance=reward.wall_distance,
            wall_penalty=reward.wall_penalty,
            steer_change_penalty=reward.steer_change_penalty,
        )

    @property
    def active(self) -> bool:
        crash = self.crash_speed_drop > 0 and self.crash_penalty > 0
        wall = self.wall_distance > 0 and self.wall_penalty > 0
        return crash or wall or self.steer_change_penalty > 0

    def penalty(self, prev_obs, obs) -> float:
        cost = 0.0
        if self.crash_penalty > 0:
            braking = float(obs[-1][1]) > 0
            severity = crash_severity(float(prev_obs[0][0]), float(obs[0][0]),
                                      self.crash_speed_drop, braking)
            cost += self.crash_penalty * severity
        if self.wall_penalty > 0 and self.wall_distance > 0:
            closest = float(np.min(lidar_frames(obs)[-LIDAR_BEAMS:]))
            cost += self.wall_penalty * max(0.0, 1.0 - closest / self.wall_distance)
        if self.steer_change_penalty > 0:
            steer, previous = float(obs[-1][2]), float(prev_obs[-1][2])
            cost += self.steer_change_penalty * abs(steer - previous)
        return cost

    def apply(self, transition):
        prev_obs, action, reward, obs, terminated, truncated = transition
        reward = np.float32(reward - self.penalty(prev_obs, obs))
        return prev_obs, action, reward, obs, terminated, truncated


def driven_control(control, speed: float, step: int, launch_steps: int,
                   brake_min_speed: float) -> np.ndarray:
    """The control the driving rules send for the AI's ``step``-th action (1-based).

    - During the launch (``step <= launch_steps``): full gas, no brake, the
      policy's steering.
    - Brake is released below ``brake_min_speed``: braking while (nearly)
      stopped drives the car in reverse.
    Applying it twice gives the same control, so the worker and the game
    interface can both apply it.
    """
    sent: np.ndarray = np.array(control, dtype=np.float32)
    if step <= launch_steps:
        sent[0], sent[1] = 1.0, 0.0
    if brake_min_speed > 0 and sent[1] > 0 and speed < brake_min_speed:
        sent[1] = 0.0
    return sent


def lidar_frames(obs) -> np.ndarray:
    """The flattened LIDAR history: the only observation part longer than 3."""
    frames = next(part for part in obs if np.size(part) > 3 and np.size(part) % LIDAR_BEAMS == 0)
    return np.asarray(frames)


def crash_severity(prev_speed: float, speed: float, threshold: float,
                   braking: bool = False) -> float:
    """0 without a crash, else how many thresholds of speed one step lost (<= 3).

    Reversing counts as standing still, so a bounce off a wall counts in full.
    ``braking``: the step's action braked, so a larger drop is needed.
    """
    if threshold <= 0:
        return 0.0
    if braking:
        threshold *= BRAKING_TOLERANCE
    drop = max(prev_speed, 0.0) - max(speed, 0.0)
    if drop < threshold:
        return 0.0
    return min(drop / threshold, MAX_CRASH_SEVERITY)
