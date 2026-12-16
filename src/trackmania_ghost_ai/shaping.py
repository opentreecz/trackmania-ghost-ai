"""Driving penalties computed from a transition's own observations.

The replay memory applies them when it samples, so they also apply to older
checkpoints and to recorded or elite laps, and changing a weight never
invalidates recordings. Keep this module free of tmrl imports.

An episode that ends before the finish costs ``failure_penalty`` once.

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
# A terminal step earning at least this reached the finish (TMRL adds its
# END_OF_TRACK bonus, 100 by default; one step of driving earns well below 1).
FINISH_MIN_REWARD = 10.0


@dataclass(frozen=True)
class Shaping:
    crash_speed_drop: float = 0.0
    crash_penalty: float = 0.0
    wall_distance: float = 0.0
    wall_penalty: float = 0.0
    steer_change_penalty: float = 0.0
    failure_penalty: float = 0.0

    @classmethod
    def from_config(cls, reward) -> Shaping:
        return cls(
            crash_speed_drop=reward.crash_speed_drop,
            crash_penalty=reward.crash_penalty,
            wall_distance=reward.wall_distance,
            wall_penalty=reward.wall_penalty,
            steer_change_penalty=reward.steer_change_penalty,
            failure_penalty=getattr(reward, "failure_penalty", 0.0),
        )

    @property
    def active(self) -> bool:
        crash = self.crash_speed_drop > 0 and self.crash_penalty > 0
        wall = self.wall_distance > 0 and self.wall_penalty > 0
        return crash or wall or self.steer_change_penalty > 0 or self.failure_penalty > 0

    def penalty(self, prev_obs, obs) -> float:
        """The driving cost of one step (crash, wall, zig-zag)."""
        return float(self.penalties([(prev_obs, None, 0.0, obs, 0.0, 0.0)])[0])

    def penalties(self, transitions) -> np.ndarray:
        """The cost of every transition, computed for all of them at once."""
        if not transitions:
            return np.zeros(0, dtype=np.float32)
        part = lidar_index(transitions[0][3])
        return self.costs(
            prev_speed=np.array([t[0][0][0] for t in transitions], dtype=np.float32),
            speed=np.array([t[3][0][0] for t in transitions], dtype=np.float32),
            action=np.stack([t[3][-1] for t in transitions]).astype(np.float32),
            prev_steer=np.array([t[0][-1][2] for t in transitions], dtype=np.float32),
            lidar=np.stack([t[3][part][-LIDAR_BEAMS:] for t in transitions]),
            reward=np.array([t[2] for t in transitions], dtype=np.float32),
            terminated=np.array([bool(t[4]) for t in transitions]),
        )

    def costs(self, prev_speed, speed, action, prev_steer, lidar, reward, terminated):
        """The cost of steps given as arrays.

        ``action`` is the step's action (rows of gas, brake, steer),
        ``prev_steer`` the steering of the step before and ``lidar`` the
        latest LIDAR frame after the step.
        """
        cost = np.zeros(len(speed), dtype=np.float32)
        if self.crash_penalty > 0:
            severity = crash_severities(prev_speed, speed, self.crash_speed_drop,
                                        action[:, 1] > 0)
            cost += self.crash_penalty * severity
        if self.wall_penalty > 0 and self.wall_distance > 0:
            closest = np.min(lidar, axis=1).astype(np.float32)
            cost += self.wall_penalty * np.maximum(0.0, 1.0 - closest / self.wall_distance)
        if self.steer_change_penalty > 0:
            cost += self.steer_change_penalty * np.abs(action[:, 2] - prev_steer)
        if self.failure_penalty > 0:
            # The episode ended before the finish.
            cost += self.failure_penalty * (terminated & (reward < FINISH_MIN_REWARD))
        return cost

    def apply(self, transition):
        prev_obs, action, reward, obs, terminated, truncated = transition
        reward = np.float32(reward - self.penalties([transition])[0])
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


def lidar_index(obs) -> int:
    """Position of the flattened LIDAR history: the only observation part longer than 3."""
    return next(i for i, part in enumerate(obs)
                if np.size(part) > 3 and np.size(part) % LIDAR_BEAMS == 0)


def lidar_frames(obs) -> np.ndarray:
    """The flattened LIDAR history."""
    return np.asarray(obs[lidar_index(obs)])


def crash_severity(prev_speed: float, speed: float, threshold: float,
                   braking: bool = False) -> float:
    """0 without a crash, else how many thresholds of speed one step lost (<= 3).

    Reversing counts as standing still, so a bounce off a wall counts in full.
    ``braking``: the step's action braked, so a larger drop is needed.
    """
    severity = crash_severities(np.array([prev_speed]), np.array([speed]), threshold,
                                np.array([braking]))
    return float(severity[0])


def crash_severities(prev_speed, speed, threshold: float, braking) -> np.ndarray:
    """``crash_severity`` for arrays of steps."""
    if threshold <= 0:
        return np.zeros(np.shape(speed), dtype=np.float32)
    thresholds = np.where(braking, threshold * BRAKING_TOLERANCE, threshold)
    drop = np.maximum(prev_speed, 0.0) - np.maximum(speed, 0.0)
    severity = np.minimum(drop / thresholds, MAX_CRASH_SEVERITY)
    return np.where(drop >= thresholds, severity, 0.0).astype(np.float32)
