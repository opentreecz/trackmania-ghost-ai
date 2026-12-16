"""Replay steps as contiguous arrays, sampled as whole n-step batches.

Building every sampled transition separately in Python (as TMRL does) caps
how many updates the trainer can make per second. Here the online replay and
the recorded and elite laps are held as one row per step, and a batch is
gathered with array indexing. Keep this module free of tmrl imports.

Step ``t`` is the transition into observation ``t``; its previous
observation is ``t - 1``. An observation's LIDAR and action history reaches
back at most to ``floor[t]``, the first step of its episode or lap; older
entries repeat the oldest one there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LIDAR_BEAMS = 19


@dataclass
class StepArrays:
    features: np.ndarray  # (N, F): speed [, progress]
    lidar: np.ndarray  # (N, 19)
    actions: np.ndarray  # (N, 3): the action that led to each step
    rewards: np.ndarray  # (N,)
    terminated: np.ndarray  # (N,) bool
    truncated: np.ndarray  # (N,) bool
    floor: np.ndarray  # (N,) int
    frames: int  # LIDAR frames per observation
    history: int  # previous actions per observation

    @property
    def ends(self) -> np.ndarray:
        return self.terminated | self.truncated

    def __len__(self) -> int:
        return len(self.rewards)

    def observations(self, t: np.ndarray) -> tuple:
        """Observations ``t`` as ``(speed, [progress,] lidar history, *previous actions)``."""
        floor = self.floor[t][:, None]
        frames = np.maximum(t[:, None] + np.arange(1 - self.frames, 1), floor)
        lidar = self.lidar[frames].reshape(len(t), -1)
        history = self.actions[np.maximum(t[:, None] + np.arange(1 - self.history, 1), floor)]
        features = self.features[t]
        return (*(features[:, j:j + 1] for j in range(features.shape[1])), lidar,
                *(history[:, j] for j in range(self.history)))

    def n_step_rows(self, first: np.ndarray, n: int, gamma: float, shaping=None,
                    last_step: int | None = None, single=None) -> tuple:
        """Rows of up to ``n`` consecutive steps from each of the steps ``first``.

        A row stops at the end of its episode and at ``last_step``; rows
        marked in ``single`` keep one step. Each step's reward is shaped
        before it is discounted. Returns ``(obs, action, return, last_obs,
        terminated, truncated, discount)``.
        """
        last_step = len(self) - 1 if last_step is None else last_step
        steps = first[:, None] + np.arange(n)
        valid = np.ones(steps.shape, dtype=bool)
        ends = self.ends
        for k in range(1, n):
            valid[:, k] = valid[:, k - 1] & (steps[:, k] <= last_step)
            valid[:, k] &= ~ends[np.minimum(steps[:, k - 1], len(self) - 1)]
        if single is not None:
            valid[single, 1:] = False
        used = steps[valid]
        rewards = self.rewards[used].astype(np.float64)
        if shaping is not None and shaping.active:
            rewards -= shaping.costs(
                prev_speed=self.features[used - 1, 0], speed=self.features[used, 0],
                action=self.actions[used], prev_steer=self.actions[used - 1, 2],
                lidar=self.lidar[used], reward=self.rewards[used],
                terminated=self.terminated[used],
            )
        weighted = np.zeros(steps.shape)
        weighted[valid] = rewards
        returns = weighted @ (gamma ** np.arange(n))
        lengths = valid.sum(axis=1)
        last = first + lengths - 1
        return (self.observations(first - 1), self.actions[first], returns.astype(np.float32),
                self.observations(last), self.terminated[last].astype(np.float32),
                self.truncated[last].astype(np.float32),
                (gamma ** lengths).astype(np.float32))


class ReplayColumns:
    """Contiguous columns mirroring a replay that grows at the end and is trimmed at the front.

    Rows are written into preallocated space and trimming only moves the
    start, so keeping up costs time in proportion to the new rows. ``floor``
    holds each row's episode start as a row id (ids count every row ever added).
    """

    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}
        self.start = self.stop = 0
        self.first_id = 0
        self.last_end_id = -1  # id of the latest row that ended an episode

    def __len__(self) -> int:
        return self.stop - self.start

    @property
    def last_id(self) -> int:
        return self.first_id + len(self) - 1

    def view(self, name: str) -> np.ndarray:
        return self.arrays[name][self.start:self.stop]

    def drop_front(self, count: int) -> None:
        count = min(count, len(self))
        self.start += count
        self.first_id += count

    def extend(self, columns: dict[str, np.ndarray], ends: np.ndarray) -> None:
        n = len(ends)
        if not n:
            return
        ids = self.last_id + 1 + np.arange(n)
        marks = np.maximum.accumulate(np.where(ends, ids, -1))
        floor = np.concatenate(([self.last_end_id], marks[:-1]))
        columns = {**columns, "ends": ends, "floor": np.maximum(floor, self.last_end_id) + 1}
        if not self.arrays or self.stop + n > len(next(iter(self.arrays.values()))):
            size = len(self)
            capacity = max(1024, 2 * (size + n))
            self.arrays = {
                name: _moved(self.arrays.get(name), self.start, size, capacity, column)
                for name, column in columns.items()
            }
            self.start, self.stop = 0, size
        for name, column in columns.items():
            self.arrays[name][self.stop:self.stop + n] = column
        self.stop += n
        if ends.any():
            self.last_end_id = int(ids[np.flatnonzero(ends)[-1]])

    def floor(self) -> np.ndarray:
        """Each row's episode start as a row index (0 if it started before the first row)."""
        return np.maximum(self.view("floor") - self.first_id, 0)


def _moved(old, start, size, capacity, like):
    array = np.empty((capacity, *like.shape[1:]), dtype=like.dtype)
    if old is not None:
        array[:size] = old[start:start + size]
    return array


def floor_after_ends(ends: np.ndarray) -> np.ndarray:
    """For every step, the first step after the last episode end before it."""
    marks = np.where(ends, np.arange(len(ends)), -1)
    last_end = np.maximum.accumulate(marks) if len(marks) else marks
    return np.concatenate(([0], last_end[:-1] + 1)).astype(np.int64)


def mirror_rows(batch: tuple, rows: np.ndarray, history: int) -> tuple:
    """``batch`` with ``rows`` mirrored left to right: LIDAR beams reversed, steering negated.

    The 19 beams are symmetric around straight ahead (beam 9) and the car's
    physics are too, so a mirrored step is one the car could have driven on
    the mirrored road, with the same reward and the same shaping costs.
    """
    obs, action, ret, last_obs, *rest = batch
    return (_mirror_obs(obs, rows, history), _mirror_actions(action, rows), ret,
            _mirror_obs(last_obs, rows, history), *rest)


def _mirror_obs(obs: tuple, rows: np.ndarray, history: int) -> tuple:
    parts = list(obs)
    index = len(parts) - history - 1
    lidar = np.array(parts[index], copy=True)
    frames = lidar.reshape(len(lidar), -1, LIDAR_BEAMS)
    frames[rows] = frames[rows, :, ::-1]
    parts[index] = lidar
    for j in range(index + 1, len(parts)):
        parts[j] = _mirror_actions(parts[j], rows)
    return tuple(parts)


def _mirror_actions(actions: np.ndarray, rows: np.ndarray) -> np.ndarray:
    actions = np.array(actions, copy=True)
    actions[rows, 2] *= -1
    return actions


def concat_rows(parts: list[tuple]) -> tuple:
    """Join row tuples from several sources (observations part by part)."""
    if len(parts) == 1:
        return parts[0]
    joined = []
    for fields in zip(*parts):
        if isinstance(fields[0], tuple):
            joined.append(tuple(np.concatenate(x) for x in zip(*fields)))
        else:
            joined.append(np.concatenate(fields))
    return tuple(joined)
