"""Replay memory for off-policy training.

Wraps TMRL's TrackMania LIDAR memories: human, elite and AI transitions are
mixed in every batch, shaped when sampled and folded into n-step returns.
Batches are gathered from array copies of TMRL's lists (see ``steps.py``);
TMRL's per-transition ``self[item]`` stays available and gives the same rows.
"""

from __future__ import annotations

import logging
import random
from functools import partial as _partial
from typing import Any

import numpy as np
import torch
from tmrl.custom.custom_memories import MemoryTMLidar, MemoryTMLidarProgress
from tmrl.memory import Memory

from trackmania_ghost_ai.config import Config, tmrl_interface_name
from trackmania_ghost_ai.steps import ReplayColumns, StepArrays, concat_rows, mirror_rows

logger = logging.getLogger(__name__)


class AssistedReplay(Memory):
    """Online replay mixed with human and elite laps, and shaped when sampled.

    Online replay stays circular; human and elite examples live outside its
    eviction policy. Older checkpoints lack the newer attributes, hence the
    class-level defaults. Deriving from TMRL's ``Memory`` lets ``upgrade_memory``
    turn their plain TMRL memory into this one: Python only switches an
    object's class between classes built on the same base.

    Every sampled row is an ``n_step`` return: the shaped rewards of up to
    ``n_step`` consecutive steps, discounted by ``gamma``, ending early at the
    end of an episode. A batch is ``(obs, action, return, last_obs,
    terminated, truncated, discount, expert)``: ``discount`` is ``gamma`` to
    the power of the steps used (for bootstrapping from ``last_obs``) and the
    leading ``expert`` rows are human or elite examples.
    """

    batch_size: int  # set by the TMRL memory this is mixed into
    human_count = 0
    human_decay: Any = None  # (final count, driven steps to reach it); None = fixed
    elite_fraction = 0.0
    elite_pool: Any = None
    episode_collector: Any = None
    shaping: Any = None
    n_step = 1
    gamma = 0.99
    recent_fraction = 0.0
    recent_steps = 0
    mirror_fraction = 0.0
    mirror_ok = False  # only where observations do not tell the track's side

    def human_samples(self, count):
        return [self.human_pool[random.randrange(len(self.human_pool))] for _ in range(count)]

    def driven_steps(self) -> int:
        """Steps the AI has driven into this replay so far (TMRL's ids count every one)."""
        return int(self.data[0][-1]) + 1 if self.data and len(self.data[0]) else 0

    def current_human_count(self) -> int:
        """Human rows per batch now: ``human_count``, shrinking as the AI drives."""
        if not self.human_count or self.human_decay is None:
            return self.human_count
        final, steps = self.human_decay
        progress = min(1.0, self.driven_steps() / steps) if steps else 1.0
        return int(round(self.human_count + (min(final, self.human_count) - self.human_count)
                         * progress))

    def elite_count(self) -> int:
        if not self.elite_fraction or not self.elite_pool:
            return 0
        wanted = round(self.batch_size * self.elite_fraction)
        return int(max(0, min(wanted, self.batch_size - 1 - self.current_human_count())))

    def expert_samples(self, human: int, elite: int):
        """``human`` demo and ``elite`` lap transitions, in that order."""
        batch = self.human_samples(human) if human else []
        pool = self.elite_pool
        batch.extend(pool[random.randrange(len(pool))] for _ in range(elite))
        return batch

    def sample(self):
        n = max(1, int(self.n_step))
        shaping = self.shaping if self.shaping is not None and self.shaping.active else None
        parts = []
        pools = ((getattr(self, "human_pool", None), self.current_human_count()),
                 (self.elite_pool, self.elite_count()))
        for pool, count in pools:
            if pool and count:
                parts.append(pool.sample_rows(count, n, self.gamma, shaping))
        expert = sum(len(part[1]) for part in parts)
        parts.append(self.online_rows(self.batch_size - expert, n, shaping))
        batch = concat_rows(parts)
        if self.mirror_fraction > 0 and self.mirror_ok:
            rows = np.random.random_sample(len(batch[1])) < self.mirror_fraction
            batch = mirror_rows(batch, rows, self.act_buf_len)
        return (*_to_torch(batch, self.device), expert)

    def online_rows(self, count, n, shaping=None):
        """``count`` random replay transitions as n-step rows.

        Matches TMRL's ``get_transition``: an index whose previous observation
        ends an episode moves to a random neighbour (such a row keeps one
        step), and histories are padded from the episode's first observation.
        """
        size = len(self)
        items = np.random.randint(size, size=count)
        recent = min(size, int(self.recent_steps))
        if self.recent_fraction > 0 and 0 < recent < size:
            # Part of the rows from the newest steps: the current policy's driving.
            pick = np.random.random_sample(count) < self.recent_fraction
            items[pick] = size - recent + np.random.randint(recent, size=int(pick.sum()))
        return self.online_rows_at(items, n, shaping)

    def online_rows_at(self, items, n, shaping=None):
        """``online_rows`` for the replay indices ``items`` (as TMRL's ``self[item]``)."""
        steps = self.step_arrays()
        m, size = self.min_samples, len(self)
        ends = self._columns.view("ends")
        crossing = ends[items + m - 1]
        move = np.where(np.random.random_sample(len(items)) < 0.5, 1, -1)
        move = np.where(items == 0, 1, np.where(items == size - 1, -1, move))
        items = np.where(crossing, items + move, items)
        first = items + m
        return steps.n_step_rows(first, n, self.gamma, shaping, last_step=size - 1 + m,
                                 single=ends[first - 1])

    def step_arrays(self) -> StepArrays:
        """The online replay as ``StepArrays``, updated with what TMRL appended or dropped."""
        ids = self.data[0]
        key = (ids[0], ids[-1], len(ids))
        if getattr(self, "_steps", None) is not None and self._steps_key == key:
            return self._steps
        columns = getattr(self, "_columns", None)
        if columns is not None and columns.first_id <= ids[0] <= columns.last_id + 1 <= ids[-1] + 1:
            columns.drop_front(ids[0] - columns.first_id)
            new_from = columns.last_id + 1 - ids[0]
        else:
            columns = self._columns = ReplayColumns()
            columns.first_id = ids[0]
            new_from = 0
        fresh = {}
        for name, column in self.columns.items():
            values = self.data[column][new_from:]
            if name in ("actions", "speed", "progress", "lidar"):
                fresh[name] = np.asarray(values, dtype=np.float32).reshape(len(values), -1)
            elif name == "rewards":
                fresh[name] = np.asarray(values, dtype=np.float32)
            else:
                fresh[name] = np.asarray(values, dtype=bool)
        columns.extend(fresh, fresh.pop("ends"))
        features = ["speed", "progress"] if "progress" in self.columns else ["speed"]
        self._steps = StepArrays(
            features=np.concatenate([columns.view(name) for name in features], axis=1),
            lidar=columns.view("lidar"), actions=columns.view("actions"),
            rewards=columns.view("rewards"), terminated=columns.view("terminated"),
            truncated=columns.view("truncated"), floor=columns.floor(),
            frames=self.imgs_obs, history=self.act_buf_len,
        )
        self._steps_key = key
        return self._steps

    def __getstate__(self):
        state = self.__dict__.copy()  # the arrays are rebuilt from TMRL's lists
        for name in ("_steps", "_steps_key", "_columns"):
            state.pop(name, None)
        return state

    def append_buffer(self, buffer):
        super().append_buffer(buffer)
        if self.episode_collector is not None:
            pool = self.elite_pool if self.elite_fraction else None
            self.episode_collector.add(buffer.memory, pool)


def _to_torch(batch, device):
    def convert(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)

    return tuple(tuple(convert(x) for x in field) if isinstance(field, tuple) else convert(field)
                 for field in batch)


# Where TMRL's memories keep each kind of value (see their append_buffer).
_LIDAR_COLUMNS = {"actions": 1, "speed": 2, "lidar": 3, "ends": 4, "rewards": 5,
                  "terminated": 7, "truncated": 8}


class AssistedLidar(AssistedReplay, MemoryTMLidar):
    columns = _LIDAR_COLUMNS
    mirror_ok = True


class AssistedProgress(AssistedReplay, MemoryTMLidarProgress):
    columns = {**_LIDAR_COLUMNS, "progress": 7, "terminated": 8, "truncated": 9}


def upgrade_memory(memory):
    """Preserve old replay data and optimizer progress when adding the new sampler."""
    if type(memory) is MemoryTMLidar:
        memory.__class__ = AssistedLidar
    elif type(memory) is MemoryTMLidarProgress:
        memory.__class__ = AssistedProgress


def make_memory_cls(cfg: Config):
    """Return a partially-initialised memory class.

    Parameters
    ----------
    cfg:
        Project configuration.

    Returns
    -------
    partial
        A ``functools.partial`` wrapping a TMRL memory ready for
        instantiation by the tmrl ``Trainer``.
    """
    memory_type = (
        AssistedProgress
        if tmrl_interface_name(cfg.environment.interface) == "TM20LIDARPROGRESS"
        else AssistedLidar
    )

    memory_cls = _partial(
        memory_type,
        memory_size=cfg.memory.capacity,
        batch_size=cfg.memory.batch_size,
        dataset_path="",  # empty = in-memory only
        imgs_obs=cfg.environment.img_hist_len,
        act_buf_len=cfg.environment.rtgym.act_buf_len,
        crc_debug=False,
    )

    logger.info(
        "Memory: capacity=%d, batch_size=%d, start_training=%d",
        cfg.memory.capacity,
        cfg.memory.batch_size,
        cfg.training.start_training,
    )
    return memory_cls
