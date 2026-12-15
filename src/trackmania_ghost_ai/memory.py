"""Replay memory for off-policy training.

Wraps TMRL's TrackMania LIDAR memories with project
defaults and optional extensions (e.g. Prioritized Experience Replay).
"""

from __future__ import annotations

import logging
import random
from functools import partial as _partial
from typing import Any

from tmrl.custom.custom_memories import MemoryTMLidar, MemoryTMLidarProgress

from trackmania_ghost_ai.config import Config, tmrl_interface_name

logger = logging.getLogger(__name__)


class AssistedReplay:
    """Online replay mixed with human and elite laps, and shaped when sampled.

    Online replay stays circular; human and elite examples live outside its
    eviction policy. Older checkpoints lack the newer attributes, hence the
    class-level defaults.
    """

    batch_size: int  # set by the TMRL memory this is mixed into
    human_count = 0
    elite_fraction = 0.0
    elite_pool: Any = None
    episode_collector: Any = None
    shaping: Any = None

    def human_samples(self, count):
        return [self.human_pool[random.randrange(len(self.human_pool))] for _ in range(count)]

    def elite_count(self) -> int:
        if not self.elite_fraction or not self.elite_pool:
            return 0
        wanted = round(self.batch_size * self.elite_fraction)
        return int(max(0, min(wanted, self.batch_size - 1 - self.human_count)))

    def expert_samples(self, human: int, elite: int):
        """``human`` demo and ``elite`` lap transitions, in that order."""
        batch = self.human_samples(human) if human else []
        pool = self.elite_pool
        batch.extend(pool[random.randrange(len(pool))] for _ in range(elite))
        return batch

    def sample(self):
        human, elite = self.human_count, self.elite_count()
        batch = self.expert_samples(human, elite)
        expert = len(batch)
        batch.extend(self[random.randrange(len(self))] for _ in range(self.batch_size - expert))
        if self.shaping is not None and self.shaping.active:
            batch = [self.shaping.apply(transition) for transition in batch]
        collated = self.collate(batch, self.device)
        # The actor's supervised loss uses only the leading expert rows.
        return (*collated, expert) if expert else collated

    def append_buffer(self, buffer):
        super().append_buffer(buffer)
        if self.episode_collector is not None:
            pool = self.elite_pool if self.elite_fraction else None
            self.episode_collector.add(buffer.memory, pool)


class AssistedLidar(AssistedReplay, MemoryTMLidar):
    pass


class AssistedProgress(AssistedReplay, MemoryTMLidarProgress):
    pass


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
