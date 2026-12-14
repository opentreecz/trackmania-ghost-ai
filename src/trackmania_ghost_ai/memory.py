"""Replay memory for off-policy training.

Wraps TMRL's TrackMania LIDAR memories with project
defaults and optional extensions (e.g. Prioritized Experience Replay).
"""

from __future__ import annotations

import logging
import random
from functools import partial as _partial

from tmrl.custom.custom_memories import MemoryTMLidar, MemoryTMLidarProgress

from trackmania_ghost_ai.config import Config, tmrl_interface_name

logger = logging.getLogger(__name__)


class AssistedReplay:
    """Keep online replay circular and human examples outside its eviction policy."""

    human_count = 0

    def human_samples(self, count):
        return [self.human_pool[random.randrange(len(self.human_pool))] for _ in range(count)]

    def sample(self):
        if not self.human_count:
            return super().sample()
        batch = self.human_samples(self.human_count)
        batch.extend(self[random.randrange(len(self))] for _ in range(self.batch_size - len(batch)))
        # The actor's supervised loss uses only the leading human rows.
        return (*self.collate(batch, self.device), self.human_count)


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
