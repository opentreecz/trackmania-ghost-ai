"""Replay memory for off-policy training.

Wraps TMRL's TrackMania LIDAR memories with project
defaults and optional extensions (e.g. Prioritized Experience Replay).
"""

from __future__ import annotations

import logging
from functools import partial as _partial

from tmrl.custom.custom_memories import MemoryTMLidar, MemoryTMLidarProgress

from trackmania_ghost_ai.config import Config

logger = logging.getLogger(__name__)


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
    interface = cfg.environment.interface.strip().upper()
    memory_type = (
        MemoryTMLidarProgress
        if interface in {
            "TM20LIDARPROGRESS",
            "TM2020LIDARPROGRESS",
            "TM2020INTERFACELIDARPROGRESS",
        }
        else MemoryTMLidar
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
        "Memory: capacity=%d, batch_size=%d, min_samples=%d",
        cfg.memory.capacity,
        cfg.memory.batch_size,
        cfg.memory.min_samples,
    )
    return memory_cls
