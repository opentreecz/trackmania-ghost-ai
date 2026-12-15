"""Keep the AI's fastest finished laps and replay them like demonstrations.

The trainer sees every training episode its workers send. A lap that reaches
the finish is offered to the pool; the ``elite.max_laps`` fastest stay in the
checkpoint and in ``TmrlData/elite``, so new runs on the same route start
from them. A faster lap replaces the slowest one (also on disk), so the examples
get faster as the AI does.

Classes defined here are pickled into TMRL checkpoints, so keep their names
and this module's path stable.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from trackmania_ghost_ai.config import TMRL_DATA_DIR, Config
from trackmania_ghost_ai.demos import (
    HumanReplay,
    _read_lap,
    check_lap,
    lap_from_samples,
    recording_settings,
    write_lap,
)

logger = logging.getLogger(__name__)

# Samples of one unfinished episode kept between buffers. Episodes are far
# shorter; this only bounds memory if a worker never ends one.
MAX_PENDING_SAMPLES = 100_000


def elite_dir(cfg: Config) -> Path:
    return Path(cfg.elite.dir).expanduser() if cfg.elite.dir else TMRL_DATA_DIR / "elite"


class EliteLaps(HumanReplay):
    """The fastest finished AI laps; every step after the reset is an example."""

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self.configure(cfg)

    def configure(self, cfg: Config) -> None:
        """Apply settings that may change between a run's sessions."""
        self.cfg = cfg
        self.max_laps = cfg.elite.max_laps
        self.dt = cfg.environment.rtgym.time_step_duration
        self.directory = elite_dir(cfg)
        while len(self.laps) > self.max_laps:
            self.evict(self.ranking()[-1])

    def steps(self, name) -> int:
        return len(self.laps[name][0]) - 1

    def ranking(self) -> list[str]:
        """Lap names, fastest first (ties: higher track reward first)."""
        return sorted(self.laps, key=lambda n: (self.steps(n), -float(self.laps[n][2].sum())))

    def best_seconds(self) -> float | None:
        ranking = self.ranking()
        return self.steps(ranking[0]) * self.dt if ranking else None

    def offer(self, name, lap) -> bool:
        """Keep ``lap`` if it is among the fastest; return whether it was kept."""
        if name in self.laps:
            return False
        self.add(name, lap)
        while len(self.laps) > self.max_laps:
            self.evict(self.ranking()[-1])
        return name in self.laps

    def evict(self, name) -> None:
        """Drop a lap that is no longer among the fastest, also from disk."""
        self.remove(name)
        try:
            (self.directory / name).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not delete slower elite lap %s: %s", name, exc)

    def offer_episode(self, samples) -> bool:
        """Offer a finished training episode given as compressed buffer samples."""
        try:
            actions, obs, rewards, _, terminal = lap_from_samples(samples)
            expert = np.ones(len(actions), dtype=bool)
            expert[0] = False  # the reset sample is no transition
            lap = check_lap((actions, obs, rewards, expert, terminal), self.cfg)
        except (ValueError, TypeError, IndexError, KeyError):
            return False
        steps = len(actions) - 1
        name = f"elite-{steps:05d}-{datetime.now():%Y%m%d-%H%M%S-%f}.npz"
        previous = self.best_seconds()
        if not self.offer(name, lap):
            return False
        seconds = steps * self.dt
        if previous is None or seconds < previous:
            logger.info("New best lap: %.2f s (before: %s). %d elite lap(s) kept.", seconds,
                        "none" if previous is None else f"{previous:.2f} s", len(self.laps))
        else:
            logger.info("New elite lap: %.2f s (best %.2f s). %d elite lap(s) kept.",
                        seconds, previous, len(self.laps))
        self._save(name, lap)
        return True

    def _save(self, name, lap) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            write_lap(self.directory / name, self.settings, lap)
        except OSError as exc:
            logger.warning("Could not save elite lap %s: %s", name, exc)

    def load(self) -> int:
        """Load the fastest matching laps saved by earlier runs; return how many were kept."""
        kept = 0
        paths = sorted(self.directory.glob("elite-*.npz")) if self.directory.is_dir() else []
        for path in paths:
            if path.name in self.laps:
                continue
            try:
                lap = _read_lap(path, self.settings, self.cfg)
            except ValueError:
                continue  # another route or other settings
            except (OSError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                logger.warning("Skipping elite lap %s: %s", path.name, exc)
                continue
            kept += self.offer(path.name, lap)
        return kept


class EpisodeCollector:
    """Splits incoming buffers into episodes and offers finished ones to the pool."""

    def __init__(self) -> None:
        self.pending: list = []

    def add(self, samples, pool: EliteLaps | None) -> None:
        for sample in samples:
            self.pending.append(sample)
            terminated, truncated, info = sample[3], sample[4], sample[5]
            if terminated or truncated:
                episode, self.pending = self.pending, []
                if pool is not None and terminated and info and info.get("finished"):
                    pool.offer_episode(episode)
        if len(self.pending) > MAX_PENDING_SAMPLES:
            self.pending = []


def configure_elite(memory, cfg: Config) -> None:
    """Attach the elite pool to ``memory`` (new or resumed run)."""
    memory.elite_fraction = cfg.elite.fraction if cfg.elite.enabled else 0.0
    if getattr(memory, "episode_collector", None) is None:
        memory.episode_collector = EpisodeCollector()
    if not cfg.elite.enabled or not cfg.elite.fraction:
        memory.elite_pool = getattr(memory, "elite_pool", None)
        return
    pool = getattr(memory, "elite_pool", None)
    try:
        settings = recording_settings(cfg)
    except OSError:
        logger.warning("No reward route found; elite laps are disabled.")
        memory.elite_pool = None
        return
    env = cfg.environment
    if pool is not None and (pool.settings != settings or pool.frames != env.img_hist_len
                             or pool.history != env.rtgym.act_buf_len):
        logger.warning("Elite laps in the checkpoint belong to another route or settings; "
                       "starting a new elite pool.")
        pool = None
    if pool is None:
        pool = EliteLaps(cfg)
    else:
        pool.configure(cfg)
    memory.elite_pool = pool
    loaded = pool.load()
    if pool.laps:
        logger.info("Elite laps: %d kept (best %.2f s, %d loaded from %s).",
                    len(pool.laps), pool.best_seconds(), loaded, pool.directory)
    else:
        logger.info("No elite laps yet; the fastest finished laps will be kept in %s.",
                    pool.directory)
