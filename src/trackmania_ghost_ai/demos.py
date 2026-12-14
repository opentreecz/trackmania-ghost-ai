"""Record completed human laps and seed TMRL replay on trainer startup."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from trackmania_ghost_ai.config import TMRL_DATA_DIR, Config, tmrl_interface_name

logger = logging.getLogger(__name__)


def human_action(data) -> np.ndarray:
    """Convert Grab Data's steer, gas and brake into TMRL action order."""
    return np.array(
        [np.clip(data[6], 0, 1), float(bool(data[7])), np.clip(data[5], -1, 1)],
        dtype=np.float32,
    )


def collect_lap(env, buffer, preprocess, compress) -> bool:
    """Use the same compressed reset and step samples as a RolloutWorker.

    The human interface ignores the placeholder action. Replay reconstructs
    action history from the recorded inputs, not rtgym's placeholder history.
    """
    neutral = np.zeros(3, dtype=np.float32)
    obs, _ = env.reset()
    buffer.append_sample(compress(neutral, preprocess(obs), 0, False, False, {}))
    accelerated = False
    while True:
        obs, reward, done, truncated, info = env.step(neutral)
        action = info["action"]
        accelerated |= bool(action[0] > 0)
        buffer.append_sample(compress(action, preprocess(obs), reward, done, truncated, {}))
        buffer.stat_train_steps += 1
        buffer.stat_train_return += reward
        if buffer.stat_train_steps % 20 == 0:
            logger.info("Your input: gas %.2f brake %.2f steer %+.2f", *action)
        if done or truncated:
            return done and info["finished"] and accelerated


def demos_dir(cfg: Config) -> Path:
    return Path(cfg.demos.dir).expanduser() if cfg.demos.dir else TMRL_DATA_DIR / "demos"


def recording_settings(cfg: Config) -> str:
    env = cfg.environment
    trajectory = TMRL_DATA_DIR / "reward" / "reward.pkl"
    return json.dumps({
        "version": 1,
        "trajectory": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        "interface": tmrl_interface_name(env.interface),
        "window": [env.window_width, env.window_height],
        "dt": env.rtgym.time_step_duration,
        "backward_penalty": cfg.reward.backward_penalty,
    }, sort_keys=True)


def save_demo(buffer, cfg: Config, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"lap-{datetime.now():%Y%m%d-%H%M%S-%f}.npz"
    actions, observations, rewards, _, _, _ = zip(*buffer.memory)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream, settings=recording_settings(cfg),
            actions=np.asarray(actions, dtype=np.float32),
            observations=np.asarray([np.concatenate(o) for o in observations], dtype=np.float32),
            rewards=np.asarray(rewards, dtype=np.float32),
        )
    tmp.replace(path)
    return path


def _read_lap(path, settings, cfg):
    from tmrl.networking import Buffer

    with np.load(path, allow_pickle=False) as lap:
        if lap["settings"].item() != settings:
            raise ValueError("different reward trajectory or recording settings")
        actions, obs, rewards = lap["actions"], lap["observations"], lap["rewards"]
    n = len(actions)
    progress = tmrl_interface_name(cfg.environment.interface) == "TM20LIDARPROGRESS"
    if (n <= max(cfg.environment.img_hist_len, cfg.environment.rtgym.act_buf_len) + 1
            or actions.shape != (n, 3) or obs.shape != (n, 21 if progress else 20)
            or rewards.shape != (n,) or np.any(np.abs(actions) > 1)
            or not all(x.dtype == np.float32 and np.isfinite(x).all() for x in (actions, obs, rewards))):
        raise ValueError("invalid lap data")
    buffer = Buffer(maxlen=n)
    for i, row in enumerate(obs):
        observation = (row[:1], row[1:2], row[2:]) if progress else (row[:1], row[1:])
        buffer.append_sample((actions[i], observation, rewards[i], i == n - 1, False, {}))
    return buffer


def add_demos_to_memory(run_instance, cfg: Config) -> int:
    """Remember imports in the checkpoint so resuming does not duplicate laps."""
    if not cfg.demos.use_in_training:
        return 0
    directory = demos_dir(cfg)
    loaded = vars(run_instance).setdefault("loaded_demos", set())
    paths = [p for p in sorted(directory.glob("lap-*.npz")) if p.name not in loaded]
    if not paths:
        return 0
    settings = recording_settings(cfg)
    samples = laps = 0
    for path in paths:
        try:
            buffer = _read_lap(path, settings, cfg)
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
            logger.warning("Skipping demo %s: %s", path.name, exc)
            continue
        run_instance.memory.append_buffer(buffer)
        run_instance.total_samples += len(buffer) - 1
        loaded.add(path.name)
        samples += len(buffer) - 1
        laps += 1
    logger.info("Added %d recorded laps (%d transitions) from %s to replay.", laps, samples, directory)
    return samples
