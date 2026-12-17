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
from trackmania_ghost_ai.steps import LIDAR_BEAMS, StepArrays

logger = logging.getLogger(__name__)


def human_action(data) -> np.ndarray:
    """Convert Grab Data's steer, gas and brake into TMRL action order."""
    return np.array(
        [np.clip(data[6], 0, 1), float(bool(data[7])), np.clip(data[5], -1, 1)],
        dtype=np.float32,
    )


def collect_lap(env, buffer, preprocess, compress, actor=None, history=2) -> bool:
    """Use the same compressed reset and step samples as a RolloutWorker.

    The human interface ignores the placeholder action. Replay reconstructs
    action history from the recorded inputs, not rtgym's placeholder history.
    """
    neutral = np.zeros(3, dtype=np.float32)
    obs, _ = env.reset()
    buffer.append_sample(compress(neutral, preprocess(obs), 0, False, False, {}))
    accelerated = corrected = False
    previous = [neutral] * history
    while True:
        command = neutral
        if actor is not None:
            policy_obs = (*preprocess(obs)[:-history], *previous)
            command = actor.act_(policy_obs, test=True)
        obs, reward, done, truncated, info = env.step(command)
        action = info["action"]
        previous = [*previous[1:], action]
        human = info.get("human", True)
        corrected |= human
        accelerated |= bool(action[0] > 0)
        sample = compress(action, preprocess(obs), reward, done, truncated, {"human": human})
        buffer.append_sample(sample)
        buffer.stat_train_steps += 1
        buffer.stat_train_return += reward
        if buffer.stat_train_steps % 20 == 0:
            logger.info("%s input: gas %.2f brake %.2f steer %+.2f",
                        "Your" if human else "AI", *action)
        if done or truncated:
            if actor is not None:
                return corrected and accelerated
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
    lap = lap_from_samples(buffer.memory)
    write_lap(path, recording_settings(cfg), lap)
    return path


def lap_from_samples(samples):
    """Compressed buffer samples -> ``(actions, observations, rewards, human, terminal)``."""
    actions, observations, rewards, terminated, _, infos = zip(*samples)
    return (
        np.asarray(actions, dtype=np.float32),
        np.asarray([np.concatenate(o) for o in observations], dtype=np.float32),
        np.asarray(rewards, dtype=np.float32),
        np.array([False] + [i.get("human", True) for i in infos[1:]], dtype=bool),
        bool(terminated[-1]),
    )


def write_lap(path: Path, settings: str, lap) -> None:
    actions, observations, rewards, human, terminal = lap
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream, settings=settings, actions=actions, observations=observations,
            rewards=rewards, human=human, terminal=terminal,
        )
    tmp.replace(path)


def _read_lap(path, settings, cfg):
    with np.load(path, allow_pickle=False) as lap:
        if lap["settings"].item() != settings:
            raise ValueError("different reward trajectory or recording settings")
        actions, obs, rewards = lap["actions"], lap["observations"], lap["rewards"]
        # Original RecordDemo files contain only human driving.
        human = lap["human"] if "human" in lap else np.ones(len(actions), dtype=bool)
        terminal = bool(lap["terminal"].item()) if "terminal" in lap else True
    return check_lap((actions, obs, rewards, human, terminal), cfg)


def check_lap(lap, cfg):
    """Return ``lap`` if its arrays fit this configuration, else raise ValueError."""
    actions, obs, rewards, human, _ = lap
    n = len(actions)
    progress = tmrl_interface_name(cfg.environment.interface) == "TM20LIDARPROGRESS"
    if (n <= max(cfg.environment.img_hist_len, cfg.environment.rtgym.act_buf_len) + 1
            or human.shape != (n,) or human.dtype != np.bool_ or not human[1:].any()
            or actions.shape != (n, 3) or obs.shape != (n, 21 if progress else 20)
            or rewards.shape != (n,) or np.any(np.abs(actions) > 1)
            or not all(x.dtype == np.float32 and np.isfinite(x).all()
                       for x in (actions, obs, rewards))):
        raise ValueError("invalid lap data")
    return lap


class HumanReplay:
    """Compact, checkpointed laps. AI context is retained but never sampled as expert."""

    _steps: StepArrays | None = None  # all laps joined for sampling; rebuilt after changes
    _rows = None  # each example's step in ``_steps``

    def __init__(self, cfg):
        self.settings = recording_settings(cfg)
        self.frames = cfg.environment.img_hist_len
        self.history = cfg.environment.rtgym.act_buf_len
        self.laps = {}
        self.indices = []

    def __len__(self):
        return len(self.indices)

    def add(self, name, lap):
        self.laps[name] = lap
        self.indices.extend((name, int(i)) for i in np.flatnonzero(lap[3]) if i > 0)
        self._steps = None

    def remove(self, name):
        del self.laps[name]
        self.indices = [index for index in self.indices if index[0] != name]
        self._steps = None

    def __getstate__(self):
        state = self.__dict__.copy()  # the joined arrays are rebuilt, not saved
        state.pop("_steps", None)
        state.pop("_rows", None)
        return state

    def step_arrays(self) -> tuple[StepArrays, np.ndarray]:
        """All laps as one ``StepArrays``, and the step of every example in it."""
        if self._steps is None:
            names = list(self.laps)
            lengths = [len(self.laps[name][0]) for name in names]
            offsets = dict(zip(names, np.cumsum([0, *lengths[:-1]]).tolist()))
            actions, obs, rewards, _, _ = zip(*(self.laps[name] for name in names))
            obs = np.concatenate(obs)
            last = np.zeros(sum(lengths), dtype=bool)
            last[np.cumsum(lengths) - 1] = True
            finished = np.repeat([bool(self.laps[name][4]) for name in names], lengths)
            self._steps = StepArrays(
                features=obs[:, :-LIDAR_BEAMS], lidar=obs[:, -LIDAR_BEAMS:],
                actions=np.concatenate(actions), rewards=np.concatenate(rewards),
                terminated=last & finished, truncated=last & ~finished,
                floor=np.repeat(list(offsets.values()), lengths),
                frames=self.frames, history=self.history,
            )
            self._rows = np.array([offsets[name] + i for name, i in self.indices], dtype=np.int64)
        return self._steps, self._rows

    def sample_rows(self, count, n, gamma, shaping=None):
        """``count`` random examples as n-step rows (see ``StepArrays.n_step_rows``)."""
        steps, rows = self.step_arrays()
        first = rows[np.random.randint(len(rows), size=count)]
        return steps.n_step_rows(first, n, gamma, shaping)

    def __getitem__(self, index):
        name, i = self.indices[index]
        return self.transition(name, i)

    def transition(self, name, i):
        """The lap's step ``i`` (1-based: step 0 is the reset observation)."""
        actions, obs, rewards, _, terminal = self.laps[name]

        def state(t):
            # Pad from the reset observation, never from another lap.
            frames = obs[np.maximum(0, np.arange(t + 1 - self.frames, t + 1)), -19:]
            previous = actions[np.maximum(0, np.arange(t + 1 - self.history, t + 1))]
            features = tuple(obs[t, j:j+1] for j in range(obs.shape[1] - 19))
            return (*features, frames.flatten(), *previous)

        last = i == len(actions) - 1
        return (state(i-1), actions[i], rewards[i], state(i),
                np.float32(last and terminal), np.float32(last and not terminal))


def add_demos_to_memory(run_instance, cfg: Config) -> int:
    """Remember imports in the checkpoint so resuming does not duplicate laps."""
    memory = run_instance.memory
    memory.human_count = 0
    memory.human_decay = None
    if not cfg.demos.use_in_training or not cfg.demos.human_fraction:
        return 0
    directory = demos_dir(cfg)
    pool = getattr(memory, "human_pool", None)
    paths = sorted(directory.glob("lap-*.npz"))
    if not paths and not pool:
        logger.info("No demonstrations found. Using AI-only replay.")
        return 0
    if not pool:
        pool = memory.human_pool = HumanReplay(cfg)
    elif (pool.settings != recording_settings(cfg) or pool.frames != cfg.environment.img_hist_len
          or pool.history != cfg.environment.rtgym.act_buf_len):
        raise ValueError("Checkpoint demonstrations use a different trajectory or settings. "
                         "Use a new run.name.")
    samples = laps = 0
    for path in paths:
        if path.name in pool.laps:
            continue
        try:
            lap = _read_lap(path, pool.settings, cfg)
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
            logger.warning("Skipping demo %s: %s", path.name, exc)
            continue
        before = len(pool)
        pool.add(path.name, lap)
        samples += len(pool) - before
        laps += 1
    logger.info("Added %d recorded laps (%d transitions) from %s to replay.",
                laps, samples, directory)
    if pool:
        wanted = round(memory.batch_size * cfg.demos.human_fraction)
        memory.human_count = min(memory.batch_size - 1, wanted)
        final = round(memory.batch_size * cfg.demos.human_fraction_final)
        memory.human_decay = (final, cfg.demos.human_decay_steps)
        now = memory.current_human_count()  # a resumed run may be well into the decay
        logger.info("Assisted replay: %d human + %d AI per batch (%d human transitions); "
                    "human rows go from %d to %d over the AI's first %d driven steps "
                    "(%d driven so far).",
                    now, memory.batch_size - now, len(pool), memory.human_count,
                    min(final, memory.human_count), cfg.demos.human_decay_steps,
                    memory.driven_steps())
    return samples
