"""Track the worker's laps: an episode log and the driver of the best lap.

Every episode is appended to ``TmrlData/stats/<run>_episodes.csv``. When an
episode reaches the finish faster than any lap before on this route, the
actor that drove it is saved as ``weights/<run>_best.tmod`` together with
``<run>_best.json``. ``tm-evaluate --weights best`` drives with it.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path

from tmrl.networking import RolloutWorker

from trackmania_ghost_ai.shaping import driven_control

logger = logging.getLogger(__name__)

EPISODE_FIELDS = ["time", "kind", "finished", "seconds", "steps", "track_reward", "crashes"]


class LapRecord:
    """Writes the episode log and keeps the best lap's driver."""

    def __init__(self, stats_path: Path, best_path: Path, dt: float, route: str | None = None,
                 save_best: bool = True):
        self.stats_path = stats_path
        self.best_path = best_path
        self.info_path = best_path.with_suffix(".json")
        self.dt = dt
        self.route = route
        self.save_best = save_best
        self.best_steps = self._load_best_steps()

    def _load_best_steps(self) -> int | None:
        try:
            best = json.loads(self.info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(best, dict) or best.get("route") != self.route:
            return None  # another route: its lap time is no record here
        steps = best.get("steps")
        return steps if isinstance(steps, int) and steps > 0 else None

    def record(self, kind: str, steps: int, track_reward: float, finished: bool, crashes: int,
               actor=None) -> bool:
        """Log one episode; return whether it is a new best lap."""
        seconds = steps * self.dt
        row = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "kind": kind,
            "finished": int(finished),
            "seconds": f"{seconds:.2f}",
            "steps": steps,
            "track_reward": f"{track_reward:.2f}",
            "crashes": crashes,
        }
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not self.stats_path.is_file()
            with self.stats_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        except OSError as exc:
            logger.warning("Could not write episode log %s: %s", self.stats_path, exc)

        logger.info("%s episode: %s in %.2f s, track reward %.1f, %d crash(es).",
                    kind.capitalize(), "FINISHED" if finished else "not finished",
                    seconds, track_reward, crashes)
        if not finished or steps <= 0:
            return False
        if self.best_steps is not None and steps >= self.best_steps:
            return False
        previous = self.best_steps
        self.best_steps = steps
        logger.info("New best lap: %.2f s (before: %s).", seconds,
                    "none" if previous is None else f"{previous * self.dt:.2f} s")
        if self.save_best and actor is not None:
            self._save(actor, row)
        return True

    def _save(self, actor, row) -> None:
        try:
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.best_path.with_suffix(".tmp")
            actor.save(str(tmp))
            tmp.replace(self.best_path)
            info = {**row, "steps": int(row["steps"]), "seconds": float(row["seconds"]),
                    "route": self.route, "weights": self.best_path.name}
            self.info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            logger.info("Saved the best lap's driver to %s.", self.best_path)
        except OSError as exc:
            logger.warning("Could not save the best lap's driver: %s", exc)


class GhostRolloutWorker(RolloutWorker):
    """``RolloutWorker`` that reports every episode to a ``LapRecord``.

    It applies the driving rules (launch, brake release) to the policy's
    action itself, so replay stores the control the car actually received:
    the critics then learn from what really happened.
    """

    lap_record: LapRecord | None = None
    launch_steps = 0
    brake_min_speed = 0.0
    episode_steps = 0
    episode_crashes = 0
    episode_finished = False

    def __init__(self, *args, lap_record: LapRecord | None = None, launch_steps: int = 0,
                 brake_min_speed: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lap_record = lap_record
        self.launch_steps = launch_steps
        self.brake_min_speed = brake_min_speed

    def reset(self, collect_samples):
        self.episode_steps = 0
        self.episode_crashes = 0
        self.episode_finished = False
        return super().reset(collect_samples)

    def act(self, obs, test=False):
        action = super().act(obs, test=test)
        self.episode_steps += 1
        return driven_control(action, float(obs[0][0]), self.episode_steps, self.launch_steps,
                              self.brake_min_speed)

    def step(self, obs, test, collect_samples, last_step=False):
        result = super().step(obs, test, collect_samples, last_step)
        terminated, info = result[2], result[4] or {}
        self.episode_crashes += bool(info.get("crash"))
        self.episode_finished = bool(terminated and info.get("finished"))
        return result

    def collect_train_episode(self, max_samples=None):
        super().collect_train_episode(max_samples)
        self._report("train", self.buffer.stat_train_steps, self.buffer.stat_train_return)

    def run_episode(self, max_samples=None, train=False):
        super().run_episode(max_samples, train=train)
        self._report("test", self.buffer.stat_test_steps, self.buffer.stat_test_return)

    def _report(self, kind, steps, track_reward) -> None:
        if self.lap_record is not None:
            self.lap_record.record(kind, int(steps), float(track_reward), self.episode_finished,
                                   self.episode_crashes, self.actor)
