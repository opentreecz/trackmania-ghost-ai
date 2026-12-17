"""Environment wrapper and observation utilities for Trackmania LIDAR interface.

Provides helper functions to set up the ``GenericGymEnv`` with the correct
``rtgym`` configuration for the TM20LIDAR interface.
"""

from __future__ import annotations

import logging
import pickle
import time
from functools import partial as _partial
from typing import Any

import numpy as np
import rtgym
from tmrl.envs import GenericGymEnv

from trackmania_ghost_ai.config import TMRL_DATA_DIR, Config, tmrl_interface_name
from trackmania_ghost_ai.demos import human_action
from trackmania_ghost_ai.openplanet import OUTAGE_SECONDS, OpenPlanetClient
from trackmania_ghost_ai.shaping import crash_severity, driven_control

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------


def preprocess_obs(obs: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    """Optional observation post-processing.

    The raw LIDAR observation tuple is:
        (speed [1], lidar [H, 19], prev_act_1 [3], prev_act_2 [3])

    This function is a hook for any additional normalisation or feature
    engineering.  By default it passes through unchanged.
    """
    return obs


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------


def make_rtgym_config(cfg: Config, human: bool = False, takeover=None) -> dict[str, Any]:
    """Build the rtgym configuration dict from project config."""
    config = rtgym.DEFAULT_CONFIG_DICT.copy()
    config.update(
        {
            "interface": resolve_tmrl_interface(cfg, human=human, takeover=takeover),
            "time_step_duration": cfg.environment.rtgym.time_step_duration,
            "start_obs_capture": cfg.environment.rtgym.start_obs_capture,
            "act_buf_len": cfg.environment.rtgym.act_buf_len,
            "benchmark": cfg.environment.rtgym.benchmark,
            "ep_max_length": cfg.environment.rtgym.ep_max_length,
            # As in TMRL's stock config: the interface's wait() releases the
            # gamepad, restarts the race and closes the finish pop-up.
            "wait_on_done": True,
        }
    )
    return config


def resolve_tmrl_interface(cfg: Config, human: bool = False, takeover=None):
    """Resolve the configured TMRL interface name to the callable rtgym expects.

    ``rtgym`` expects ``config["interface"]`` to be a class/callable, not a
    string.  The project config keeps a readable string alias, which is mapped
    here to the corresponding TMRL interface class, extended with this
    project's driving rules.  ``human=True`` lets the player drive instead.
    TMRL's interfaces receive the game's data through ``OpenPlanetClient``.
    """

    try:
        from tmrl.custom.tm import tm_gym_interfaces as interfaces
    except ImportError:  # pragma: no cover - compatibility with older tmrl
        from tmrl.custom import custom_gym_interfaces as interfaces

    # TMRL's own client fails after 10 s without data and never reconnects.
    interfaces.TM2020OpenPlanetClient = OpenPlanetClient
    base_cls = {
        "TM20LIDAR": interfaces.TM2020InterfaceLidar,
        "TM20LIDARPROGRESS": interfaces.TM2020InterfaceLidarProgress,
    }[tmrl_interface_name(cfg.environment.interface)]
    interface_cls = with_driving_rules(
        base_cls,
        human=human,
        takeover=takeover,
        brake_min_speed=cfg.environment.brake_min_speed,
        backward_penalty=cfg.reward.backward_penalty,
        launch_steps=cfg.environment.launch_steps,
        crash_speed_drop=cfg.reward.crash_speed_drop,
        crash_ends_episode=cfg.reward.crash_ends_episode,
    )
    return _partial(
        interface_cls,
        img_hist_len=cfg.environment.img_hist_len,
        # Also used while the player drives: TMRL restarts races with it.
        gamepad=True,
    )


def with_driving_rules(base_cls, *, human: bool, brake_min_speed: float, backward_penalty: float,
                       takeover=None, launch_steps: int = 0, crash_speed_drop: float = 0.0,
                       crash_ends_episode: bool = False):
    """Subclass a TMRL LIDAR interface with this project's driving rules.

    - Brake is ignored below ``brake_min_speed``: in TrackMania, braking while
      (nearly) stopped drives the car in reverse.
    - The AI's first ``launch_steps`` controls after a reset are full gas and
      no brake, with the policy's steering, so every episode starts rolling.
    - Moving backwards along the reward trajectory costs ``backward_penalty``
      times what the same distance forwards earns.
    - A step losing at least ``crash_speed_drop`` speed is a crash: it is
      marked ``info["crash"]`` and, with ``crash_ends_episode``, ends the
      episode once the launch is over.
    - A finish is marked ``info["finished"]``.  Keys are only added when true,
      so the replay memory's info dicts stay empty for ordinary steps.
    - A step that waited ``OUTAGE_SECONDS`` or longer for the game's data is
      marked ``info["stalled"]`` (the seconds waited); ``GhostGymEnv`` ends
      the episode there.
    - ``human``: the player drives.  The AI's controls are never sent, and the
      player's inputs travel with the observation from the same plugin packet.
    """

    class GhostInterface(base_cls):
        _speed = 0.0
        _manual = human
        _steps = 0
        _finished = False
        _braking = False
        _stalled = 0.0

        def reset(self, *args, **kwargs):
            result = super().reset(*args, **kwargs)
            self._steps = 0
            self._stalled = 0.0  # an outage before the episode is not part of it
            return result

        def grab_lidar_speed_and_data(self):
            start = time.monotonic()
            result = super().grab_lidar_speed_and_data()
            waited = time.monotonic() - start
            if waited >= OUTAGE_SECONDS:
                self._stalled = waited
            data = result[-1]
            self._speed = float(data[0])
            self._finished = bool(data[8])
            if human or takeover:
                self._input = human_action(data)
            return result

        def send_control(self, control):
            if human:
                return
            self._steps += 1
            self._braking = False
            if takeover:
                manual = takeover()
                if manual != self._manual:
                    logger.info("Driver: %s", "YOU" if manual else "AI")
                self._manual = manual
                if manual:
                    control = self.get_default_action()
            if control is not None:
                launch = 0 if self._manual else launch_steps
                control = driven_control(control, self._speed, self._steps, launch,
                                         brake_min_speed)
            self._braking = control is not None and float(control[1]) > 0
            super().send_control(control)

        def get_obs_rew_terminated_info(self):
            start_index = self.reward_function.cur_idx
            previous_speed = self._speed
            obs, rew, terminated, info = super().get_obs_rew_terminated_info()
            if self._stalled:
                info["stalled"] = self._stalled
                self._stalled = 0.0
            if human or takeover:
                info.update(action=self._input, finished=self._finished, human=self._manual)
            elif self._finished:
                info["finished"] = True
            # TMRL pays 1/100 per trajectory point gained and nothing for points lost.
            points_lost = start_index - self.reward_function.cur_idx
            if backward_penalty > 0 and points_lost > 0:
                rew -= backward_penalty * points_lost / 100.0
            braking = self._input[1] > 0 if self._manual else self._braking
            if crash_severity(previous_speed, self._speed, crash_speed_drop, braking) > 0:
                info["crash"] = True
                if crash_ends_episode and not self._manual and self._steps > launch_steps:
                    terminated = True
            return obs, rew, terminated, info

    GhostInterface.__name__ = GhostInterface.__qualname__ = f"Ghost{base_cls.__name__}"
    return GhostInterface


# Below this average speed a learning AI should still be able to finish.
LEARNING_SPEED_KMH = 100.0


def check_episode_limit(cfg: Config, route=None) -> float | None:
    """Warn if the time limit only allows finishing the route at racing speed.

    An episode that always reaches ``ep_max_length`` before the finish never
    earns the finish bonus or an elite lap, so the AI cannot learn to finish.
    Returns the average speed (km/h) a finish needs, or None without a route.
    """
    route = TMRL_DATA_DIR / "reward" / "reward.pkl" if route is None else route
    try:
        with open(route, "rb") as file:
            points = np.asarray(pickle.load(file), dtype=np.float64)
    except (OSError, pickle.UnpicklingError, EOFError, ValueError, TypeError):
        return None
    if points.ndim != 2 or len(points) < 2:
        return None
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    rtgym_cfg = cfg.environment.rtgym
    seconds = rtgym_cfg.ep_max_length * rtgym_cfg.time_step_duration
    needed = length / seconds * 3.6
    if needed > LEARNING_SPEED_KMH:
        steps = int(np.ceil(length / (LEARNING_SPEED_KMH / 3.6) / rtgym_cfg.time_step_duration))
        logger.warning(
            "The route is %.0f m long, but episodes end after %.0f s (ep_max_length %d): "
            "finishing needs an average of %.0f km/h. A learning AI is slower, so it would "
            "rarely reach the finish. Set environment.rtgym.ep_max_length to at least %d.",
            length, seconds, rtgym_cfg.ep_max_length, needed, steps)
    return needed


class GhostGymEnv(GenericGymEnv):
    """``GenericGymEnv`` that ends the episode after an outage of the game's data.

    After an outage the car's state no longer follows from the AI's actions
    (the race may even have restarted), so the episode is truncated there, not
    failed, and rtgym's ``wait()`` releases the controller and restarts the
    race as at any episode end.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if info.get("stalled") and not (terminated or truncated):
            logger.warning("Episode ended early: TrackMania sent no data for %.0f s.",
                           info["stalled"])
            truncated = True
            self.unwrapped.wait()
        return obs, reward, terminated, truncated, info


def make_env_cls(cfg: Config, human: bool = False, takeover=None):
    """Return a partially-initialised ``GhostGymEnv`` class.

    This is the ``env_cls`` expected by tmrl's ``RolloutWorker`` and
    ``TorchTrainingOffline``.  ``human=True`` builds it for recording the
    player's driving.
    """
    gym_kwargs = {
        "id": "real-time-gym-ts-v1",
        "gym_kwargs": {"config": make_rtgym_config(cfg, human=human, takeover=takeover)},
    }
    env_cls = _partial(GhostGymEnv, **gym_kwargs)

    logger.info(
        "Environment: interface=%s, dt=%.3f, act_buf=%d, ep_max=%d, "
        "brake_min_speed=%.1f, launch_steps=%d, backward_penalty=%.1f, driver=%s",
        cfg.environment.interface,
        cfg.environment.rtgym.time_step_duration,
        cfg.environment.rtgym.act_buf_len,
        cfg.environment.rtgym.ep_max_length,
        cfg.environment.brake_min_speed,
        cfg.environment.launch_steps,
        cfg.reward.backward_penalty,
        "you" if human else "AI",
    )
    check_episode_limit(cfg)
    return env_cls
