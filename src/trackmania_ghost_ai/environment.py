"""Environment wrapper and observation utilities for Trackmania LIDAR interface.

Provides helper functions to set up the ``GenericGymEnv`` with the correct
``rtgym`` configuration for the TM20LIDAR interface.
"""

from __future__ import annotations

import logging
from functools import partial as _partial
from typing import Any

import numpy as np
import rtgym

from tmrl.envs import GenericGymEnv

from trackmania_ghost_ai.config import Config, tmrl_interface_name
from trackmania_ghost_ai.demos import human_action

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
    """

    try:
        from tmrl.custom.tm.tm_gym_interfaces import (
            TM2020InterfaceLidar,
            TM2020InterfaceLidarProgress,
        )
    except ImportError:  # pragma: no cover - compatibility with older tmrl
        from tmrl.custom.custom_gym_interfaces import (
            TM2020InterfaceLidar,
            TM2020InterfaceLidarProgress,
        )

    base_cls = {
        "TM20LIDAR": TM2020InterfaceLidar,
        "TM20LIDARPROGRESS": TM2020InterfaceLidarProgress,
    }[tmrl_interface_name(cfg.environment.interface)]
    interface_cls = with_driving_rules(
        base_cls,
        human=human,
        takeover=takeover,
        brake_min_speed=cfg.environment.brake_min_speed,
        backward_penalty=cfg.reward.backward_penalty,
    )
    return _partial(
        interface_cls,
        img_hist_len=cfg.environment.img_hist_len,
        # Also used while the player drives: TMRL restarts races with it.
        gamepad=True,
    )


def with_driving_rules(base_cls, *, human: bool, brake_min_speed: float, backward_penalty: float, takeover=None):
    """Subclass a TMRL LIDAR interface with this project's driving rules.

    - Brake is ignored below ``brake_min_speed``: in TrackMania, braking while
      (nearly) stopped drives the car in reverse.
    - Moving backwards along the reward trajectory costs ``backward_penalty``
      times what the same distance forwards earns.
    - ``human``: the player drives.  The AI's controls are never sent, and the
      player's inputs travel with the observation from the same plugin packet.
    """

    class GhostInterface(base_cls):
        _speed = 0.0
        _manual = human

        def grab_lidar_speed_and_data(self):
            result = super().grab_lidar_speed_and_data()
            data = result[-1]
            self._speed = float(data[0])
            if human or takeover:
                self._input = human_action(data)
                self._finished = bool(data[8])
            return result

        def send_control(self, control):
            if human:
                return
            if takeover:
                manual = takeover()
                if manual != self._manual:
                    logger.info("Driver: %s", "YOU" if manual else "AI")
                self._manual = manual
                if manual:
                    control = self.get_default_action()
            if (
                control is not None
                and brake_min_speed > 0
                and control[1] > 0
                and self._speed < brake_min_speed
            ):
                control = np.array(control, dtype=np.float32)
                control[1] = 0.0
            super().send_control(control)

        def get_obs_rew_terminated_info(self):
            start_index = self.reward_function.cur_idx
            obs, rew, terminated, info = super().get_obs_rew_terminated_info()
            if human or takeover:
                info.update(action=self._input, finished=self._finished, human=self._manual)
            # TMRL pays 1/100 per trajectory point gained and nothing for points lost.
            points_lost = start_index - self.reward_function.cur_idx
            if backward_penalty > 0 and points_lost > 0:
                rew -= backward_penalty * points_lost / 100.0
            return obs, rew, terminated, info

    GhostInterface.__name__ = GhostInterface.__qualname__ = f"Ghost{base_cls.__name__}"
    return GhostInterface


def make_env_cls(cfg: Config, human: bool = False, takeover=None):
    """Return a partially-initialised ``GenericGymEnv`` class.

    This is the ``env_cls`` expected by tmrl's ``RolloutWorker`` and
    ``TorchTrainingOffline``.  ``human=True`` builds it for recording the
    player's driving.
    """
    gym_kwargs = {
        "id": "real-time-gym-ts-v1",
        "gym_kwargs": {"config": make_rtgym_config(cfg, human=human, takeover=takeover)},
    }
    env_cls = _partial(GenericGymEnv, **gym_kwargs)

    logger.info(
        "Environment: interface=%s, dt=%.3f, act_buf=%d, ep_max=%d, "
        "brake_min_speed=%.1f, backward_penalty=%.1f, driver=%s",
        cfg.environment.interface,
        cfg.environment.rtgym.time_step_duration,
        cfg.environment.rtgym.act_buf_len,
        cfg.environment.rtgym.ep_max_length,
        cfg.environment.brake_min_speed,
        cfg.reward.backward_penalty,
        "you" if human else "AI",
    )
    return env_cls
