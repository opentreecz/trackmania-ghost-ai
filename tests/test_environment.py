"""Tests for TMRL environment configuration."""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np

from trackmania_ghost_ai.config import Config


def _load_environment_with_fake_tmrl(monkeypatch):
    class GenericGymEnv:
        def step(self, action):
            return self.result

    class TM2020Interface:
        pass

    class TM2020InterfaceLidar:
        pass

    class TM2020InterfaceLidarProgress:
        pass

    tmrl_mod = types.ModuleType("tmrl")
    envs_mod = types.ModuleType("tmrl.envs")
    envs_mod.GenericGymEnv = GenericGymEnv

    custom_mod = types.ModuleType("tmrl.custom")
    tm_mod = types.ModuleType("tmrl.custom.tm")
    interfaces_mod = types.ModuleType("tmrl.custom.tm.tm_gym_interfaces")
    interfaces_mod.TM2020Interface = TM2020Interface
    interfaces_mod.TM2020InterfaceLidar = TM2020InterfaceLidar
    interfaces_mod.TM2020InterfaceLidarProgress = TM2020InterfaceLidarProgress

    for name, module in {
        "tmrl": tmrl_mod,
        "tmrl.envs": envs_mod,
        "tmrl.custom": custom_mod,
        "tmrl.custom.tm": tm_mod,
        "tmrl.custom.tm.tm_gym_interfaces": interfaces_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    # Restore the real module afterwards, so no later test gets this one.
    monkeypatch.setitem(sys.modules, "trackmania_ghost_ai.environment", None)
    sys.modules.pop("trackmania_ghost_ai.environment")
    environment = importlib.import_module("trackmania_ghost_ai.environment")
    return environment, TM2020InterfaceLidar


def test_rtgym_config_resolves_interface_callable(monkeypatch):
    environment, lidar_cls = _load_environment_with_fake_tmrl(monkeypatch)

    cfg = Config()
    rtgym_config = environment.make_rtgym_config(cfg)

    interface = rtgym_config["interface"]
    assert issubclass(interface.func, lidar_cls)
    assert interface.keywords["img_hist_len"] == cfg.environment.img_hist_len
    assert interface.keywords["gamepad"] is True
    assert not isinstance(interface, str)
    # TMRL's interfaces connect to the game with the client that survives outages.
    tmrl_interfaces = sys.modules["tmrl.custom.tm.tm_gym_interfaces"]
    assert tmrl_interfaces.TM2020OpenPlanetClient is environment.OpenPlanetClient


def test_rtgym_config_waits_on_done_like_tmrl(monkeypatch):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)

    cfg = Config()
    rtgym_config = environment.make_rtgym_config(cfg)

    assert rtgym_config["wait_on_done"] is True
    assert rtgym_config["act_buf_len"] == cfg.environment.rtgym.act_buf_len
    assert rtgym_config["ep_max_length"] == cfg.environment.rtgym.ep_max_length


# ---------------------------------------------------------------------------
# Driving rules
# ---------------------------------------------------------------------------


class FakeLidarInterface:
    """The parts of TMRL's LIDAR interface the driving rules build on."""

    def __init__(self):
        self.data = [0.0] * 11  # TMRL plugin data: speed, ..., steer, gas, brake, ...
        self.sent = []
        self.reward_function = types.SimpleNamespace(cur_idx=10)
        self.next_index = 10

    def grab_lidar_speed_and_data(self):
        return "lidar", np.array([self.data[0]]), self.data

    def send_control(self, control):
        self.sent.append(control)

    def get_obs_rew_terminated_info(self):
        self.reward_function.cur_idx = self.next_index
        return "obs", 0.5, False, {}


def _interface(monkeypatch, *, human=False, brake_min_speed=5.0, backward_penalty=1.0, speed=0.0):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)
    interface_cls = environment.with_driving_rules(
        FakeLidarInterface,
        human=human,
        brake_min_speed=brake_min_speed,
        backward_penalty=backward_penalty,
    )
    interface = interface_cls()
    interface.data[0] = speed
    interface.grab_lidar_speed_and_data()
    return interface


def test_brake_is_ignored_when_nearly_stopped(monkeypatch):
    interface = _interface(monkeypatch, speed=2.0)
    control = np.array([1.0, 0.8, -0.3], dtype=np.float32)

    interface.send_control(control)

    np.testing.assert_allclose(interface.sent[0], [1.0, 0.0, -0.3])
    assert control[1] == np.float32(0.8)  # the caller's action is not modified


def test_brake_works_when_moving(monkeypatch):
    interface = _interface(monkeypatch, speed=60.0)

    interface.send_control(np.array([0.0, 0.8, 0.2], dtype=np.float32))

    np.testing.assert_allclose(interface.sent[0], [0.0, 0.8, 0.2])


def test_brake_min_speed_zero_allows_reversing(monkeypatch):
    interface = _interface(monkeypatch, brake_min_speed=0.0, speed=0.0)

    interface.send_control(np.array([0.0, 1.0, 0.0], dtype=np.float32))

    np.testing.assert_allclose(interface.sent[0], [0.0, 1.0, 0.0])


def test_human_driving_sends_no_controls_and_publishes_inputs(monkeypatch):
    interface = _interface(monkeypatch, human=True)
    interface.data[5:8] = [0.4, 1.0, 0.0]  # steer, gas pedal, braking

    interface.grab_lidar_speed_and_data()
    interface.send_control(np.array([1.0, 1.0, 1.0], dtype=np.float32))

    assert interface.sent == []
    _, _, _, info = interface.get_obs_rew_terminated_info()
    np.testing.assert_allclose(info["action"], [1.0, 0.0, 0.4])
    assert not info["finished"]


def test_moving_backwards_along_the_track_costs_reward(monkeypatch):
    interface = _interface(monkeypatch)
    interface.next_index = 7  # three trajectory points lost

    _, reward, _, _ = interface.get_obs_rew_terminated_info()

    assert reward == 0.5 - 0.03


def test_forward_progress_reward_is_unchanged(monkeypatch):
    interface = _interface(monkeypatch)
    interface.next_index = 14

    _, reward, _, _ = interface.get_obs_rew_terminated_info()

    assert reward == 0.5


def test_backward_penalty_zero_keeps_tmrl_reward(monkeypatch):
    interface = _interface(monkeypatch, backward_penalty=0.0)
    interface.next_index = 7

    _, reward, _, _ = interface.get_obs_rew_terminated_info()

    assert reward == 0.5


# ---------------------------------------------------------------------------
# Outages of the game's data
# ---------------------------------------------------------------------------


def test_a_step_that_waited_out_an_outage_is_marked_stalled(monkeypatch):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(environment, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    class Interface(FakeLidarInterface):
        wait = 0.0  # seconds the next packet takes to arrive

        def grab_lidar_speed_and_data(self):
            clock[0] += self.wait
            return super().grab_lidar_speed_and_data()

        def reset(self):
            self.grab_lidar_speed_and_data()  # as TMRL does

        def get_obs_rew_terminated_info(self):
            self.grab_lidar_speed_and_data()  # as TMRL does
            return super().get_obs_rew_terminated_info()

    interface = environment.with_driving_rules(Interface, human=False, brake_min_speed=0.0,
                                               backward_penalty=0.0)()
    interface.wait = 9.0  # a slow game, not yet gone
    assert interface.get_obs_rew_terminated_info()[3] == {}
    interface.wait = 12.0
    assert interface.get_obs_rew_terminated_info()[3] == {"stalled": 12.0}
    interface.reset()  # an outage before the episode is not part of it
    interface.wait = 0.0
    assert interface.get_obs_rew_terminated_info()[3] == {}


def test_a_stalled_step_ends_the_episode_truncated(monkeypatch):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)
    assert environment.make_env_cls(Config()).func is environment.GhostGymEnv
    env = environment.GhostGymEnv()
    waits = []
    env.unwrapped = types.SimpleNamespace(wait=lambda: waits.append(True))

    env.result = ("obs", 0.1, False, False, {})
    assert env.step(None)[2:4] == (False, False) and waits == []

    env.result = ("obs", 0.1, False, False, {"stalled": 12.0})
    assert env.step(None)[2:4] == (False, True)  # not a failure
    assert waits == [True]  # controller released and race restarted, as at any episode end

    env.result = ("obs", 100.0, True, False, {"stalled": 12.0})  # rtgym already ended it
    assert env.step(None)[2:4] == (True, False) and waits == [True]
