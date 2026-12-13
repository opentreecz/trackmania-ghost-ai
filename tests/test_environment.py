"""Tests for TMRL environment configuration."""

from __future__ import annotations

import importlib
import sys
import types

from trackmania_ghost_ai.config import Config


def _load_environment_with_fake_tmrl(monkeypatch):
    class GenericGymEnv:
        pass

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

    sys.modules.pop("trackmania_ghost_ai.environment", None)
    environment = importlib.import_module("trackmania_ghost_ai.environment")
    return environment, TM2020InterfaceLidar


def test_rtgym_config_resolves_interface_callable(monkeypatch):
    environment, lidar_cls = _load_environment_with_fake_tmrl(monkeypatch)

    cfg = Config()
    rtgym_config = environment.make_rtgym_config(cfg)

    interface = rtgym_config["interface"]
    assert interface.func is lidar_cls
    assert interface.keywords["img_hist_len"] == cfg.environment.img_hist_len
    assert interface.keywords["gamepad"] is True
    assert not isinstance(interface, str)


def test_rtgym_config_waits_on_done_like_tmrl(monkeypatch):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)

    cfg = Config()
    rtgym_config = environment.make_rtgym_config(cfg)

    assert rtgym_config["wait_on_done"] is True
    assert rtgym_config["act_buf_len"] == cfg.environment.rtgym.act_buf_len
    assert rtgym_config["ep_max_length"] == cfg.environment.rtgym.ep_max_length

