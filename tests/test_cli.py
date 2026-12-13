"""Tests for CLI argument parsing."""

from __future__ import annotations

import sys
import types

import pytest

from trackmania_ghost_ai.cli import _build_train_parser, _require_virtual_gamepad
from trackmania_ghost_ai.config import Config


class TestTrainCliParser:
    def test_default_defers_to_config(self):
        parser = _build_train_parser()
        args = parser.parse_args([])
        assert args.local is None
        cfg = Config()
        use_local = cfg.networking.local_mode if args.local is None else args.local
        assert use_local is True

    def test_trainer_only_flag(self):
        parser = _build_train_parser()
        args = parser.parse_args(["--trainer-only"])
        assert args.local is False

    def test_no_local_alias(self):
        parser = _build_train_parser()
        args = parser.parse_args(["--no-local"])
        assert args.local is False

    def test_local_flag_overrides_config(self):
        parser = _build_train_parser()
        args = parser.parse_args(["--local"])
        assert args.local is True


class TestRequireVirtualGamepad:
    def test_failed_check_exits_with_logged_error(self, monkeypatch, caplog):
        def check_virtual_gamepad():
            raise RuntimeError("Cannot create TMRL's virtual Xbox 360 controller")

        environment = types.ModuleType("trackmania_ghost_ai.environment")
        environment.check_virtual_gamepad = check_virtual_gamepad
        monkeypatch.setitem(sys.modules, "trackmania_ghost_ai.environment", environment)

        with pytest.raises(SystemExit) as excinfo:
            _require_virtual_gamepad()

        assert excinfo.value.code == 1
        assert "Cannot create TMRL's virtual Xbox 360 controller" in caplog.text
