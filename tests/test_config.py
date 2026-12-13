"""Tests for configuration loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trackmania_ghost_ai.config import (
    Config,
    load_config,
    sync_tmrl_config,
    tmrl_interface_name,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestConfigDefaults:
    """Config should have sensible defaults even without a file."""

    def test_default_config_creates_without_error(self):
        cfg = Config()
        assert cfg.run.name == "ghost-ai-default"
        assert cfg.algorithm.name == "SAC"

    def test_default_gamma(self):
        cfg = Config()
        assert cfg.algorithm.gamma == 0.995

    def test_default_observation_dim(self):
        cfg = Config()
        # speed(1) + lidar(4*19) + prev_actions(2*3) = 83
        assert cfg.observation.flat_dim == 83

    def test_default_action_dim(self):
        cfg = Config()
        assert cfg.action.dim == 3

    def test_default_hidden_sizes(self):
        cfg = Config()
        assert cfg.algorithm.actor.hidden_sizes == [256, 256]


class TestConfigLoading:
    """Loading from YAML files."""

    def test_load_missing_file_returns_defaults(self, tmp_path):
        cfg = load_config(tmp_path / "nonexistent.yaml")
        assert isinstance(cfg, Config)
        assert cfg.run.seed == 42

    def test_load_project_config(self):
        """Load the actual project config file."""
        project_config = Path(__file__).parent.parent / "configs" / "training.yaml"
        if not project_config.exists():
            pytest.skip("Project config not found")

        cfg = load_config(project_config)
        assert cfg.run.name == "ghost-ai-default"
        assert cfg.algorithm.gamma == 0.995
        assert cfg.memory.batch_size == 256

    def test_load_partial_override(self, tmp_path):
        """Partial YAML should override only specified keys."""
        partial_yaml = tmp_path / "partial.yaml"
        partial_yaml.write_text(
            "run:\n  name: custom-run\n  seed: 123\n"
        )
        cfg = load_config(partial_yaml)
        assert cfg.run.name == "custom-run"
        assert cfg.run.seed == 123
        # Other defaults should remain
        assert cfg.algorithm.gamma == 0.995


class TestTmrlInterfaceName:
    def test_aliases_are_normalised(self):
        assert tmrl_interface_name("TM20LIDAR") == "TM20LIDAR"
        assert tmrl_interface_name(" tm2020lidar ") == "TM20LIDAR"
        assert tmrl_interface_name("TM20LidarProgress") == "TM20LIDARPROGRESS"

    def test_image_interface_is_rejected(self):
        with pytest.raises(ValueError, match="Supported values"):
            tmrl_interface_name("TM20IMAGES")


class TestSyncTmrlConfig:
    """TMRL's stock config.json is the 256x128 image preset."""

    @staticmethod
    def _write_stock_config(path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "RUN_NAME": "SAC_4_imgs_pretrained",
                    "ENV": {
                        "RTGYM_INTERFACE": "TM20IMAGES",
                        "WINDOW_WIDTH": 256,
                        "WINDOW_HEIGHT": 128,
                        "IMG_HIST_LEN": 4,
                        "RTGYM_CONFIG": {"wait_on_done": True},
                    },
                }
            ),
            encoding="utf-8",
        )

    def test_updates_interface_and_window(self, tmp_path):
        path = tmp_path / "config.json"
        self._write_stock_config(path)

        changed = sync_tmrl_config(Config(), path)

        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["ENV"]["RTGYM_INTERFACE"] == "TM20LIDAR"
        assert data["ENV"]["WINDOW_WIDTH"] == 958
        assert data["ENV"]["WINDOW_HEIGHT"] == 488
        assert set(changed) == {"RTGYM_INTERFACE", "WINDOW_WIDTH", "WINDOW_HEIGHT"}
        # Unrelated settings are preserved
        assert data["RUN_NAME"] == "SAC_4_imgs_pretrained"
        assert data["ENV"]["IMG_HIST_LEN"] == 4
        assert data["ENV"]["RTGYM_CONFIG"] == {"wait_on_done": True}

    def test_second_sync_is_a_no_op(self, tmp_path):
        path = tmp_path / "config.json"
        self._write_stock_config(path)
        sync_tmrl_config(Config(), path)
        before = path.read_text(encoding="utf-8")

        assert sync_tmrl_config(Config(), path) == {}
        assert path.read_text(encoding="utf-8") == before

    def test_missing_file_is_skipped(self, tmp_path):
        assert sync_tmrl_config(Config(), tmp_path / "missing.json") == {}
