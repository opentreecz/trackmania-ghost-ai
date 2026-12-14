"""Exercise the recorder without a live game or controller."""

from types import SimpleNamespace

import numpy as np
import pytest

from trackmania_ghost_ai import demos
from trackmania_ghost_ai.config import Config


@pytest.mark.parametrize("finished,gas,keep", [(True, 1, True), (True, 0, False), (False, 1, False)])
def test_recording_uses_player_input_and_requires_finish(finished, gas, keep):
    samples = []
    buffer = SimpleNamespace(append_sample=samples.append, stat_train_steps=0, stat_train_return=0)
    action = demos.human_action([0] * 5 + [-0.35, gas, 0])
    env = SimpleNamespace(
        reset=lambda: ("start", {}),
        step=lambda _: ("end", 5, True, False, {"action": action, "finished": finished}),
    )
    assert demos.collect_lap(env, buffer, lambda x: x, lambda *args: args) is keep
    np.testing.assert_allclose(samples[1][0], [gas, 0, -0.35])
    assert samples[0][1] == "start" and samples[1][1] == "end"


def test_trajectory_mismatch_and_duplicate_import(tmp_path, monkeypatch):
    import sys

    class Buffer:
        def __init__(self, maxlen):
            self.memory = []

        def append_sample(self, sample):
            self.memory.append(sample)

        def __len__(self):
            return len(self.memory)

    monkeypatch.setitem(sys.modules, "tmrl.networking", SimpleNamespace(Buffer=Buffer))
    monkeypatch.setattr(demos, "TMRL_DATA_DIR", tmp_path)
    route = tmp_path / "reward" / "reward.pkl"
    route.parent.mkdir()
    route.write_bytes(b"route A")
    cfg = Config()
    b = Buffer(10)
    for i in range(10):
        b.append_sample(([1, 0, i / 10], (np.array([i]), np.ones(19)), i, i == 9, False, {}))
    demos.save_demo(b, cfg, demos.demos_dir(cfg))
    imported = []
    run = SimpleNamespace(memory=SimpleNamespace(append_buffer=imported.append), total_samples=0)
    route.write_bytes(b"route B")
    assert demos.add_demos_to_memory(run, cfg) == 0
    route.write_bytes(b"route A")
    assert demos.add_demos_to_memory(run, cfg) == 9
    assert demos.add_demos_to_memory(run, cfg) == 0
    assert run.total_samples == 9 and len(imported) == 1
    assert imported[0].memory[-1][3] and not imported[0].memory[-2][3]
    np.testing.assert_allclose(imported[0].memory[5][0], [1, 0, 0.5])
