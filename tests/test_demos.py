"""Exercise the recorder without a live game or controller."""

from types import SimpleNamespace

import numpy as np
import pytest

from trackmania_ghost_ai import demos
from trackmania_ghost_ai.config import Config


@pytest.mark.parametrize("finished,gas,keep",
                         [(True, 1, True), (True, 0, False), (False, 1, False)])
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
    monkeypatch.setattr(demos, "TMRL_DATA_DIR", tmp_path)
    route = tmp_path / "reward" / "reward.pkl"
    route.parent.mkdir()
    route.write_bytes(b"route A")
    cfg = Config()
    b = SimpleNamespace(memory=[])
    for i in range(10):
        b.memory.append(([1, 0, i / 10], (np.array([i]), np.ones(19)), i, i == 9, False, {}))
    demos.save_demo(b, cfg, demos.demos_dir(cfg))
    memory = SimpleNamespace(batch_size=256, driven_steps=lambda: 0,
                             current_human_count=lambda: memory.human_count)
    run = SimpleNamespace(memory=memory, total_samples=0)
    route.write_bytes(b"route B")
    assert demos.add_demos_to_memory(run, cfg) == 0
    route.write_bytes(b"route A")
    assert demos.add_demos_to_memory(run, cfg) == 9
    assert demos.add_demos_to_memory(run, cfg) == 0
    assert run.total_samples == 0 and run.memory.human_count == 128
    pool = run.memory.human_pool
    assert len(pool) == 9 and pool[-1][4] and not pool[-2][4]
    np.testing.assert_allclose(pool[4][1], [1, 0, 0.5])
