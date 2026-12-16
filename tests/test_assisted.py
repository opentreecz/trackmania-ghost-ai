"""Exercise balanced replay and restart with actual TMRL, without the game."""

import numpy as np
import pytest
import torch
from tmrl.networking import Buffer, load_run_instance

from trackmania_ghost_ai import demos, elite, pipeline, training
from trackmania_ghost_ai.config import Config


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_assisted_resume(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(demos, "TMRL_DATA_DIR", tmp_path)
    monkeypatch.setattr(elite, "TMRL_DATA_DIR", tmp_path)
    (tmp_path / "reward").mkdir()
    (tmp_path / "reward/reward.pkl").write_bytes(b"test map")
    cfg = Config()
    cfg.environment.interface = mode
    cfg.algorithm.pretrained_actor = None
    cfg.algorithm.actor.hidden_sizes = [16, 16]
    cfg.run.device = "cpu"
    cfg.demos.pretrain_steps = 2
    cfg.memory.batch_size = 8
    cfg.memory.capacity = 20
    cfg.memory.mirror_fraction = 0.0  # the steering is checked below
    lap = Buffer()
    online = Buffer()
    for i in range(30):
        obs = (np.array([i], dtype="f"),)
        if mode.endswith("PROGRESS"):
            obs += (np.array([i / 30], dtype="f"),)
        obs += (np.ones(19, dtype="f"),)
        for buf, steer in ((lap, 0.7 if i == 6 else 0), (online, -0.4)):
            buf.append_sample((np.array([1, 0, steer], dtype="f"), obs, np.float32(i / 30),
                               i == 29, False, {"human": i == 6}))
    file = demos.save_demo(lap, cfg, demos.demos_dir(cfg))
    path = str(tmp_path / "run.tcpt")
    actor_path = tmp_path / "latest.tmod"
    training.configure_session(cfg, path, actor_path)
    run = pipeline.build_training_cls(cfg)()
    run.memory.append(online)
    batch = run.memory.sample()
    assert batch[-1] == 4
    np.testing.assert_allclose(batch[1][:, 2], [0.7] * 4 + [-0.4] * 4)
    assert "loss_imitation" in run.agent.train(batch)
    run.total_updates = 1
    run.agent.get_actor()
    training.save_run(run)
    torch.testing.assert_close(torch.load(actor_path, weights_only=True),
                               run.agent.model.actor.state_dict())
    file.unlink()
    restored = training.update_resumed_run(load_run_instance(path), None, cfg)
    assert restored.total_updates == 1 and len(restored.memory.human_pool) == 1
    assert restored.agent.pi_optimizer.state
    restored.agent.train(restored.memory.sample())
    actor = restored.agent.model.actor
    for a, b in zip(restored.agent.get_actor().parameters(), actor.parameters()):
        torch.testing.assert_close(a, b)
    cfg.demos.use_in_training = False
    demos.add_demos_to_memory(restored, cfg)
    assert restored.memory.sample()[-1] == 0  # no examples: AI replay only


def test_takeover_releases_virtual_controls():
    from trackmania_ghost_ai.environment import with_driving_rules

    class Interface:
        def send_control(self, control):
            self.sent = control

        def get_default_action(self):
            return np.zeros(3)

    keys = iter([False, True, False])
    interface = with_driving_rules(Interface, human=False, brake_min_speed=0,
                                   backward_penalty=0, takeover=lambda: next(keys))()
    for expected in (1, 0, 1):
        interface.send_control([1, 0, 0])
        assert interface.sent[0] == expected
