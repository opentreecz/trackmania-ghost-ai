"""Launch assist, crash/wall shaping, elite laps, Q-filter and best-lap saving."""

from __future__ import annotations

import csv
import json
import types

import numpy as np
import pytest
import torch
from tmrl.networking import Buffer, load_run_instance

from trackmania_ghost_ai import demos, elite, pipeline, training
from trackmania_ghost_ai.config import Config
from trackmania_ghost_ai.progress import GhostRolloutWorker, LapRecord
from trackmania_ghost_ai.shaping import Shaping, crash_severity

from .test_environment import FakeLidarInterface, _load_environment_with_fake_tmrl

# ---------------------------------------------------------------------------
# Shaping
# ---------------------------------------------------------------------------


def _obs(speed, lidar=100.0, steer=0.0, brake=0.0, frames=4):
    beams = np.full(19 * frames, lidar, dtype=np.float32)
    action = np.array([1.0, brake, steer], dtype=np.float32)
    return (np.array([speed], dtype=np.float32), beams, np.zeros(3, dtype=np.float32), action)


def test_crash_severity_counts_only_sudden_speed_loss():
    assert crash_severity(30.0, 29.0, 2.5) == 0.0  # normal braking or drag
    assert crash_severity(30.0, 25.0, 2.5) == 2.0
    assert crash_severity(30.0, -5.0, 2.5) == 3.0  # bounce off a wall, capped
    assert crash_severity(30.0, 0.0, 0.0) == 0.0  # disabled
    assert crash_severity(30.0, 26.0, 2.5, braking=True) == 0.0
    assert crash_severity(30.0, 20.0, 2.5, braking=True) == 2.0


def test_shaping_penalises_crashes_walls_and_zig_zag():
    shaping = Shaping(crash_speed_drop=2.5, crash_penalty=2.0, wall_distance=40.0,
                      wall_penalty=0.1, steer_change_penalty=0.01)
    assert shaping.active
    calm = (_obs(30.0), np.zeros(3), np.float32(0.2), _obs(30.0), 0.0, 0.0)
    assert shaping.apply(calm)[2] == pytest.approx(0.2)

    crash = (_obs(30.0), np.zeros(3), np.float32(0.2), _obs(25.0), 0.0, 0.0)
    assert shaping.apply(crash)[2] == pytest.approx(0.2 - 4.0)

    wall = (_obs(30.0), np.zeros(3), np.float32(0.2), _obs(30.0, lidar=10.0), 0.0, 0.0)
    assert shaping.apply(wall)[2] == pytest.approx(0.2 - 0.075)

    zig = (_obs(30.0, steer=-1.0), np.zeros(3), np.float32(0.2), _obs(30.0, steer=1.0), 0.0, 0.0)
    shaped = shaping.apply(zig)
    assert shaped[2] == pytest.approx(0.2 - 0.02)
    assert shaped[2].dtype == np.float32


def test_shaping_uses_only_the_latest_lidar_frame():
    shaping = Shaping(wall_distance=40.0, wall_penalty=0.1)
    obs = _obs(30.0)
    obs[1][:19] = 0.0  # an old frame touched the wall
    assert shaping.penalty(_obs(30.0), obs) == 0.0
    assert not Shaping().active


# ---------------------------------------------------------------------------
# Environment: launch assist, crash and finish info
# ---------------------------------------------------------------------------


def _rules(monkeypatch, **kwargs):
    environment, _ = _load_environment_with_fake_tmrl(monkeypatch)

    class Interface(FakeLidarInterface):
        def reset(self):
            self.grab_lidar_speed_and_data()

        def get_obs_rew_terminated_info(self):
            self.grab_lidar_speed_and_data()  # as TMRL does
            return super().get_obs_rew_terminated_info()

    options = dict(human=False, brake_min_speed=5.0, backward_penalty=0.0, launch_steps=2,
                   crash_speed_drop=2.5)
    options.update(kwargs)
    interface = environment.with_driving_rules(Interface, **options)()
    interface.reset()
    return interface


def _step(interface, speed, control=(0.0, 0.0, 0.0)):
    interface.send_control(np.array(control, dtype=np.float32))
    interface.data[0] = speed
    return interface.get_obs_rew_terminated_info()


def test_launch_assist_gives_full_gas_with_policy_steering(monkeypatch):
    interface = _rules(monkeypatch)
    for _ in range(3):
        interface.send_control(np.array([-1.0, 1.0, 0.5], dtype=np.float32))
    np.testing.assert_allclose(interface.sent[0], [1.0, 0.0, 0.5])
    np.testing.assert_allclose(interface.sent[1], [1.0, 0.0, 0.5])
    np.testing.assert_allclose(interface.sent[2], [-1.0, 0.0, 0.5])  # brake rule: stopped

    interface.reset()
    interface.send_control(np.array([-1.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(interface.sent[3], [1.0, 0.0, 0.0])


def test_crash_and_finish_are_reported(monkeypatch):
    interface = _rules(monkeypatch)
    _, _, terminated, info = _step(interface, 30.0)
    assert info == {} and not terminated
    _, _, terminated, info = _step(interface, 20.0)
    assert info == {"crash": True} and not terminated  # not terminal by default

    interface.data[8] = 1.0
    _, _, _, info = _step(interface, 20.0)
    assert info == {"finished": True}


def test_braking_is_no_crash(monkeypatch):
    interface = _rules(monkeypatch, launch_steps=0)
    _step(interface, 30.0)
    _, _, _, info = _step(interface, 26.0, control=(0.0, 1.0, 0.0))
    assert "crash" not in info


def test_crash_can_end_the_episode_after_the_launch(monkeypatch):
    interface = _rules(monkeypatch, crash_ends_episode=True)
    _step(interface, 30.0)
    _, _, terminated, _ = _step(interface, 10.0)  # still launching
    assert not terminated
    _step(interface, 30.0)
    _, _, terminated, info = _step(interface, 10.0)
    assert terminated and info["crash"]


# ---------------------------------------------------------------------------
# Elite laps
# ---------------------------------------------------------------------------


def _cfg(tmp_path, monkeypatch, mode="TM20LIDAR"):
    monkeypatch.setattr(demos, "TMRL_DATA_DIR", tmp_path)
    monkeypatch.setattr(elite, "TMRL_DATA_DIR", tmp_path)
    (tmp_path / "reward").mkdir(exist_ok=True)
    (tmp_path / "reward/reward.pkl").write_bytes(b"test map")
    cfg = Config()
    cfg.environment.interface = mode
    cfg.algorithm.pretrained_actor = None
    cfg.algorithm.actor.hidden_sizes = [16, 16]
    cfg.run.device = "cpu"
    cfg.demos.pretrain_steps = 2
    cfg.memory.batch_size = 10
    cfg.memory.capacity = 200
    cfg.memory.mirror_fraction = 0.0  # tests check exact steering values
    cfg.elite.max_laps = 2
    cfg.elite.fraction = 0.3
    return cfg


def _episode(steps, finished=True, steer=0.25, mode="TM20LIDAR", buffer=None):
    buffer = buffer if buffer is not None else Buffer()
    for i in range(steps + 1):
        obs = (np.array([float(i)], dtype="f"),)
        if mode.endswith("PROGRESS"):
            obs += (np.array([i / steps], dtype="f"),)
        obs += (np.full(19, 100.0, dtype="f"),)
        last = i == steps
        info = {"finished": True} if last and finished else {}
        buffer.append_sample((np.array([1, 0, steer], dtype="f"), obs, np.float32(0.1),
                              last and finished, last and not finished, info if i else {}))
    return buffer


def test_elite_pool_keeps_the_fastest_finished_laps(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    pool = elite.EliteLaps(cfg)
    collector = elite.EpisodeCollector()
    # Several episodes in one buffer, as the server may join them.
    buffer = _episode(30)
    _episode(20, buffer=buffer)
    _episode(10, finished=False, buffer=buffer)
    _episode(25, buffer=buffer)
    collector.add(buffer.memory, pool)
    assert [pool.steps(name) for name in pool.ranking()] == [20, 25]
    assert pool.best_seconds() == pytest.approx(20 * cfg.environment.rtgym.time_step_duration)
    assert len(pool) == 45  # every step after the reset is an example
    assert collector.pending == []
    saved = sorted(p.name for p in (tmp_path / "elite").glob("elite-*.npz"))
    assert len(saved) == 2  # the slowest lap's file was deleted

    # A new run on the same route starts from them; another route ignores them.
    reloaded = elite.EliteLaps(cfg)
    assert reloaded.load() == 2
    assert sorted(reloaded.steps(n) for n in reloaded.laps) == [20, 25]
    (tmp_path / "reward/reward.pkl").write_bytes(b"other map")
    assert elite.EliteLaps(cfg).load() == 0


def test_episode_collector_joins_episodes_across_buffers(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    pool = elite.EliteLaps(cfg)
    collector = elite.EpisodeCollector()
    samples = _episode(20).memory
    collector.add(list(samples)[:8], pool)
    assert not pool.laps
    collector.add(list(samples)[8:], pool)
    assert [pool.steps(n) for n in pool.laps] == [20]


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_training_replays_and_resumes_elite_laps(tmp_path, monkeypatch, mode):
    cfg = _cfg(tmp_path, monkeypatch, mode)
    path = str(tmp_path / "run.tcpt")
    training.configure_session(cfg, path, tmp_path / "latest.tmod")
    run = pipeline.build_training_cls(cfg)()
    assert run.memory.elite_pool is not None and not run.memory.elite_pool
    run.memory.append(_episode(40, finished=False, steer=-0.4, mode=mode))
    assert run.memory.sample()[-1] == 0  # no examples yet: AI replay only

    run.memory.append(_episode(30, steer=0.6, mode=mode))
    assert len(run.memory.elite_pool) == 30
    batch = run.memory.sample()
    assert batch[-1] == 3  # 30 % of 10 rows are elite examples
    np.testing.assert_allclose(batch[1][:3, 2], [0.6] * 3)
    stats = run.agent.train(batch)
    assert "loss_imitation" in stats and 0 <= stats["imitation_accepted"] <= 1

    run.total_updates = 1
    training.save_run(run)
    restored = training.update_resumed_run(load_run_instance(path), None, cfg)
    assert len(restored.memory.elite_pool) == 30
    assert restored.memory.sample()[-1] == 3

    # A new run on this route starts with the saved lap and imitates it first.
    fresh = pipeline.build_training_cls(cfg)()
    assert len(fresh.memory.elite_pool) == 30


def test_disabled_elite_keeps_plain_batches(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.elite.enabled = False
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    run = pipeline.build_training_cls(cfg)()
    run.memory.append(_episode(30))
    assert run.memory.sample()[-1] == 0
    assert not list(tmp_path.glob("elite/*.npz"))


def test_shaping_is_applied_to_sampled_batches(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.elite.enabled = False
    cfg.reward.crash_penalty = 0.0
    cfg.reward.wall_penalty = 0.0
    cfg.reward.steer_change_penalty = 1.0
    cfg.algorithm.n_step = 1
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    run = pipeline.build_training_cls(cfg)()
    buffer = Buffer()
    for i in range(30):
        steer = 1.0 if i % 2 else -1.0
        buffer.append_sample((np.array([1, 0, steer], dtype="f"),
                              (np.array([20.0], dtype="f"), np.full(19, 100.0, dtype="f")),
                              np.float32(0.1), False, False, {}))
    run.memory.append(buffer)
    rewards = run.memory.sample()[2]
    torch.testing.assert_close(rewards, torch.full_like(rewards, 0.1 - 2.0))


# ---------------------------------------------------------------------------
# Q-filtered imitation
# ---------------------------------------------------------------------------


def test_q_filter_imitates_only_better_examples(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    agent = pipeline.build_training_cls(cfg)().agent
    torch.manual_seed(0)
    obs = (torch.rand(4, 1), torch.rand(4, 76), torch.zeros(4, 3), torch.zeros(4, 3))
    examples = torch.tensor([[1.0, 0.0, 0.5]] * 4)
    before = [p.clone() for p in agent.model.actor.parameters()]
    optimizer = torch.optim.Adam(agent.model.actor.parameters(), lr=0.01)

    # The examples are no better than the actor's own action: nothing is imitated.
    def indifferent(o, a):
        return torch.zeros(len(a))

    monkeypatch.setattr(agent.model.q1, "forward", indifferent)
    monkeypatch.setattr(agent.model.q2, "forward", indifferent)
    assert agent.imitate(obs, examples, optimizer, q_filter=True) == (0.0, 0.0)
    for a, b in zip(before, agent.model.actor.parameters()):
        torch.testing.assert_close(a, b)

    # Critics prefer the examples: they are imitated.
    def prefers_examples(o, a):
        return -(a - examples).abs().sum(1)

    monkeypatch.setattr(agent.model.q1, "forward", prefers_examples)
    monkeypatch.setattr(agent.model.q2, "forward", prefers_examples)
    loss, accepted = agent.imitate(obs, examples, optimizer, q_filter=True)
    assert loss > 0 and accepted == 1.0
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.model.actor.parameters()))


# ---------------------------------------------------------------------------
# Best lap and episode log
# ---------------------------------------------------------------------------


class FakeActor:
    def __init__(self):
        self.saved = []

    def save(self, path):
        self.saved.append(path)
        open(path, "wb").write(b"weights")


def test_lap_record_saves_only_faster_finished_laps(tmp_path):
    record = LapRecord(tmp_path / "stats/run.csv", tmp_path / "weights/run_best.tmod", 0.05,
                       route="map-a")
    actor = FakeActor()
    assert not record.record("train", 300, 50.0, False, 2, actor)
    assert record.record("train", 300, 130.0, True, 1, actor)
    assert not record.record("test", 320, 130.0, True, 0, actor)
    assert record.record("test", 280, 131.0, True, 0, actor)
    assert len(actor.saved) == 2
    assert (tmp_path / "weights/run_best.tmod").read_bytes() == b"weights"
    best = json.loads((tmp_path / "weights/run_best.json").read_text())
    assert best["steps"] == 280 and best["seconds"] == 14.0 and best["route"] == "map-a"
    with (tmp_path / "stats/run.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["finished"] for row in rows] == ["0", "1", "1", "1"]
    assert rows[0]["crashes"] == "2"

    # The record survives restarts, but only on its own route.
    again = LapRecord(record.stats_path, record.best_path, 0.05, route="map-a")
    assert again.best_steps == 280
    other = LapRecord(record.stats_path, record.best_path, 0.05, route="map-b")
    assert other.best_steps is None


def test_lap_record_can_skip_saving(tmp_path):
    record = LapRecord(tmp_path / "s.csv", tmp_path / "b.tmod", 0.05, save_best=False)
    actor = FakeActor()
    assert record.record("test", 100, 1.0, True, 0, actor)
    assert actor.saved == [] and not (tmp_path / "b.json").exists()


def test_worker_reports_finish_and_crashes(monkeypatch, tmp_path):
    from tmrl.networking import RolloutWorker

    results = iter([
        (None, 0.1, False, False, {"crash": True}),
        (None, 0.1, False, False, {}),
        (None, 100.0, True, False, {"finished": True}),
    ])
    monkeypatch.setattr(RolloutWorker, "reset", lambda self, collect_samples: (None, {}))
    monkeypatch.setattr(RolloutWorker, "step", lambda self, *a, **k: next(results))

    def episode(self, max_samples=None):
        self.reset(True)
        for _ in range(3):
            self.step(None, False, True)
        self.buffer = types.SimpleNamespace(stat_train_steps=3, stat_train_return=100.2)

    monkeypatch.setattr(RolloutWorker, "collect_train_episode", episode)
    worker = GhostRolloutWorker.__new__(GhostRolloutWorker)
    worker.actor = FakeActor()
    worker.lap_record = LapRecord(tmp_path / "s.csv", tmp_path / "b.tmod", 0.05)
    worker.collect_train_episode()
    assert worker.episode_finished and worker.episode_crashes == 1
    assert worker.lap_record.best_steps == 3 and worker.actor.saved


def test_evaluation_weights_alias(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "TMRL_DATA_DIR", tmp_path)
    cfg = Config()
    assert pipeline.resolve_evaluation_weights(cfg, "best") == (
        tmp_path / "weights" / f"{cfg.run.name}_best.tmod")
    assert pipeline.resolve_evaluation_weights(cfg, "BEST ").name == f"{cfg.run.name}_best.tmod"


def test_config_rejects_overfull_batches():
    from trackmania_ghost_ai.config import DemosConfig, EliteConfig

    with pytest.raises(ValueError):
        Config(demos=DemosConfig(human_fraction=0.6), elite=EliteConfig(fraction=0.5))
    with pytest.raises(ValueError):
        EliteConfig(max_laps=0)


def test_worker_stores_the_control_the_car_received(monkeypatch):
    from tmrl.networking import RolloutWorker

    from trackmania_ghost_ai.shaping import driven_control

    policy = np.array([-0.5, 0.9, 0.3], dtype=np.float32)
    monkeypatch.setattr(RolloutWorker, "act", lambda self, obs, test=False: policy)
    monkeypatch.setattr(RolloutWorker, "reset", lambda self, collect_samples: (None, {}))
    worker = GhostRolloutWorker.__new__(GhostRolloutWorker)
    worker.launch_steps, worker.brake_min_speed = 2, 5.0
    worker.reset(True)
    stopped, moving = _obs(0.0), _obs(30.0)
    sent = [worker.act(stopped), worker.act(stopped), worker.act(stopped), worker.act(moving)]
    np.testing.assert_allclose(sent, [[1, 0, 0.3], [1, 0, 0.3], [-0.5, 0, 0.3], [-0.5, 0.9, 0.3]])
    assert policy[1] == np.float32(0.9)  # the policy's array is not modified
    # The interface applies the same rules again without changing anything.
    for step, (control, obs) in enumerate(zip(sent, [stopped] * 3 + [moving]), start=1):
        again = driven_control(control, float(obs[0][0]), step, 2, 5.0)
        np.testing.assert_allclose(again, control)
