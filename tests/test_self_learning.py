"""N-step returns, failure penalty, LayerNorm critics and the SAC update."""

from __future__ import annotations

import hashlib
import json
import math
import types
from dataclasses import asdict

import numpy as np
import pytest
import torch
from tmrl.networking import Buffer

from trackmania_ghost_ai import demos, pipeline, training
from trackmania_ghost_ai.config import (
    AlgorithmConfig,
    Config,
    DemosConfig,
    MemoryConfig,
    load_config,
)
from trackmania_ghost_ai.models import MLPQFunction
from trackmania_ghost_ai.shaping import Shaping
from trackmania_ghost_ai.steps import StepArrays, floor_after_ends, mirror_rows

from .test_driving_strategy import _cfg, _episode, _obs

# ---------------------------------------------------------------------------
# Failure penalty
# ---------------------------------------------------------------------------


def test_failure_penalty_charges_episodes_that_end_before_the_finish():
    shaping = Shaping(failure_penalty=5.0)
    assert shaping.active
    stuck = (_obs(0.0), np.zeros(3), np.float32(0.0), _obs(0.0), 1.0, 0.0)
    assert shaping.apply(stuck)[2] == pytest.approx(-5.0)
    finish = (_obs(30.0), np.zeros(3), np.float32(100.1), _obs(30.0), 1.0, 0.0)
    assert shaping.apply(finish)[2] == pytest.approx(100.1)
    time_limit = (_obs(30.0), np.zeros(3), np.float32(0.1), _obs(30.0), 0.0, 1.0)
    assert shaping.apply(time_limit)[2] == pytest.approx(0.1)
    driving = (_obs(30.0), np.zeros(3), np.float32(0.1), _obs(30.0), 0.0, 0.0)
    assert shaping.apply(driving)[2] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# N-step rows
# ---------------------------------------------------------------------------


def _steps(rewards, terminated=(), truncated=()):
    n = len(rewards)
    flags = np.zeros(n, dtype=bool)
    term, trunc = flags.copy(), flags.copy()
    term[list(terminated)] = True
    trunc[list(truncated)] = True
    return StepArrays(
        features=np.arange(n, dtype="f")[:, None], lidar=np.full((n, 19), 100.0, "f"),
        actions=np.zeros((n, 3), "f"), rewards=np.array(rewards, "f"),
        terminated=term, truncated=trunc, floor=floor_after_ends(term | trunc),
        frames=2, history=2)


def test_n_step_rows_discount_and_stop_at_the_episode_end():
    steps = _steps([0, 1, 2, 4, 8, 16, 99], terminated=[5])
    o, a, ret, o2, term, trunc, discount = steps.n_step_rows(np.array([1, 4, 5]), 3, 0.5)
    np.testing.assert_allclose(ret, [1 + 0.5 * 2 + 0.25 * 4, 8 + 0.5 * 16, 16])
    np.testing.assert_allclose(discount, [0.125, 0.25, 0.5])
    np.testing.assert_array_equal(term, [0, 1, 1])
    np.testing.assert_array_equal(o[0][:, 0], [0, 3, 4])  # observation before the first step
    np.testing.assert_array_equal(o2[0][:, 0], [3, 5, 5])  # after the last one used
    _, _, ret, *_ = steps.n_step_rows(np.array([1]), 3, 0.5, last_step=2)
    np.testing.assert_allclose(ret, [1 + 0.5 * 2])
    _, _, ret, *_ = steps.n_step_rows(np.array([1]), 3, 0.5, single=np.array([True]))
    np.testing.assert_allclose(ret, [1])


def test_n_step_rows_shape_every_step():
    steps = _steps([0, 1, 1], terminated=[2])
    _, _, ret, *_ = steps.n_step_rows(np.array([1]), 3, 0.5, Shaping(failure_penalty=3.0))
    np.testing.assert_allclose(ret, [1.0 + 0.5 * (1.0 - 3.0)])


def test_histories_start_at_the_episode():
    steps = _steps([0] * 6, truncated=[2])
    o, *_ = steps.n_step_rows(np.array([1, 4]), 1, 0.5)
    np.testing.assert_array_equal(o[0][:, 0], [0, 3])
    obs = steps.observations(np.array([3, 4]))
    assert obs[1].shape == (2, 38)
    # Observation 3 is the reset after the end at step 2: its history repeats it.
    np.testing.assert_array_equal(steps.observations(np.array([3]))[0], [[3]])
    assert steps.floor.tolist() == [0, 0, 0, 3, 3, 3]


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_online_rows_never_cross_episodes(tmp_path, monkeypatch, mode):
    cfg = _cfg(tmp_path, monkeypatch, mode)
    cfg.elite.enabled = False
    cfg.algorithm.n_step = 3
    cfg.reward = type(cfg.reward)(crash_penalty=0.0, wall_penalty=0.0,
                                  steer_change_penalty=0.0, failure_penalty=0.0)
    cfg.memory.batch_size = 256
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    run = pipeline.build_training_cls(cfg)()
    gamma = run.memory.gamma
    # Speeds count the steps of each episode, rewards are speed / 100.
    buffer = Buffer()
    for steps, finished in ((12, False), (9, True), (15, False)):
        for i in range(steps + 1):
            obs = (np.array([float(i)], dtype="f"),)
            if mode.endswith("PROGRESS"):
                obs += (np.array([0.0], dtype="f"),)
            obs += (np.full(19, 100.0, dtype="f"),)
            last = i == steps
            buffer.append_sample((np.array([1, 0, 0], dtype="f"), obs, np.float32(i / 100),
                                  last and finished, last and not finished, {}))
    run.memory.append(buffer)

    o, _, r, o2, d, t, discount, expert = run.memory.sample()
    assert expert == 0
    lengths = set()
    for start, end, ret, disc, term, trunc in zip(o[0][:, 0], o2[0][:, 0], r, discount, d, t):
        steps = round(math.log(float(disc)) / math.log(gamma))
        lengths.add(steps)
        assert 1 <= steps <= 3
        assert float(end) == float(start) + steps  # one episode, consecutive steps
        expected = sum(gamma ** k * (float(start) + k + 1) / 100 for k in range(steps))
        assert float(ret) == pytest.approx(expected, rel=1e-5)
        if steps < 3:
            assert term or trunc or float(end) >= 13  # cut short only by an end
    assert 3 in lengths


def _assert_same(got, want):
    if isinstance(want, tuple):
        assert len(got) == len(want)
        for x, y in zip(got, want):
            _assert_same(x, y)
    else:
        np.testing.assert_allclose(np.asarray(got, dtype="f"), np.asarray(want, dtype="f"),
                                   rtol=1e-6)


def _row(rows, i):
    return tuple(tuple(x[i] for x in f) if isinstance(f, tuple) else f[i] for f in rows)


def _random_buffer(rng, mode, episodes):
    buffer = Buffer()
    for steps in episodes:
        for i in range(steps + 1):
            obs = (np.array([rng.random() * 300], dtype="f"),)
            if mode.endswith("PROGRESS"):
                obs += (np.array([rng.random()], dtype="f"),)
            obs += (rng.random(19).astype("f") * 300,)
            last = i == steps
            buffer.append_sample((rng.random(3).astype("f") * 2 - 1, obs,
                                  np.float32(rng.random()), last and steps % 2 == 0,
                                  last and steps % 2 == 1, {}))
    return buffer


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_online_rows_match_tmrl_transitions(tmp_path, monkeypatch, mode):
    cfg = _cfg(tmp_path, monkeypatch, mode)
    cfg.elite.enabled = False
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    memory = pipeline.build_training_cls(cfg)().memory
    rng = np.random.default_rng(0)
    # Short episodes: histories cross resets.
    memory.append(_random_buffer(rng, mode, (2, 7, 3, 1, 9, 4, 6)))
    ends, m, gamma = memory.data[4], memory.min_samples, memory.gamma
    items = np.arange(len(memory))
    crossing = np.array([ends[i + m - 1] for i in items])
    for n in (1, 2, 3, 5):
        rows = memory.online_rows_at(items, n)
        for i in items[~crossing]:
            got = _row(rows, i)
            chain = []
            for k in range(n):
                if i + k >= len(memory):
                    break
                chain.append(memory[i + k])
                if chain[-1][4] or chain[-1][5]:
                    break
            _assert_same(got[0], chain[0][0])
            _assert_same(got[1], chain[0][1])
            assert float(got[2]) == pytest.approx(
                sum(gamma ** k * float(t[2]) for k, t in enumerate(chain)), rel=1e-5)
            _assert_same(got[3:6], chain[-1][3:6])
            assert float(got[6]) == pytest.approx(gamma ** len(chain))
    # An index after an episode's end moves to a neighbour, as in TMRL.
    rows = memory.online_rows_at(items[crossing], 1)
    for j, i in enumerate(items[crossing]):
        got = _row(rows, j)
        options = [memory[k] for k in (i - 1, i + 1) if 0 <= k < len(memory)]
        assert any(np.array_equal(got[0][0], o[0][0]) and np.array_equal(got[0][-2], o[0][-2])
                   and np.array_equal(got[1], o[1]) for o in options)


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_online_arrays_follow_appends_and_eviction(tmp_path, monkeypatch, mode):
    import pickle

    cfg = _cfg(tmp_path, monkeypatch, mode)
    cfg.elite.enabled = False
    cfg.memory.capacity = 60
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    memory = pipeline.build_training_cls(cfg)().memory
    rng = np.random.default_rng(1)
    for episodes in ((5, 8), (3, 11, 2), (20,), (4, 6, 7, 9, 3)):
        memory.append(_random_buffer(rng, mode, episodes))
        incremental = memory.step_arrays()
        fresh = pickle.loads(pickle.dumps(memory))  # the arrays are not saved: rebuilt
        assert getattr(fresh, "_steps", None) is None
        rebuilt = fresh.step_arrays()
        for name in ("features", "lidar", "actions", "rewards", "terminated", "truncated",
                     "floor"):
            np.testing.assert_array_equal(getattr(incremental, name), getattr(rebuilt, name))
        assert len(incremental) == len(memory.data[0])
        items = np.arange(len(memory))
        ok = ~np.array([memory.data[4][i + memory.min_samples - 1] for i in items])
        rows = memory.online_rows_at(items[ok], 1)
        _assert_same(rows[1], np.stack([memory[i][1] for i in items[ok]]))


def test_part_of_the_online_rows_are_recent(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.elite.enabled = False
    cfg.memory.capacity = 2000
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    memory = pipeline.build_training_cls(cfg)().memory
    memory.append(_random_buffer(np.random.default_rng(2), "TM20LIDAR", (400, 300, 299)))
    assert len(memory) > 900
    memory.recent_fraction, memory.recent_steps = 0.5, 100
    seen = []
    monkeypatch.setattr(memory, "online_rows_at", lambda items, n, shaping=None: seen.append(items))
    np.random.seed(0)
    memory.online_rows(4000, 1)
    newest = (seen[0] >= len(memory) - 100).mean()
    assert 0.5 < newest < 0.6  # half on purpose, plus the uniform rows that land there
    memory.recent_fraction = 0.0
    memory.online_rows(4000, 1)
    assert (seen[1] >= len(memory) - 100).mean() < 0.15


def test_mirrored_rows_reverse_the_lidar_and_steering():
    rng = np.random.default_rng(3)
    obs = (rng.random((3, 1)), rng.random((3, 38)), rng.random((3, 3)), rng.random((3, 3)))
    batch = (obs, rng.random((3, 3)), rng.random(3), tuple(x + 1 for x in obs),
             np.zeros(3), np.zeros(3), np.ones(3))
    rows = np.array([True, False, True])
    out = mirror_rows(batch, rows, history=2)
    np.testing.assert_array_equal(out[0][1][0, :19], obs[1][0, 18::-1])
    np.testing.assert_array_equal(out[0][1][0, 19:], obs[1][0, :18:-1])  # each frame on its own
    np.testing.assert_array_equal(out[0][1][1], obs[1][1])
    np.testing.assert_array_equal(out[1][:, 2], batch[1][:, 2] * [-1, 1, -1])
    np.testing.assert_array_equal(out[1][:, :2], batch[1][:, :2])
    for j in (2, 3):
        np.testing.assert_array_equal(out[3][j][:, 2], batch[3][j][:, 2] * [-1, 1, -1])
    np.testing.assert_array_equal(out[0][0], obs[0])
    twice = mirror_rows(out, rows, history=2)
    _assert_same(twice, batch)
    np.testing.assert_array_equal(obs[1][0, :19], batch[0][1][0, :19])  # input untouched


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_sampled_batches_are_mirrored_in_lidar_mode(tmp_path, monkeypatch, mode):
    cfg = _cfg(tmp_path, monkeypatch, mode)
    cfg.elite.enabled = False
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    memory = pipeline.build_training_cls(cfg)().memory
    memory.append(_random_buffer(np.random.default_rng(4), mode, (30, 40)))
    memory.mirror_fraction = 0.0
    np.random.seed(5)
    plain = memory.sample()
    memory.mirror_fraction = 1.0
    np.random.seed(5)
    mirrored = memory.sample()
    sign = -1 if mode == "TM20LIDAR" else 1
    torch.testing.assert_close(mirrored[1][:, 2], sign * plain[1][:, 2])
    torch.testing.assert_close(mirrored[2], plain[2])  # same rewards


def test_the_human_share_shrinks_as_the_ai_drives(tmp_path, monkeypatch, caplog):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.elite.enabled = False
    cfg.memory.capacity = 2000
    cfg.demos.human_fraction, cfg.demos.human_fraction_final = 0.5, 0.1
    cfg.demos.human_decay_steps = 200
    lap = _random_buffer(np.random.default_rng(6), "TM20LIDAR", (40,))
    demos.save_demo(lap, cfg, demos.demos_dir(cfg))
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    with caplog.at_level("INFO", logger=demos.__name__):
        memory = pipeline.build_training_cls(cfg)().memory
    assert "5 human + 5 AI per batch" in caplog.text and "(0 driven so far)" in caplog.text
    assert memory.human_count == 5 and memory.current_human_count() == 5
    memory.append(_random_buffer(np.random.default_rng(7), "TM20LIDAR", (49, 49)))
    assert memory.driven_steps() == 100 and memory.current_human_count() == 3
    assert memory.sample()[-1] == 3
    caplog.clear()
    with caplog.at_level("INFO", logger=demos.__name__):
        demos.add_demos_to_memory(types.SimpleNamespace(memory=memory), cfg)  # as on resume
    assert "3 human + 7 AI per batch" in caplog.text and "(100 driven so far)" in caplog.text
    memory.append(_random_buffer(np.random.default_rng(8), "TM20LIDAR", (149,)))
    assert memory.current_human_count() == 1 and memory.sample()[-1] == 1
    memory.human_decay = None  # checkpoints from before the decay keep their share
    assert memory.current_human_count() == 5


def test_pool_rows_match_lap_transitions(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.algorithm.n_step = 3
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    run = pipeline.build_training_cls(cfg)()
    pool = run.memory.elite_pool
    run.memory.append(_episode(12))
    run.memory.append(_episode(9))
    assert len(pool.laps) == 2
    steps, rows = pool.step_arrays()
    gamma = 0.9
    for n in (1, 3):
        got_rows = steps.n_step_rows(rows, n, gamma)
        for j, (name, i) in enumerate(pool.indices):
            length = len(pool.laps[name][0])
            chain = [pool.transition(name, t) for t in range(i, min(i + n, length))]
            got = _row(got_rows, j)
            _assert_same(got[0], chain[0][0])
            _assert_same(got[1], chain[0][1])
            assert float(got[2]) == pytest.approx(
                sum(gamma ** k * float(t[2]) for k, t in enumerate(chain)), rel=1e-5)
            _assert_same(got[3:6], chain[-1][3:6])
    pool.evict(pool.ranking()[-1])  # changes rebuild the joined arrays
    assert len(pool.step_arrays()[1]) == len(pool)


def test_pool_rows_use_n_steps_within_the_lap(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.algorithm.n_step = 4
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    run = pipeline.build_training_cls(cfg)()
    run.memory.append(_episode(30))
    pool = run.memory.elite_pool
    assert len(pool) == 30
    steps, rows = pool.step_arrays()
    discount = steps.n_step_rows(rows[[0, -1]], 4, 0.5)[6]
    np.testing.assert_allclose(discount, [0.5 ** 4, 0.5])  # the finish ends the last row
    batch = run.memory.sample()
    expert = batch[-1]
    assert expert == 3 and len(batch) == 8
    assert run.agent.train(batch)["loss_critic"] >= 0


# ---------------------------------------------------------------------------
# Agent and models
# ---------------------------------------------------------------------------


def _agent(tmp_path, monkeypatch, **algorithm):
    cfg = _cfg(tmp_path, monkeypatch)
    for key, value in algorithm.items():
        setattr(cfg.algorithm, key, value)
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    return pipeline.build_training_cls(cfg)()


def _batch(n=8, expert=0, discount=0.9):
    torch.manual_seed(1)
    obs = (torch.rand(n, 1), torch.rand(n, 76), torch.zeros(n, 3), torch.zeros(n, 3))
    obs2 = tuple(x + 0.1 for x in obs)
    return (obs, torch.rand(n, 3) * 2 - 1, torch.rand(n), obs2, torch.zeros(n), torch.zeros(n),
            torch.full((n,), discount), expert)


def test_critics_use_their_own_settings_and_layer_norm(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.algorithm.critic.hidden_sizes = [32, 24]
    cfg.algorithm.critic.layer_norm = True
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    model = pipeline.build_training_cls(cfg)().agent.model
    linear = [m.out_features for m in model.q1.q if isinstance(m, torch.nn.Linear)]
    assert linear == [32, 24, 1]
    assert sum(isinstance(m, torch.nn.LayerNorm) for m in model.q2.q) == 2
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.actor.modules())
    # The actor keeps the layout of TMRL's pretrained LIDAR driver.
    assert [k for k in model.actor.state_dict()] == [
        "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
        "mu_layer.weight", "mu_layer.bias", "log_std_layer.weight", "log_std_layer.bias"]


@pytest.mark.parametrize("mode", ["TM20LIDAR", "TM20LIDARPROGRESS"])
def test_critics_scale_speed_and_lidar_only(tmp_path, monkeypatch, mode):
    cfg = _cfg(tmp_path, monkeypatch, mode)
    training.configure_session(cfg, str(tmp_path / "run.tcpt"))
    model = pipeline.build_training_cls(cfg)().agent.model
    scale = model.q1.obs_scale
    progress = mode.endswith("PROGRESS")
    expected = [0.01] + [1.0] * progress + [0.01] * 76 + [1.0] * 6
    torch.testing.assert_close(scale, torch.tensor(expected))
    assert "obs_scale" not in model.q1.state_dict()  # weights keep their layout

    # A critic pickled before the option existed keeps seeing raw inputs.
    old = MLPQFunction.__new__(MLPQFunction)
    torch.nn.Module.__init__(old)
    old.q = model.q2.q
    assert not old.scale_inputs
    obs = (torch.full((2, 1), 100.0), *([torch.zeros(2, 1)] if progress else []),
           torch.full((2, 76), 100.0), torch.zeros(2, 3), torch.zeros(2, 3))
    act = torch.zeros(2, 3)
    raw = model.q2.q(torch.cat([torch.cat([o.flatten(1) for o in obs], 1), act], 1))
    torch.testing.assert_close(old(obs, act), raw.squeeze(-1))
    assert not torch.allclose(model.q2(obs, act), old(obs, act))


def test_frozen_actor_skips_its_update(tmp_path, monkeypatch):
    run = _agent(tmp_path, monkeypatch)
    agent = run.agent
    agent.actor_frozen_steps = 1
    actor = [p.clone() for p in agent.model.actor.parameters()]
    critic = [p.clone() for p in agent.model.q1.parameters()]
    stats = agent.train(_batch())
    assert "loss_actor" not in stats and agent.actor_frozen_steps == 0
    assert not agent.pi_optimizer.state  # no stale moments from the warm-up
    for a, b in zip(actor, agent.model.actor.parameters()):
        torch.testing.assert_close(a, b)
    assert any(not torch.equal(a, b) for a, b in zip(critic, agent.model.q1.parameters()))

    stats = agent.train(_batch())
    assert "loss_actor" in stats and "entropy" in stats
    assert any(not torch.equal(a, b) for a, b in zip(actor, agent.model.actor.parameters()))


def test_gradients_are_clipped(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch).agent
    agent.grad_clip = 1e-3
    stats = agent.train(_batch())
    assert stats["grad_norm_critic"] > 1e-3 and "grad_norm_actor" in stats
    norm = torch.nn.utils.clip_grad_norm_(
        [p for q in (agent.model.q1, agent.model.q2) for p in q.parameters()], float("inf"))
    assert float(norm) <= 1e-3 * 1.01  # the step used the clipped gradients
    agent.grad_clip = 0.0
    assert agent.train(_batch())["grad_norm_critic"] > 0  # still reported, not clipped


def test_non_finite_rows_and_updates_are_skipped(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch).agent
    obs, a, r, *rest = _batch(expert=3)
    obs = (obs[0], obs[1].clone(), *obs[2:])
    obs[1][0, 0] = float("inf")  # a broken observation in an expert row
    r = r.clone()
    r[5] = float("nan")  # and a broken reward in an AI row
    stats = agent.train((obs, a, r, *rest))
    assert stats["dropped_rows"] == 2 and "loss_critic" in stats
    assert agent.skipped_updates == 1
    assert all(torch.isfinite(p).all() for p in agent.model.parameters())

    # A loss that is not finite (diverged critics) skips the step.
    before = [p.clone() for p in agent.model.q1.parameters()]
    monkeypatch.setattr(agent.model.q1, "forward", lambda o, a: torch.full((len(a),), float("inf")))
    stats = agent.train(_batch())
    assert agent.skipped_updates >= 2 and "grad_norm_critic" not in stats
    monkeypatch.undo()
    for x, y in zip(before, agent.model.q1.parameters()):
        torch.testing.assert_close(x, y)


def test_discount_comes_from_the_batch(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch).agent
    agent.actor_frozen_steps = 10
    seen = {}

    def spy(o, a):
        seen.setdefault("calls", 0)
        seen["calls"] += 1
        return torch.ones(len(a))

    monkeypatch.setattr(agent.model_target.q1, "forward", spy)
    monkeypatch.setattr(agent.model_target.q2, "forward", spy)
    batch = _batch(discount=0.0)
    stats = agent.train(batch)
    assert stats["backup_mean"] == pytest.approx(batch[2].mean().item())  # no bootstrap
    stats = agent.train(_batch(discount=0.5))
    assert stats["backup_mean"] > batch[2].mean().item()
    # TMRL's own six-tensor batches still train with the agent's gamma.
    assert "loss_critic" in agent.train(_batch()[:6])


def test_imitation_joins_the_actor_loss_and_learned_entropy(tmp_path, monkeypatch):
    run = _agent(tmp_path, monkeypatch, learn_entropy_coef=True)
    agent = run.agent
    agent.imitation_weight, agent.imitation_q_filter = 0.5, False
    alpha = agent.log_alpha.detach().clone()
    stats = agent.train(_batch(expert=3))
    assert stats["imitation_accepted"] == 1.0 and stats["loss_imitation"] > 0
    assert not torch.equal(alpha, agent.log_alpha.detach())


def test_live_settings_do_not_change_the_fingerprint():
    a, b = Config(), Config()
    b.algorithm.n_step, b.algorithm.grad_clip = 7, 0.0
    b.memory.recent_fraction, b.memory.recent_steps = 0.9, 5
    b.memory.mirror_fraction = 0.0
    assert training.settings_fingerprint(a) == training.settings_fingerprint(b)
    b.algorithm.critic.layer_norm = not a.algorithm.critic.layer_norm
    assert training.settings_fingerprint(a) != training.settings_fingerprint(b)
    # Runs from before these options existed (both off) keep their fingerprint.
    a.algorithm.critic.layer_norm = a.algorithm.critic.scale_inputs = False
    legacy = asdict(a.algorithm)
    del legacy["n_step"], legacy["grad_clip"]
    for network in ("actor", "critic", "entropy"):
        del legacy[network]["layer_norm"], legacy[network]["scale_inputs"]
    memory = {"capacity": a.memory.capacity, "batch_size": a.memory.batch_size}
    settings = {"algorithm": legacy, "memory": memory, "training": asdict(a.training)}
    digest = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    assert training.settings_fingerprint(a) == digest


def test_config_defaults_and_validation():
    cfg = load_config()
    assert cfg.algorithm.n_step == 3 and cfg.algorithm.critic.layer_norm
    assert cfg.algorithm.critic.scale_inputs and not cfg.algorithm.actor.scale_inputs
    assert not cfg.algorithm.actor.layer_norm
    assert cfg.reward.failure_penalty == 5.0 and cfg.demos.pretrain_lr == 0.0001
    assert cfg.algorithm.grad_clip == 10.0
    assert cfg.memory.recent_fraction == 0.25 and cfg.memory.recent_steps == 100_000
    assert cfg.memory.mirror_fraction == 0.25
    with pytest.raises(ValueError):
        MemoryConfig(mirror_fraction=-0.1)
    assert cfg.demos.human_fraction_final == 0.1 and cfg.demos.human_decay_steps == 200_000
    with pytest.raises(ValueError):
        DemosConfig(human_fraction_final=1.0)
    with pytest.raises(ValueError):
        MemoryConfig(recent_fraction=1.5)
    with pytest.raises(ValueError):
        AlgorithmConfig(grad_clip=-1.0)
    with pytest.raises(ValueError):
        AlgorithmConfig(n_step=0)
    with pytest.raises(ValueError):
        DemosConfig(pretrain_lr=0.0)


def test_episode_limit_warns_when_the_finish_needs_racing_speed(tmp_path, caplog):
    import pickle

    from trackmania_ghost_ai.environment import check_episode_limit

    cfg = Config()
    route = tmp_path / "reward.pkl"
    points = np.zeros((3001, 3))
    points[:, 0] = np.arange(3001) * 1.0  # 3 km
    route.write_bytes(pickle.dumps(points))
    cfg.environment.rtgym.ep_max_length = 2000  # 100 s: 108 km/h needed
    assert check_episode_limit(cfg, route) == pytest.approx(108.0)
    assert "at least 2160" in caplog.text
    caplog.clear()
    cfg.environment.rtgym.ep_max_length = 3000
    assert check_episode_limit(cfg, route) == pytest.approx(72.0)
    assert not caplog.text
    assert check_episode_limit(cfg, tmp_path / "missing.pkl") is None
