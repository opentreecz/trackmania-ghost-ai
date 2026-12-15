"""Orchestrator: builds and runs the tmrl training pipeline.

Ties together environment, memory, agent, and networking into the full
Server / Trainer / RolloutWorker pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from functools import partial as _partial
from pathlib import Path

import torch
from tmrl.custom.custom_memories import (
    get_local_buffer_sample_lidar,
    get_local_buffer_sample_lidar_progress,
)
from tmrl.custom.tm.tm_preprocessors import (
    obs_preprocessor_tm_lidar_act_in_obs,
    obs_preprocessor_tm_lidar_progress_act_in_obs,
)
from tmrl.networking import RolloutWorker, Server, Trainer

from trackmania_ghost_ai.agent import make_training_agent_cls
from trackmania_ghost_ai.config import (
    TMRL_DATA_DIR,
    Config,
    resolve_weights_path,
    tmrl_interface_name,
)
from trackmania_ghost_ai.demos import demos_dir, save_demo
from trackmania_ghost_ai.environment import make_env_cls
from trackmania_ghost_ai.memory import make_memory_cls
from trackmania_ghost_ai.models import SquashedGaussianMLPActor
from trackmania_ghost_ai.progress import GhostRolloutWorker, LapRecord
from trackmania_ghost_ai.training import (
    GhostTrainingOffline,
    configure_session,
    make_run_factory,
    run_trainer,
    save_checkpoint,
    update_resumed_run,
)

logger = logging.getLogger(__name__)


def _worker_model_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "weights" / f"{cfg.run.name}.tmod"


def _trainer_model_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "weights" / f"{cfg.run.name}_t.tmod"


def _best_model_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "weights" / f"{cfg.run.name}_best.tmod"


def _episode_log_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "stats" / f"{cfg.run.name}_episodes.csv"


def _route_id() -> str | None:
    """Identify the reward route, so a best lap is only compared on its own route."""
    try:
        return hashlib.sha256((TMRL_DATA_DIR / "reward" / "reward.pkl").read_bytes()).hexdigest()
    except OSError:
        return None


def _worker_model_history_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "weights" / f"{cfg.run.name}_"


def _trainer_checkpoint_path(cfg: Config) -> Path:
    return TMRL_DATA_DIR / "checkpoints" / f"{cfg.run.name}_t.tcpt"


def _is_lidar_progress(cfg: Config) -> bool:
    return tmrl_interface_name(cfg.environment.interface) == "TM20LIDARPROGRESS"


def _sample_compressor(cfg: Config):
    if _is_lidar_progress(cfg):
        return get_local_buffer_sample_lidar_progress
    return get_local_buffer_sample_lidar


def _obs_preprocessor(cfg: Config):
    """Flatten the LIDAR history, as TMRL's replay memory and compressor expect."""
    if _is_lidar_progress(cfg):
        return obs_preprocessor_tm_lidar_progress_act_in_obs
    return obs_preprocessor_tm_lidar_act_in_obs


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def resolve_device(device: str | None) -> str:
    """Pick training device: explicit string, or auto-detect."""
    if device:
        return device
    if torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "cpu"
    logger.info("Auto-selected device: %s", dev)
    return dev


# ---------------------------------------------------------------------------
# Component factories
# ---------------------------------------------------------------------------


def build_server(cfg: Config) -> Server:
    """Create the relay server."""
    return Server(
        security=cfg.networking.security,
        password=cfg.networking.password,
        port=cfg.networking.server_port,
    )


def build_worker(cfg: Config, *, standalone: bool = False, weights: Path | None = None,
                 takeover=None, save_best: bool = True) -> RolloutWorker:
    """Create a rollout worker (data collector).

    ``standalone=True``: no server connection (evaluation).
    ``save_best``: save the driver of each new best lap (training workers).
    """
    env_cls = make_env_cls(cfg, takeover=takeover)
    model_path = weights or _worker_model_path(cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    actor_cls = _partial(
        SquashedGaussianMLPActor,
        hidden_sizes=tuple(cfg.algorithm.actor.hidden_sizes),
        activation=getattr(torch.nn, cfg.algorithm.actor.activation),
    )

    lap_record = LapRecord(
        _episode_log_path(cfg),
        _best_model_path(cfg),
        cfg.environment.rtgym.time_step_duration,
        route=_route_id(),
        save_best=save_best,
    )
    worker = GhostRolloutWorker(
        lap_record=lap_record,
        launch_steps=cfg.environment.launch_steps,
        brake_min_speed=cfg.environment.brake_min_speed,
        env_cls=env_cls,
        actor_module_cls=actor_cls,
        sample_compressor=_sample_compressor(cfg),
        obs_preprocessor=_obs_preprocessor(cfg),
        device="cpu",
        model_path=str(model_path),
        model_path_history=str(_worker_model_history_path(cfg)),
        standalone=standalone,
        server_ip=cfg.networking.server_ip,
        server_port=cfg.networking.server_port,
        password=cfg.networking.password,
    )
    if not standalone and not model_path.exists() and cfg.algorithm.pretrained_actor:
        from trackmania_ghost_ai.training import compatible_weights

        path = resolve_weights_path(cfg.algorithm.pretrained_actor)
        state = compatible_weights(worker.actor, path)
        if state is not None:
            worker.actor.load_state_dict(state)
    return worker


def _trainer_env(cfg):
    # Store only the config in checkpoints, not the dynamically generated interface.
    return make_env_cls(cfg)()


def build_training_cls(cfg: Config):
    """Create the factory TMRL's ``Trainer`` calls to start a new run."""
    env_cls = _partial(_trainer_env, cfg)
    memory_cls = make_memory_cls(cfg)
    training_agent_cls = make_training_agent_cls(cfg)
    device = resolve_device(cfg.run.device)

    training_cls = _partial(
        GhostTrainingOffline,
        env_cls=env_cls,
        memory_cls=memory_cls,
        training_agent_cls=training_agent_cls,
        epochs=cfg.training.epochs,
        rounds=cfg.training.rounds,
        steps=cfg.training.steps,
        update_model_interval=cfg.training.update_model_interval,
        update_buffer_interval=cfg.training.update_buffer_interval,
        max_training_steps_per_env_step=cfg.training.max_training_steps_per_env_step,
        start_training=cfg.training.start_training,
        device=device,
    )
    return make_run_factory(training_cls, cfg)


def build_trainer(cfg: Config) -> Trainer:
    """Create the trainer (connects training loop to server)."""
    training_cls = build_training_cls(cfg)
    model_path = _trainer_model_path(cfg)
    checkpoint_path = _trainer_checkpoint_path(cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    configure_session(cfg, checkpoint_path, model_path)
    return Trainer(
        training_cls=training_cls,
        server_ip=cfg.networking.server_ip,
        server_port=cfg.networking.server_port,
        password=cfg.networking.password,
        model_path=str(model_path),
        checkpoint_path=str(checkpoint_path),
        dump_run_instance_fn=save_checkpoint,
        updater_fn=_partial(update_resumed_run, cfg=cfg),
    )


# ---------------------------------------------------------------------------
# Local all-in-one runner
# ---------------------------------------------------------------------------


def run_local(cfg: Config) -> None:
    """Run server, worker, and trainer all in one process (threads).

    Useful for development / single-machine training.
    """
    logger.info("Starting local training pipeline (all-in-one) ...")

    server = build_server(cfg)
    logger.debug("Server initialized: %s", type(server).__name__)
    # TMRL 0.7.x starts the relay server during Server construction.
    # Keep ``server`` referenced in this scope and give the relay time to bind.
    time.sleep(1.0)

    worker = build_worker(cfg)
    trainer = build_trainer(cfg)

    # Start worker in background
    worker_thread = threading.Thread(
        target=worker.run,
        kwargs={"test_episode_interval": 10},
        daemon=True,
    )
    worker_thread.start()
    time.sleep(0.5)

    # Trainer runs in the main thread
    logger.info("Trainer starting (main thread) ...")
    run_trainer(trainer)


# ---------------------------------------------------------------------------
# Recording your driving and evaluating
# ---------------------------------------------------------------------------


def record_demos(cfg: Config, assisted: bool = False) -> None:
    """Let the player drive and save every episode as a demo for training.

    Episodes end like the AI's: at the finish line, after a few seconds
    without progress, or at the time limit.  The race then restarts itself.
    """
    directory = demos_dir(cfg)
    from tmrl.networking import Buffer

    from trackmania_ghost_ai.demos import collect_lap

    compress = _sample_compressor(cfg)
    preprocess = _obs_preprocessor(cfg)
    actor = None
    if assisted:
        import ctypes

        key_state = ctypes.windll.user32.GetAsyncKeyState
        paths = [_trainer_model_path(cfg), _worker_model_path(cfg)]
        if cfg.algorithm.pretrained_actor:
            paths.append(resolve_weights_path(cfg.algorithm.pretrained_actor))
        weights = next((p for p in paths if p.is_file()), None)
        if weights is None:
            raise FileNotFoundError("Train a driver or configure pretrained_actor before Assist.")
        logger.info("Assist: %s. Hold F8 to correct, release to resume AI.", weights)
        worker = build_worker(cfg, standalone=True, weights=weights, save_best=False,
                              takeover=lambda: bool(key_state(0x77) & 0x8000))
        environment, actor = worker.env, worker.actor
    else:
        environment = make_env_cls(cfg, human=True)()
        logger.info("Drive through the finish to save a lap.")
    logger.info("Recording to %s. Press Ctrl+C to stop.", directory)
    saved = 0
    try:
        with environment as env:
            while True:
                buffer = Buffer(maxlen=cfg.environment.rtgym.ep_max_length + 1)
                history = cfg.environment.rtgym.act_buf_len
                if not collect_lap(env, buffer, preprocess, compress, actor, history):
                    logger.info("Not saved: no correction or gas." if assisted
                                else "Not saved: no finish or gas.")
                    continue
                path = save_demo(buffer, cfg, directory)
                saved += 1
                logger.info("Saved %s %d: %d steps -> %s", "assistance" if assisted else "lap",
                            saved, buffer.stat_train_steps, path)
    except KeyboardInterrupt:
        logger.info("Stopped recording. %d lap(s) saved in %s.", saved, directory)


def resolve_evaluation_weights(cfg: Config, weights: str | None) -> Path:
    """``best``, a path or file name, or by default the latest trainer/worker weights."""
    if weights and weights.strip().lower() == "best":
        return _best_model_path(cfg)
    if weights:
        return resolve_weights_path(weights)
    path = _trainer_model_path(cfg)
    return path if path.is_file() else _worker_model_path(cfg)


def run_evaluation(cfg: Config, weights: str | None, episodes: int) -> None:
    """Let the AI drive ``episodes`` test episodes without collecting training data."""
    path = resolve_evaluation_weights(cfg, weights)
    if not path.is_file():
        raise FileNotFoundError(path)
    worker = build_worker(cfg, standalone=True, weights=path, save_best=False)
    logger.info("Evaluating %s for %d episode(s) ...", path, episodes)

    step_seconds = cfg.environment.rtgym.time_step_duration
    rewards = []
    finishes = crashes = 0
    for episode in range(1, episodes + 1):
        worker.run_episode(train=False)
        steps = worker.buffer.stat_test_steps
        rewards.append(worker.buffer.stat_test_return)
        finishes += worker.episode_finished
        crashes += worker.episode_crashes
        logger.info(
            "Episode %d/%d: track reward %.1f in %.1f s (%s, %d crash(es))",
            episode,
            episodes,
            rewards[-1],
            steps * step_seconds,
            "finished" if worker.episode_finished else "not finished",
            worker.episode_crashes,
        )
    if rewards:
        logger.info(
            "Average track reward over %d episode(s): %.1f; %d finished, %d crash(es).",
            len(rewards),
            sum(rewards) / len(rewards),
            finishes,
            crashes,
        )
