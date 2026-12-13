"""Orchestrator: builds and runs the tmrl training pipeline.

Ties together environment, memory, agent, and networking into the full
Server / Trainer / RolloutWorker pipeline.
"""

from __future__ import annotations

import logging
import threading
import time
from functools import partial as _partial
from pathlib import Path
from typing import Any

import torch

from tmrl.custom.custom_memories import (
    get_local_buffer_sample_lidar,
    get_local_buffer_sample_lidar_progress,
)
from tmrl.custom.tm.tm_preprocessors import (
    obs_preprocessor_tm_lidar_act_in_obs,
    obs_preprocessor_tm_lidar_progress_act_in_obs,
)
from tmrl.networking import Server, Trainer, RolloutWorker
from tmrl.training_offline import TorchTrainingOffline

from trackmania_ghost_ai.agent import make_training_agent_cls
from trackmania_ghost_ai.config import Config, tmrl_interface_name
from trackmania_ghost_ai.environment import make_env_cls
from trackmania_ghost_ai.memory import make_memory_cls
from trackmania_ghost_ai.models import SquashedGaussianMLPActor

logger = logging.getLogger(__name__)


def _tmrl_data_dir() -> Path:
    """Return TMRL's runtime data directory."""
    return Path.home() / "TmrlData"


def _worker_model_path(cfg: Config) -> Path:
    return _tmrl_data_dir() / "weights" / f"{cfg.run.name}.tmod"


def _trainer_model_path(cfg: Config) -> Path:
    return _tmrl_data_dir() / "weights" / f"{cfg.run.name}_t.tmod"


def _worker_model_history_path(cfg: Config) -> Path:
    return _tmrl_data_dir() / "weights" / f"{cfg.run.name}_"


def _trainer_checkpoint_path(cfg: Config) -> Path:
    return _tmrl_data_dir() / "checkpoints" / f"{cfg.run.name}_t.tcpt"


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


def build_worker(cfg: Config) -> RolloutWorker:
    """Create a rollout worker (data collector)."""
    env_cls = make_env_cls(cfg)
    model_path = _worker_model_path(cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    actor_cls = _partial(
        SquashedGaussianMLPActor,
        hidden_sizes=tuple(cfg.algorithm.actor.hidden_sizes),
    )

    return RolloutWorker(
        env_cls=env_cls,
        actor_module_cls=actor_cls,
        sample_compressor=_sample_compressor(cfg),
        obs_preprocessor=_obs_preprocessor(cfg),
        device="cpu",
        model_path=str(model_path),
        model_path_history=str(_worker_model_history_path(cfg)),
        server_ip=cfg.networking.server_ip,
        server_port=cfg.networking.server_port,
        password=cfg.networking.password,
    )


def build_training_cls(cfg: Config):
    """Create the training factory expected by TMRL's ``Trainer``."""
    env_cls = make_env_cls(cfg)
    memory_cls = make_memory_cls(cfg)
    training_agent_cls = make_training_agent_cls(cfg)
    device = resolve_device(cfg.run.device)

    return _partial(
        TorchTrainingOffline,
        env_cls=env_cls,
        memory_cls=memory_cls,
        training_agent_cls=training_agent_cls,
        epochs=cfg.training.epochs,
        rounds=cfg.training.rounds,
        steps=cfg.training.steps,
        update_model_interval=cfg.training.update_model_interval,
        update_buffer_interval=cfg.training.update_buffer_interval,
        start_training=cfg.training.start_training,
        device=device,
    )


def build_trainer(cfg: Config) -> Trainer:
    """Create the trainer (connects training loop to server)."""
    training_cls = build_training_cls(cfg)
    model_path = _trainer_model_path(cfg)
    checkpoint_path = _trainer_checkpoint_path(cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return Trainer(
        training_cls=training_cls,
        server_ip=cfg.networking.server_ip,
        server_port=cfg.networking.server_port,
        password=cfg.networking.password,
        model_path=str(model_path),
        checkpoint_path=str(checkpoint_path),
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
    trainer.run()


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------


def save_checkpoint(
    trainer: Trainer,
    cfg: Config,
    epoch: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model weights and training state."""
    ckpt_dir = Path(cfg.checkpoint.dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    path = ckpt_dir / f"{cfg.run.name}_epoch{epoch:04d}.pt"
    state = {
        "epoch": epoch,
        "config": cfg,
    }
    if extra:
        state.update(extra)

    torch.save(state, path)
    logger.info("Checkpoint saved: %s", path)

    # Prune old checkpoints
    existing = sorted(ckpt_dir.glob(f"{cfg.run.name}_epoch*.pt"))
    if len(existing) > cfg.checkpoint.keep_last:
        for old in existing[: len(existing) - cfg.checkpoint.keep_last]:
            old.unlink()
            logger.debug("Pruned old checkpoint: %s", old)

    return path
