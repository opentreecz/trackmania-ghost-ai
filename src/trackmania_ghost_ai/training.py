"""Additions to TMRL's training run.

- A new run starts from a pretrained actor and gets your recorded laps.
- The run is saved every few minutes and when you press Ctrl+C.
- Workers receive the trainer's current weights as soon as training starts.

Classes defined here are pickled into TMRL checkpoints, so keep their names
and this module's path stable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from tmrl.custom.custom_algorithms import SpinupSacAgent
from tmrl.networking import dump_run_instance
from tmrl.training_offline import TorchTrainingOffline

from trackmania_ghost_ai.config import Config, resolve_weights_path
from trackmania_ghost_ai.demos import add_demos_to_memory
from trackmania_ghost_ai.memory import upgrade_memory

logger = logging.getLogger(__name__)


class TrainingStopped(Exception):
    """Raised at a safe point after Ctrl+C, once the run has been saved."""


@dataclass
class _Session:
    """State of this trainer process; never pickled into checkpoints."""

    checkpoint_path: str | None = None
    actor_path: Path | None = None
    save_every_s: float = 0.0
    last_save: float = 0.0
    stop_requested: bool = False
    weights_sent: bool = False
    run: Any = None


SESSION = _Session()


def configure_session(cfg: Config, checkpoint_path, actor_path=None) -> None:
    global SESSION
    SESSION = _Session(
        checkpoint_path=str(checkpoint_path),
        actor_path=actor_path,
        save_every_s=cfg.checkpoint.save_every_minutes * 60.0,
        last_save=time.monotonic(),
    )


def save_checkpoint(run_instance, checkpoint_path):
    """Also export the current policy for standalone assistance between broadcasts."""
    dump_run_instance(run_instance, checkpoint_path)
    path = SESSION.actor_path
    if path is not None:
        tmp = path.with_suffix(".tmp")
        run_instance.agent.get_actor().save(str(tmp))
        tmp.replace(path)
    SESSION.last_save = time.monotonic()


def save_run(run_instance) -> None:
    if not SESSION.checkpoint_path:
        return
    started = time.monotonic()
    save_checkpoint(run_instance, SESSION.checkpoint_path)
    logger.info(
        "Saved training progress to %s (%.1f s).",
        SESSION.checkpoint_path,
        SESSION.last_save - started,
    )


class GhostSacAgent(SpinupSacAgent):
    """SAC agent whose actor can sit out its first training steps.

    A pretrained actor starts with brand-new critics.  Until they have had
    ``actor_frozen_steps`` updates, the actor's learning rate is held at zero,
    so their early, random estimates cannot spoil it.
    """

    def imitate(self, obs, actions, optimizer, weight=1.0):
        predicted, _ = self.model.actor(obs, test=True, with_logprob=False)
        # Released pedals are zero in telemetry; SAC can also release them
        # with any negative command. Preserve that margin instead of targeting 0.
        pedals = torch.where(actions[:, :2] > 0, actions[:, :2], -0.5)
        target = torch.cat((pedals, actions[:, 2:]), dim=1)
        loss = torch.nn.functional.mse_loss(predicted, target)
        optimizer.zero_grad()
        (weight * loss).backward()
        optimizer.step()
        return loss.detach().item()

    def train(self, batch):
        if len(batch) == 6:
            return self._sac_step(batch)
        *samples, count = batch
        frozen = getattr(self, "actor_frozen_steps", 0)
        stats = self._sac_step(samples)
        if not frozen and self.imitation_weight:
            obs = tuple(x[:count] for x in samples[0])
            stats["loss_imitation"] = self.imitate(
                obs, samples[1][:count], self.pi_optimizer, self.imitation_weight
            )
        return stats

    def _sac_step(self, batch):
        frozen = getattr(self, "actor_frozen_steps", 0)
        if frozen <= 0:
            return super().train(batch)
        self.actor_frozen_steps = frozen - 1
        if frozen == 1:
            logger.info("Actor warm-up finished: the actor starts learning now.")
        groups = self.pi_optimizer.param_groups
        learning_rates = [group["lr"] for group in groups]
        for group in groups:
            group["lr"] = 0.0
        try:
            return super().train(batch)
        finally:
            for group, lr in zip(groups, learning_rates):
                group["lr"] = lr


class GhostTrainingOffline(TorchTrainingOffline):
    """``TorchTrainingOffline`` with safe points between training steps.

    TMRL calls ``check_ratio`` after every training step and ``update_buffer``
    while it waits for samples.  At those points the run is consistent, so it
    can be saved, or stopped after Ctrl+C.
    """

    def check_ratio(self, interface):
        self._safe_point(interface)
        super().check_ratio(interface)

    def update_buffer(self, interface):
        super().update_buffer(interface)
        self._safe_point(interface)

    def _safe_point(self, interface) -> None:
        SESSION.run = self
        if not SESSION.weights_sent:
            # Workers start from whatever weights file they find; give them ours.
            SESSION.weights_sent = True
            interface.broadcast_model(self.agent.get_actor())
        if SESSION.stop_requested:
            save_run(self)
            raise TrainingStopped
        if SESSION.save_every_s > 0 and time.monotonic() - SESSION.last_save >= SESSION.save_every_s:
            save_run(self)


def settings_fingerprint(cfg: Config) -> str:
    """Identify the settings a run keeps for life (they are pickled into it)."""
    settings = {
        "algorithm": asdict(cfg.algorithm),
        "memory": asdict(cfg.memory),
        "training": asdict(cfg.training),
    }
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def compatible_weights(actor, path):
    if not path.is_file():
        logger.warning("Pretrained actor %s not found; the new run starts from random weights.", path)
        return None

    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    current = actor.state_dict()
    if current.keys() != state_dict.keys() or any(
        current[key].shape != state_dict[key].shape for key in current
    ):
        logger.warning(
            "Pretrained actor %s does not fit this network (different layers or sizes); "
            "the new run starts from random weights.",
            path,
        )
        return None
    return state_dict


def load_pretrained_actor(agent, cfg: Config) -> bool:
    """Start the agent's actor from ``cfg.algorithm.pretrained_actor``, if it fits."""
    name = cfg.algorithm.pretrained_actor
    if not name:
        return False
    path = resolve_weights_path(name)
    state_dict = compatible_weights(agent.model.actor, path)
    if state_dict is None:
        return False
    agent.model.actor.load_state_dict(state_dict)
    agent.model_target.actor.load_state_dict(state_dict)
    agent.actor_frozen_steps = cfg.algorithm.actor_warmup_steps
    logger.info(
        "New run starts from the pretrained actor %s (actor warm-up: %d training steps).",
        path.name,
        cfg.algorithm.actor_warmup_steps,
    )
    return True


def make_run_factory(training_cls, cfg: Config):
    """Return the callable TMRL's ``Trainer`` uses to start a new run."""

    def start_run():
        run_instance = training_cls()
        run_instance.settings_fingerprint = settings_fingerprint(cfg)
        load_pretrained_actor(run_instance.agent, cfg)
        add_demos_to_memory(run_instance, cfg)
        agent = run_instance.agent
        agent.imitation_weight = cfg.demos.imitation_weight
        memory = run_instance.memory
        if memory.human_count and cfg.demos.pretrain_steps:
            logger.info("Imitating your driving for %d updates.", cfg.demos.pretrain_steps)
            optimizer = torch.optim.Adam(agent.model.actor.parameters(), lr=agent.lr_actor)
            for _ in range(cfg.demos.pretrain_steps):
                batch = memory.collate(memory.human_samples(memory.batch_size), memory.device)
                agent.imitate(batch[0], batch[1], optimizer)
                if SESSION.stop_requested:
                    break
            agent.model_target.actor.load_state_dict(agent.model.actor.state_dict())
        return run_instance

    return start_run


def update_resumed_run(run_instance, run_cls, cfg: Config):
    """TMRL's ``updater_fn``: called after a run is resumed from its checkpoint."""
    # Checkpoints from before these classes existed resume with their features.
    if type(run_instance) is TorchTrainingOffline:
        run_instance.__class__ = GhostTrainingOffline
    if type(run_instance.agent) is SpinupSacAgent:
        run_instance.agent.__class__ = GhostSacAgent
    upgrade_memory(run_instance.memory)
    run_instance.agent.imitation_weight = cfg.demos.imitation_weight
    if getattr(run_instance, "loaded_demos", None):
        logger.warning("Legacy replay includes unlabelled demos. Use a new run.name for an exact split.")
    logger.info("Resumed %d updates and %d replay transitions.",
                run_instance.total_updates, len(run_instance.memory))
    if getattr(run_instance, "settings_fingerprint", None) != settings_fingerprint(cfg):
        logger.warning(
            "This run started with different algorithm/memory/training settings than "
            "your config, and a resumed run keeps the settings it started with. To "
            "start a new run with the current settings, delete %s (or change run.name).",
            SESSION.checkpoint_path,
        )
    add_demos_to_memory(run_instance, cfg)
    return run_instance


def run_trainer(trainer) -> None:
    """Run TMRL's trainer; the first Ctrl+C saves the run and stops it cleanly."""

    def request_stop(signum, frame):
        if SESSION.stop_requested:
            raise KeyboardInterrupt
        SESSION.stop_requested = True
        logger.warning(
            "Ctrl+C: saving progress and stopping after the current training step "
            "(press Ctrl+C again to quit without saving) ..."
        )

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        trainer.run()
    except TrainingStopped:
        logger.info("Training stopped.")
    except KeyboardInterrupt:
        logger.warning("Training interrupted.")
    except Exception:
        if SESSION.stop_requested and SESSION.run is not None:
            save_run(SESSION.run)
        raise
    finally:
        signal.signal(signal.SIGINT, previous_handler)
