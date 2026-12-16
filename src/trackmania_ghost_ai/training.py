"""Additions to TMRL's training run.

- The SAC update learns n-step returns and adds Q-filtered imitation of human
  and elite laps to the actor's loss (``GhostSacAgent``).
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
from trackmania_ghost_ai.elite import configure_elite
from trackmania_ghost_ai.memory import upgrade_memory
from trackmania_ghost_ai.shaping import Shaping

logger = logging.getLogger(__name__)


class TrainingStopped(Exception):  # noqa: N818 (a signal, not an error)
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
    """TMRL's SAC with n-step returns, built-in imitation and an actor warm-up.

    - Batches from ``AssistedReplay`` carry each row's bootstrap discount
      (``gamma`` per step used), so the critics learn n-step returns.
    - The leading expert rows (human and elite laps) add a Q-filtered
      imitation term to the actor's loss, scaled to the size of the values.
    - A pretrained actor starts with brand-new critics.  Until they have had
      ``actor_frozen_steps`` updates, only the critics learn, so their early,
      random estimates cannot spoil it.
    - Critic and actor gradients are clipped to ``grad_clip`` (0 = off).
      Updates whose loss or gradient is not finite are skipped.
    """

    imitation_weight = 0.0
    imitation_q_filter = False
    actor_frozen_steps = 0
    grad_clip = 0.0
    skipped_updates = 0

    def _step(self, optimizer, loss, modules, stats, name) -> bool:
        """Apply ``loss`` to ``modules`` unless its value or gradient is not finite.

        A single NaN step would ruin the networks for good, and the next save
        would write them into the checkpoint.
        """
        optimizer.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
            parameters = [p for module in modules for p in module.parameters()]
            if self.grad_clip > 0:
                norm = torch.nn.utils.clip_grad_norm_(parameters, self.grad_clip)
            else:
                norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"))
            stats[name] = float(norm)
            if torch.isfinite(norm):
                optimizer.step()
                return True
            optimizer.zero_grad()
        self._skipped(f"non-finite {name.replace('grad_norm_', '')} loss or gradient")
        return False

    def _skipped(self, what):
        self.skipped_updates += 1
        if self.skipped_updates == 1 or self.skipped_updates % 100 == 0:
            logger.warning("Skipped %d times so far: %s. Check the replay for broken "
                           "samples or lower the learning rates.", self.skipped_updates, what)

    def imitation_loss(self, obs, actions, q_filter=False):
        """Supervised loss towards ``actions`` as ``(loss or None, accepted share)``.

        ``q_filter``: only imitate rows where both critics rate the example's
        action above the actor's own, so examples stop pulling once the actor
        has found something better.
        """
        predicted, _ = self.model.actor(obs, test=True, with_logprob=False)
        # Released pedals are zero in telemetry; SAC can also release them
        # with any negative command. Preserve that margin instead of targeting 0.
        pedals = torch.where(actions[:, :2] > 0, actions[:, :2], -0.5)
        target = torch.cat((pedals, actions[:, 2:]), dim=1)
        errors = ((predicted - target) ** 2).mean(dim=1)
        if not q_filter:
            return errors.mean(), 1.0
        with torch.no_grad():
            q_example = torch.min(self.model.q1(obs, actions), self.model.q2(obs, actions))
            q_actor = torch.min(self.model.q1(obs, predicted), self.model.q2(obs, predicted))
            keep = (q_example > q_actor).float()
        accepted = keep.mean().item()
        if not accepted:
            return None, 0.0
        return (errors * keep).sum() / keep.sum(), accepted

    def imitate(self, obs, actions, optimizer, weight=1.0, q_filter=False):
        """One supervised step towards ``actions``; returns ``(loss, accepted share)``."""
        loss, accepted = self.imitation_loss(obs, actions, q_filter)
        if loss is None:
            return 0.0, 0.0
        optimizer.zero_grad()
        (weight * loss).backward()
        optimizer.step()
        return loss.detach().item(), accepted

    def _unpack(self, batch):
        """``(o, a, r, o2, terminated, discount, expert rows)`` of any batch layout."""
        if len(batch) == 6:  # TMRL's own memories
            o, a, r, o2, d, _ = batch
            return o, a, r, o2, d, self.gamma, 0
        if len(batch) == 7:  # older AssistedReplay: one-step rows and expert count
            o, a, r, o2, d, _, expert = batch
            return o, a, r, o2, d, self.gamma, expert
        o, a, r, o2, d, _, discount, expert = batch
        return o, a, r, o2, d, discount, expert

    def _alpha(self):
        if self.learn_entropy_coef:
            return torch.exp(self.log_alpha.detach())
        return self.alpha_t

    def train(self, batch):
        o, a, r, o2, d, discount, expert = self._unpack(batch)
        stats = {}
        rows = _finite_rows(o, a, r, o2, d, discount)
        if not bool(rows.all()):
            stats["dropped_rows"] = float((~rows).sum())
            self._skipped("non-finite rows in the batch")
            if not bool(rows.any()):
                return stats
            expert = int(rows[:expert].sum())
            o, o2 = tuple(x[rows] for x in o), tuple(x[rows] for x in o2)
            a, r, d = a[rows], r[rows], d[rows]
            if torch.is_tensor(discount):
                discount = discount[rows]
        alpha = self._alpha()

        # Critics: (n-step) Bellman backup with the target critics.
        with torch.no_grad():
            a2, logp_a2 = self.model.actor(o2)
            q_target = torch.min(self.model_target.q1(o2, a2), self.model_target.q2(o2, a2))
            backup = r + discount * (1 - d) * (q_target - alpha * logp_a2)
        q1 = self.model.q1(o, a)
        q2 = self.model.q2(o, a)
        loss_q = (((q1 - backup) ** 2).mean() + ((q2 - backup) ** 2).mean()) / 2
        self._step(self.q_optimizer, loss_q, (self.model.q1, self.model.q2), stats,
                   "grad_norm_critic")
        stats["loss_critic"] = loss_q.detach().item()
        stats["q_mean"] = q1.detach().mean().item()
        stats["backup_mean"] = backup.mean().item()

        frozen = self.actor_frozen_steps
        if frozen > 0:
            self.actor_frozen_steps = frozen - 1
            if frozen == 1:
                logger.info("Actor warm-up finished: the actor starts learning now.")
        else:
            stats.update(self._actor_step(o, a, alpha, expert))

        with torch.no_grad():
            for p, p_target in zip(self.model.parameters(), self.model_target.parameters()):
                p_target.data.mul_(self.polyak)
                p_target.data.add_((1 - self.polyak) * p.data)
        stats["alpha"] = float(alpha)
        return stats

    def _actor_step(self, o, a, alpha, expert):
        stats = {}
        self.model.q1.requires_grad_(False)
        self.model.q2.requires_grad_(False)
        try:
            pi, logp_pi = self.model.actor(o)
            q_pi = torch.min(self.model.q1(o, pi), self.model.q2(o, pi))
            loss_pi = (alpha * logp_pi - q_pi).mean()
            stats["loss_actor"] = loss_pi.detach().item()
            stats["entropy"] = -logp_pi.detach().mean().item()
            if expert and self.imitation_weight:
                examples = tuple(x[:expert] for x in o)
                imitation, accepted = self.imitation_loss(examples, a[:expert],
                                                          self.imitation_q_filter)
                stats["imitation_accepted"] = accepted
                stats["loss_imitation"] = 0.0
                if imitation is not None:
                    stats["loss_imitation"] = imitation.detach().item()
                    # Scaled like TD3+BC, so the weight means the same whatever
                    # size the values have grown to.
                    scale = q_pi.detach().abs().mean().clamp(min=1.0)
                    loss_pi = loss_pi + self.imitation_weight * scale * imitation
            self._step(self.pi_optimizer, loss_pi, (self.model.actor,), stats,
                       "grad_norm_actor")
        finally:
            self.model.q1.requires_grad_(True)
            self.model.q2.requires_grad_(True)

        if self.learn_entropy_coef:
            loss_alpha = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
            if torch.isfinite(loss_alpha):
                self.alpha_optimizer.zero_grad()
                loss_alpha.backward()
                self.alpha_optimizer.step()
        return stats


def _finite_rows(*tensors):
    """Which batch rows hold only finite numbers."""
    rows = None
    for tensor in tensors:
        for part in tensor if isinstance(tensor, tuple) else (tensor,):
            if not torch.is_tensor(part):
                continue  # TMRL's batches give the discount as a number
            ok = torch.isfinite(part.reshape(len(part), -1)).all(dim=1)
            rows = ok if rows is None else rows & ok
    return rows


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
        elapsed = time.monotonic() - SESSION.last_save
        if SESSION.save_every_s > 0 and elapsed >= SESSION.save_every_s:
            save_run(self)


def settings_fingerprint(cfg: Config) -> str:
    """Identify the settings a run keeps for life (they are pickled into it)."""
    algorithm = asdict(cfg.algorithm)
    algorithm.pop("n_step")  # these follow the config file (configure_run)
    algorithm.pop("grad_clip")
    memory = asdict(cfg.memory)
    memory.pop("recent_fraction")
    memory.pop("recent_steps")
    memory.pop("mirror_fraction")
    for network in ("actor", "critic", "entropy"):
        for option in ("layer_norm", "scale_inputs"):
            if not algorithm[network][option]:
                del algorithm[network][option]  # as before the option existed
    settings = {
        "algorithm": algorithm,
        "memory": memory,
        "training": asdict(cfg.training),
    }
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


def compatible_weights(actor, path):
    if not path.is_file():
        logger.warning("Pretrained actor %s not found; the new run starts from random weights.",
                       path)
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


def configure_run(run_instance, cfg: Config) -> None:
    """Apply the settings that follow the config file, for new and resumed runs."""
    agent, memory = run_instance.agent, run_instance.memory
    agent.imitation_weight = cfg.demos.imitation_weight
    agent.imitation_q_filter = cfg.demos.q_filter
    memory.shaping = Shaping.from_config(cfg.reward)
    memory.n_step = cfg.algorithm.n_step
    memory.recent_fraction = cfg.memory.recent_fraction
    memory.recent_steps = cfg.memory.recent_steps
    memory.mirror_fraction = cfg.memory.mirror_fraction
    agent.grad_clip = cfg.algorithm.grad_clip
    memory.gamma = agent.gamma  # the run's own discount, also when resumed
    add_demos_to_memory(run_instance, cfg)
    configure_elite(memory, cfg)
    if memory.shaping.active:
        logger.info("Reward shaping: %s", memory.shaping)
    logger.info("Critics learn %d-step returns (gamma %.4f).", memory.n_step, memory.gamma)


def pretrain_on_examples(run_instance, cfg: Config) -> None:
    """Imitate the human and elite laps before reinforcement learning starts."""
    agent, memory = run_instance.agent, run_instance.memory
    human = memory.human_count > 0
    elite = len(memory.elite_pool or ()) if memory.elite_fraction else 0
    if not (human or elite) or not cfg.demos.pretrain_steps:
        return
    if human and elite:
        share = cfg.demos.human_fraction / (cfg.demos.human_fraction + cfg.elite.fraction)
        human_rows = min(memory.batch_size - 1, max(1, round(memory.batch_size * share)))
    else:
        human_rows = memory.batch_size if human else 0
    lr = cfg.demos.pretrain_lr or agent.lr_actor
    logger.info("Imitating your driving and the elite laps for %d updates (lr %.1e).",
                cfg.demos.pretrain_steps, lr)
    optimizer = torch.optim.Adam(agent.model.actor.parameters(), lr=lr)
    for _ in range(cfg.demos.pretrain_steps):
        samples = memory.expert_samples(human_rows, memory.batch_size - human_rows)
        batch = memory.collate(samples, memory.device)
        agent.imitate(batch[0], batch[1], optimizer)
        if SESSION.stop_requested:
            break
    agent.model_target.actor.load_state_dict(agent.model.actor.state_dict())


def make_run_factory(training_cls, cfg: Config):
    """Return the callable TMRL's ``Trainer`` uses to start a new run."""

    def start_run():
        run_instance = training_cls()
        run_instance.settings_fingerprint = settings_fingerprint(cfg)
        load_pretrained_actor(run_instance.agent, cfg)
        configure_run(run_instance, cfg)
        pretrain_on_examples(run_instance, cfg)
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
    if getattr(run_instance, "loaded_demos", None):
        logger.warning("Legacy replay includes unlabelled demos. "
                       "Use a new run.name for an exact split.")
    logger.info("Resumed %d updates and %d replay transitions.",
                run_instance.total_updates, len(run_instance.memory))
    if getattr(run_instance, "settings_fingerprint", None) != settings_fingerprint(cfg):
        logger.warning(
            "This run started with different algorithm/memory/training settings than "
            "your config, and a resumed run keeps the settings it started with. To "
            "start a new run with the current settings, delete %s (or change run.name).",
            SESSION.checkpoint_path,
        )
    configure_run(run_instance, cfg)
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
