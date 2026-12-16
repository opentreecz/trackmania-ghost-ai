"""Configuration loader and dataclasses for Trackmania Ghost AI."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "training.yaml"
TMRL_DATA_DIR = Path.home() / "TmrlData"
TMRL_CONFIG_PATH = TMRL_DATA_DIR / "config" / "config.json"

# Accepted spellings of the TMRL LIDAR interfaces -> TMRL's RTGYM_INTERFACE name.
_TMRL_INTERFACES = {
    "TM20LIDAR": "TM20LIDAR",
    "TM2020LIDAR": "TM20LIDAR",
    "TM2020INTERFACELIDAR": "TM20LIDAR",
    "TM20LIDARPROGRESS": "TM20LIDARPROGRESS",
    "TM2020LIDARPROGRESS": "TM20LIDARPROGRESS",
    "TM2020INTERFACELIDARPROGRESS": "TM20LIDARPROGRESS",
}


# ---------------------------------------------------------------------------
# Nested config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "trackmania-ghost-ai"
    entity: str | None = None


@dataclass
class RunConfig:
    name: str = "ghost-ai-default"
    seed: int = 42
    device: str | None = None  # None = auto
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass
class RtgymConfig:
    time_step_duration: float = 0.05
    start_obs_capture: float = 0.04
    act_buf_len: int = 2
    ep_max_length: int = 2000
    benchmark: bool = False


@dataclass
class EnvironmentConfig:
    interface: str = "TM20LIDAR"
    window_width: int = 958
    window_height: int = 488
    img_hist_len: int = 4
    # Braking while (nearly) stopped reverses the car, so brake is ignored
    # below this raw plugin speed. 0 = allow reversing.
    brake_min_speed: float = 5.0
    # The AI's first steps after a reset get full gas and no brake (steering
    # stays with the policy), so every episode starts rolling. 0 = off.
    launch_steps: int = 20
    rtgym: RtgymConfig = field(default_factory=RtgymConfig)


@dataclass
class ObservationConfig:
    lidar_beams: int = 19
    speed_dim: int = 1

    @property
    def flat_dim(self) -> int:
        """Total flattened observation dimension.

        speed(1) + lidar(img_hist_len * beams) + prev_actions(act_buf_len * 3).
        Default: 1 + 4*19 + 2*3 = 83.
        """
        return self.speed_dim + 4 * self.lidar_beams + 2 * 3


@dataclass
class ActionConfig:
    dim: int = 3
    low: float = -1.0
    high: float = 1.0


@dataclass
class RewardConfig:
    # TMRL rewards progress along the reward trajectory (reward.pkl) and never
    # penalises moving backwards along it; this charges that movement at this
    # multiple of the progress reward. 0 = TMRL's behaviour.
    backward_penalty: float = 1.0
    # Applied when the replay memory samples (see shaping.py), so they also
    # apply to resumed runs and recorded laps. Speeds are raw plugin speeds.
    crash_speed_drop: float = 2.5  # speed lost in one step that counts as a crash
    crash_penalty: float = 2.0  # per crash, x1-3 by how hard it was
    wall_distance: float = 40.0  # LIDAR pixels; closer than this costs reward
    wall_penalty: float = 0.1  # per step when touching, 0 at wall_distance
    steer_change_penalty: float = 0.01  # per unit of steering change per step
    # An episode that ends without reaching the finish (TMRL's "no progress"
    # stop, or a crash with crash_ends_episode) costs this once. Without it,
    # stopping at a wall ends the penalties and can look better than driving on.
    failure_penalty: float = 5.0
    crash_ends_episode: bool = False  # strict: a crash after the launch is terminal

    def __post_init__(self):
        values = (self.backward_penalty, self.crash_speed_drop, self.crash_penalty,
                  self.wall_distance, self.wall_penalty, self.steer_change_penalty,
                  self.failure_penalty)
        if any(value < 0 for value in values):
            raise ValueError("reward penalties and thresholds must be nonnegative")


@dataclass
class NetworkConfig:
    lr: float = 0.0003
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    activation: str = "ReLU"
    # LayerNorm after every hidden layer. Used by the critics only (the actor
    # must keep the pretrained driver's layout).
    layer_norm: bool = False
    # Scale speed and LIDAR to the size of the actions. Critics only.
    scale_inputs: bool = False


# Algorithm, memory and training defaults are TMRL's values tuned for the LIDAR
# environment (resources/config_lidars.json).
@dataclass
class AlgorithmConfig:
    name: str = "SAC"
    gamma: float = 0.995
    polyak: float = 0.995
    alpha: float = 0.01
    learn_entropy_coef: bool = False
    target_entropy: float | None = -0.5
    # New runs start from this actor: a .tmod path or a file in TmrlData/weights
    # (TMRL installs SAC_4_LIDAR_pretrained.tmod there). None = random weights.
    pretrained_actor: str | None = "SAC_4_LIDAR_pretrained.tmod"
    # After loading a pretrained actor, it stays fixed for this many training
    # steps so the new critics can learn its value before they steer it.
    actor_warmup_steps: int = 5000
    # Critics learn from the discounted reward of the next n steps (n-step
    # returns), so crash and wall costs reach the actions that caused them
    # sooner. Follows the config file, also for resumed runs. 1 = plain SAC.
    n_step: int = 3
    # Largest gradient norm of a critic or actor update (0 = no limit). Keeps
    # rare large errors (a finish bonus, a crash) from throwing the networks
    # off. Follows the config file, also for resumed runs.
    grad_clip: float = 10.0
    actor: NetworkConfig = field(default_factory=lambda: NetworkConfig(lr=0.00001))
    critic: NetworkConfig = field(
        default_factory=lambda: NetworkConfig(lr=0.00005, layer_norm=True, scale_inputs=True)
    )
    entropy: NetworkConfig = field(
        default_factory=lambda: NetworkConfig(lr=0.0003)
    )

    def __post_init__(self):
        if self.n_step < 1:
            raise ValueError("algorithm.n_step must be at least 1")
        if self.grad_clip < 0:
            raise ValueError("algorithm.grad_clip must not be negative")


@dataclass
class MemoryConfig:
    capacity: int = 1_000_000
    batch_size: int = 256
    # This share of the AI's rows comes from its newest ``recent_steps`` steps,
    # so what the current policy does is learned sooner than one row in a
    # million would allow. Follows the config file, also for resumed runs.
    recent_fraction: float = 0.25
    recent_steps: int = 100_000
    # This share of every batch is mirrored left to right (LIDAR beams
    # reversed, steering negated): extra experience for free. LIDAR mode only;
    # with track progress the observation tells left and right turns apart.
    mirror_fraction: float = 0.25

    def __post_init__(self):
        if not 0 <= self.recent_fraction <= 1:
            raise ValueError("memory.recent_fraction must be between 0 and 1")
        if not 0 <= self.mirror_fraction <= 1:
            raise ValueError("memory.mirror_fraction must be between 0 and 1")
        if self.recent_steps < 0:
            raise ValueError("memory.recent_steps must not be negative")


@dataclass
class TrainingConfig:
    epochs: int = 10000
    rounds: int = 10
    steps: int = 1000
    start_training: int = 1000
    update_model_interval: int = 1000
    update_buffer_interval: int = 1000
    max_training_steps_per_env_step: float = 4.0


@dataclass
class NetworkingConfig:
    server_ip: str = "127.0.0.1"
    server_port: int = 6666
    password: str = "trackmania-ghost-ai"
    security: str | None = None
    local_mode: bool = True


@dataclass
class CheckpointConfig:
    # The run (networks, replay memory, progress) is saved to
    # TmrlData/checkpoints at the end of every epoch, when you press Ctrl+C,
    # and additionally every this many minutes (0 = no timed saves).
    save_every_minutes: float = 10.0


@dataclass
class DemosConfig:
    dir: str | None = None  # None = TmrlData/demos
    use_in_training: bool = True
    human_fraction: float = 0.5
    # The human share shrinks linearly to this over the AI's first
    # human_decay_steps driven steps; the rows freed go to the AI's own driving.
    human_fraction_final: float = 0.1
    human_decay_steps: int = 200_000
    pretrain_steps: int = 200
    # Learning rate of that one-time imitation (None = the actor's SAC rate,
    # which is too small to change a pretrained actor in a few hundred steps).
    pretrain_lr: float | None = 0.0001
    imitation_weight: float = 0.1
    # Imitate only where the critics rate the example's action above the
    # actor's own, so the AI can become better than its examples.
    q_filter: bool = True

    def __post_init__(self):
        if not 0 <= self.human_fraction < 1:
            raise ValueError("demos.human_fraction must be in [0, 1)")
        if not 0 <= self.human_fraction_final < 1 or self.human_decay_steps < 0:
            raise ValueError("demos.human_fraction_final must be in [0, 1) and "
                             "demos.human_decay_steps nonnegative")
        if self.pretrain_steps < 0 or self.imitation_weight < 0:
            raise ValueError("Demo pretraining steps and imitation weight must be nonnegative")
        if self.pretrain_lr is not None and self.pretrain_lr <= 0:
            raise ValueError("demos.pretrain_lr must be positive (or null)")


@dataclass
class EliteConfig:
    """The AI's fastest finished laps, replayed and imitated like demos."""

    enabled: bool = True
    dir: str | None = None  # None = TmrlData/elite (shared by runs on the same route)
    max_laps: int = 5
    fraction: float = 0.2

    def __post_init__(self):
        if not 0 <= self.fraction < 1:
            raise ValueError("elite.fraction must be in [0, 1)")
        if self.max_laps < 1:
            raise ValueError("elite.max_laps must be at least 1")


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Top-level project configuration."""

    run: RunConfig = field(default_factory=RunConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    networking: NetworkingConfig = field(default_factory=NetworkingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    demos: DemosConfig = field(default_factory=DemosConfig)
    elite: EliteConfig = field(default_factory=EliteConfig)

    def __post_init__(self):
        if self.demos.human_fraction + self.elite.fraction >= 1:
            raise ValueError("demos.human_fraction + elite.fraction must be below 1")
        if self.environment.launch_steps < 0:
            raise ValueError("environment.launch_steps must be nonnegative")


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------


def _dict_to_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """Recursively convert a dict to a nested dataclass instance."""
    if not isinstance(data, dict):
        return data

    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    kwargs: dict[str, Any] = {}

    for key, value in data.items():
        if key not in field_types:
            logger.warning("Unknown config key %r in %s, ignoring.", key, cls.__name__)
            continue

        ft = field_types[key]
        # Resolve string type annotations for nested dataclasses
        if isinstance(ft, str):
            ft = eval(ft)  # noqa: S307 – only our own annotations

        if isinstance(value, dict) and hasattr(ft, "__dataclass_fields__"):
            kwargs[key] = _dict_to_dataclass(ft, value)
        else:
            kwargs[key] = value

    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from a YAML file.

    Parameters
    ----------
    path:
        Path to the YAML config file.  Falls back to ``configs/training.yaml``.

    Returns
    -------
    Config
        Fully-parsed configuration dataclass.
    """
    path = Path(path) if path else DEFAULT_CONFIG

    if not path.exists():
        logger.info("Config file %s not found, using defaults.", path)
        return Config()

    with open(path) as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    return _dict_to_dataclass(Config, raw)


# ---------------------------------------------------------------------------
# TMRL integration helpers (must not import tmrl)
# ---------------------------------------------------------------------------


def resolve_weights_path(name: str | Path) -> Path:
    """A weights file given as a path, or as a file name in TmrlData/weights."""
    path = Path(name).expanduser()
    if path.is_file() or path.is_absolute() or len(path.parts) > 1:
        return path
    return TMRL_DATA_DIR / "weights" / path


def tmrl_interface_name(interface: str) -> str:
    """Normalise a configured interface alias to TMRL's ``RTGYM_INTERFACE`` name."""
    try:
        return _TMRL_INTERFACES[interface.strip().upper()]
    except KeyError:
        raise ValueError(
            f"Unknown TMRL interface '{interface}'. "
            "Supported values: TM20LIDAR, TM20LIDARPROGRESS."
        ) from None


def sync_tmrl_config(cfg: Config, path: str | Path | None = None) -> dict[str, Any]:
    """Align TMRL's ``config.json`` with the project config.

    TMRL reads ``~/TmrlData/config/config.json`` when ``tmrl`` is first
    imported, and its TrackMania interface resizes the game window to
    ``WINDOW_WIDTH`` x ``WINDOW_HEIGHT`` from that file.  The stock file is
    TMRL's image preset (256x128), so call this *before* importing ``tmrl``.

    Returns the ``ENV`` entries that were changed (empty if none).
    """
    path = Path(path) if path is not None else TMRL_CONFIG_PATH
    if not path.is_file():
        logger.warning("TMRL config not found at %s; skipping sync.", path)
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))
    env = data.setdefault("ENV", {})
    wanted = {
        "RTGYM_INTERFACE": tmrl_interface_name(cfg.environment.interface),
        "WINDOW_WIDTH": cfg.environment.window_width,
        "WINDOW_HEIGHT": cfg.environment.window_height,
    }
    changed = {key: value for key, value in wanted.items() if env.get(key) != value}
    if changed:
        env.update(changed)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        logger.info("Updated TMRL config %s: %s", path, changed)
    return changed
