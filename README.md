# Trackmania Ghost AI

Autonomous AI agent for **TrackMania Nations / TM2020** circuits, powered by
reinforcement learning. The agent uses LIDAR-based observations (no images)
processed through a multi-layer perceptron (MLP) and is trained with
**Soft Actor-Critic (SAC)** via the [tmrl](https://github.com/trackmania-rl/tmrl)
framework.

## Architecture

```
+--------------------+                +----------------+                +--------------------+
|   RolloutWorker    |   samples      |     Server     |   weights      |      Trainer       |
|   (data collect)   |  ------------> |     (relay)    | -------------> |   (SAC gradient)   |
|                    |                |                |                |                    |
|   TM20 + LIDAR     |   weights      |    TCP/TLS     |   samples      |   MLP ActorCritic  |
|   rtgym env        |  <------------ |                | <------------- |   ReplayBuffer     |
+--------------------+                +----------------+                +--------------------+
```

### Observation space (LIDAR, no images)

| Component        | Shape    | Description                          |
|------------------|----------|--------------------------------------|
| Speed            | `(1,)`   | Normalised scalar speed              |
| LIDAR history    | `(4,19)` | 4 consecutive frames of 19 beams     |
| Previous action 1| `(3,)`   | `[gas, brake, steer]` from t-2       |
| Previous action 2| `(3,)`   | `[gas, brake, steer]` from t-1       |

**Total flat dimension: 83**

### Action space

Continuous `[gas, brake, steer]` in `[-1, 1]`.

## Project Structure

```
trackmania-ghost-ai/
├── configs/
│   └── training.yaml          # All hyperparameters and settings
├── scripts/
│   ├── train.sh               # Launch training (Linux/macOS)
│   ├── setup_tmrl.sh          # First-time tmrl/TmrlData setup (Linux/macOS)
│   └── windows/               # Windows 11 PowerShell (.ps1) & CMD (.cmd) scripts
│       ├── setup.cmd          # Full Windows 11 setup (.venv, CUDA, tmrl, plugin, maps)
│       ├── check_env.cmd      # Pre-flight environment & window geometry check
│       ├── launch_trackmania.cmd # Launch & snap TM2020 to (0,0) 958x488
│       ├── record_reward.cmd  # Record reward trajectory (reward.pkl)
│       ├── train.cmd          # Train (Local / Split tabs / Server / Trainer / Worker)
│       ├── evaluate.cmd       # Watch / evaluate trained agent
│       └── start_all.cmd      # One-command TM2020 + Ghost AI launcher
├── src/
│   └── trackmania_ghost_ai/
│       ├── __init__.py
│       ├── agent.py           # SAC training agent construction
│       ├── cli.py             # Console entry points
│       ├── config.py          # YAML config loader + dataclasses
│       ├── environment.py     # Environment wrapper, launch assist, crash detection
│       ├── elite.py           # The AI's fastest finished laps (kept and replayed)
│       ├── memory.py          # Replay buffer: human/elite/AI mix, n-step rows, shaping
│       ├── models.py          # MLP Actor, Critic, ActorCritic
│       ├── pipeline.py        # Orchestrator (Server/Worker/Trainer)
│       ├── progress.py        # Episode log and best-lap driver
│       ├── shaping.py         # Crash, wall, zig-zag and failure penalties
│       └── steps.py           # Replay steps as arrays: whole n-step batches at once
├── tests/
│   ├── __init__.py
│   ├── test_config.py
│   └── test_models.py
├── LICENSE                    # AGPL-3.0
├── pyproject.toml
└── README.md
```

## Prerequisites

- **Python** >= 3.10
- **TrackMania Nations Forever** or **Trackmania 2020** installed
- **OpenPlanet** plugin (for TM2020) with the tmrl plugin
- Windows (the game + tmrl interface require Windows; training can be remote)

## Installation

```bash
# Clone the repository
git clone https://github.com/opentreecz/trackmania-ghost-ai.git
cd trackmania-ghost-ai

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install in editable mode with dev dependencies
pip install -e ".[dev]"
```

### Windows 11 Quick Start

On Windows 11, use the scripts in [`scripts/windows/`](scripts/windows/) (see
[Platform: Windows](docs/tutorials/09-platform-windows.md) for all flags):

```cmd
:: 1. First-time setup (.venv, PyTorch CUDA, tmrl, OpenPlanet plugin, maps)
scripts\windows\setup.cmd -InstallVcRedist -InstallOpenPlanet

:: 2. Verify installation
scripts\windows\check_env.cmd

:: 3. Only if the map needs a new reference route (replaces reward.pkl)
scripts\windows\start_all.cmd -Action RecordReward

:: 4. Launch TrackMania 2020 + start Ghost AI training
scripts\windows\start_all.cmd
```

### First-time tmrl setup (Linux/macOS)

tmrl stores its runtime data in `~/TmrlData/`. Run the setup helper:

```bash
bash scripts/setup_tmrl.sh
```

Or manually:

```bash
python -c "import tmrl; tmrl.init()"
```

## Usage

### Teach the AI with your driving (Windows)

Use the same map and `reward.pkl` throughout. Stop training before recording.
Run one command at a time in PowerShell from the project root:

| Goal | Command | When to stop |
|---|---|---|
| Drive a complete lap yourself | `.\scripts\windows\start_all.ps1 -Action RecordDemo` | Wait for `Saved lap`, then Ctrl+C |
| Correct the AI at a corner | `.\scripts\windows\start_all.ps1 -Action Assist` | Hold **F8** to drive, center controls and release F8. Wait for `Saved assistance`, then Ctrl+C |
| Train or resume | `.\scripts\windows\start_all.ps1 -Mode Split` | Ctrl+C once in Trainer, wait for `Saved training progress`, then stop Worker and Server |

**50/50 refers to training examples.** With matching recordings, the default
batch contains 128 human examples; once the AI has finished laps, 51 of the
other 128 come from its fastest laps (`elite.fraction`). Without recordings,
training uses AI experience alone. Keep `run.name` unchanged to resume from the same checkpoint.

See [Human driving and assisted learning](docs/tutorials/15-human-driving.md)
for setup, recording checks and how to reuse your data.

### Train (all-in-one, single machine)

```bash
tm-train --config configs/training.yaml
```

This starts the **Server**, **RolloutWorker**, and **Trainer** in a single
process using threads.

### Distributed training (multi-machine)

On the **server** machine:
```bash
tm-server --config configs/training.yaml
```

On the **worker** machine (with the game running):
```bash
tm-worker --config configs/training.yaml
```

On the **trainer** machine (GPU recommended):
```bash
tm-train --config configs/training.yaml
```

### How the AI gets cleaner and faster

- **Calm start:** the AI's first second of every episode is full gas, no
  brake, with its own steering (`environment.launch_steps`).
- **Walls cost reward:** sudden speed loss (a crash), driving close to a wall
  and zig-zag steering are penalised (`reward.crash_*`, `wall_*`,
  `steer_change_penalty`).
- **Elite laps:** the 5 fastest finished laps are kept in the checkpoint and
  in `TmrlData/elite`, replayed in every batch and imitated only where the
  critics rate them better than the AI's own action. Faster laps replace
  slower ones, so lap times keep falling.
- **Faster credit assignment:** critics learn 3-step returns
  (`algorithm.n_step`), so a crash's cost reaches the steering that caused it
  sooner. Stopping at a wall costs `reward.failure_penalty`.
- **Stable critics:** LayerNorm critics (`algorithm.critic.layer_norm`) on
  scaled speed and LIDAR inputs (`scale_inputs`), with their own size
  settings; imitation is part of one SAC actor step.
- **More updates per driven step:** batches are gathered from NumPy arrays
  (about 18x faster than TMRL's per-transition sampling), so the trainer
  reaches the configured `max_training_steps_per_env_step`.
- **Learns from its newest driving:** a quarter of the AI's rows come from its
  newest 100,000 steps (`memory.recent_fraction`), and gradient clipping
  (`algorithm.grad_clip`) keeps rare large errors from throwing it off.
- **Learns mostly from itself over time:** the share of your recorded driving
  in each batch shrinks from 50% to 10% over the AI's first 200,000 steps
  (`demos.human_fraction_final`, `human_decay_steps`), giving the rows to the
  AI's own driving.
- **Safe long runs:** broken samples and non-finite updates are skipped
  instead of turning the networks (and the next checkpoint) into NaN, and
  the worker warns when `ep_max_length` is too short to finish the route.
  When TrackMania stops sending data (map unloaded, Openplanet plugin
  reloaded), the worker waits and reconnects instead of hanging, then
  restarts the episode.
- **Mirrored experience:** a quarter of every batch is mirrored left to right
  (LIDAR reversed, steering negated; `memory.mirror_fraction`), so every
  corner it drives also teaches the opposite one.
- **Saved results:** `TmrlData/weights/<run>_best.tmod` drives the fastest lap
  so far (`<run>_best.json` has its time); every episode is logged in
  `TmrlData/stats/<run>_episodes.csv`.

Details and tuning: [Driving skill strategy](docs/plans/driving-skill-strategy.md).

### Evaluate a trained model

```bash
tm-evaluate --episodes 10
tm-evaluate --weights best    # the driver of the fastest lap so far
```

## Configuration

All hyperparameters live in `configs/training.yaml`. Key sections:

| Section       | What it controls                            |
|---------------|---------------------------------------------|
| `run`         | Run name, seed, device, W&B logging         |
| `environment` | LIDAR interface, window size, rtgym timing  |
| `algorithm`   | SAC hyperparameters (gamma, polyak, alpha, n-step, critics) |
| `memory`      | Replay buffer capacity and batch size        |
| `training`    | Epochs, rounds, gradient steps               |
| `networking`  | Server IP/port for distributed training      |
| `checkpoint`  | Timed checkpoint interval in minutes         |
| `reward`      | Backward, crash, wall, zig-zag and failure penalties |
| `demos`       | Recording directory, human fraction and imitation settings |
| `elite`       | How many of the AI's fastest laps to keep and replay |

## Tutorials

Comprehensive guides in [`docs/tutorials/`](docs/tutorials/):

| # | Tutorial | Description |
|---|---------|-------------|
| 01 | [Defining Driving Capabilities](docs/tutorials/01-defining-driving-capabilities.md) | Reward shaping, YAML recipes, custom rewards |
| 02 | [Writing Driving Parameters](docs/tutorials/02-writing-driving-parameters.md) | Full parameter reference, network architecture, tuning |
| 03 | [Prerequisites & Installation](docs/tutorials/03-prerequisites-installation.md) | System setup, TM2020, OpenPlanet, TmrlData |
| 04 | [First Training Run](docs/tutorials/04-first-training-run.md) | Step-by-step from zero to a driving agent |
| 05 | [Saving & Loading Models](docs/tutorials/05-saving-loading-models.md) | Weights, checkpoints, resume, export |
| 06 | [Training Workflow](docs/tutorials/06-training-workflow.md) | Epochs/rounds/steps, duration, troubleshooting |
| 07 | [Replay & Evaluation](docs/tutorials/07-replay-evaluation.md) | Test episodes, watching AI drive, ghost replays |
| 08 | [Transfer Learning](docs/tutorials/08-transfer-learning.md) | Pre-trained weights, fine-tuning, curriculum |
| 09 | [Platform: Windows](docs/tutorials/09-platform-windows.md) | Native setup, WSL2 hybrid |
| 10 | [Platform: Linux](docs/tutorials/10-platform-linux.md) | Proton, headless trainer, Docker |
| 11 | [Platform: Console](docs/tutorials/11-platform-console.md) | PS/Xbox limitations, hardware approaches |
| 12 | [Headless & Distributed](docs/tutorials/12-headless-distributed.md) | Multi-machine, Docker, systemd |
| 13 | [Recording Videos](docs/tutorials/13-recording-videos.md) | Replay Editor, OBS, ffmpeg |
| 14 | [Advanced Topics](docs/tutorials/14-advanced-topics.md) | Custom networks, CNN, REDQ, custom rewards |
| 15 | [Human Driving & Assisted Learning](docs/tutorials/15-human-driving.md) | Record laps, take over with F8, train 50/50 and resume |

## Development

```bash
# Run tests
pytest

# Lint
ruff check src/ tests/

# Type check
mypy src/
```

## License

This project is licensed under the **GNU Affero General Public License v3.0**.
See [LICENSE](LICENSE) for details.
