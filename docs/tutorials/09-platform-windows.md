# Platform Guide: Windows 11

Native Windows 11 setup and automated runner scripts for TrackMania 2020 and
all three Trackmania Ghost AI components: worker, server, and trainer.

---

## Quick Start (Automated Windows 11 Scripts)

All Windows 11 scripts live in `scripts\windows\`. Each PowerShell script
(`.ps1`) has a matching `.cmd` wrapper that bypasses Windows 11's default
PowerShell ExecutionPolicy so you can run it from Command Prompt, PowerShell,
or by double-clicking it in Explorer.

### 1. Prerequisites

1. Install **TrackMania 2020** (free Starter Access via Steam, Ubisoft Connect,
   or Epic Games) and launch it once.
2. Install **Python 3.10+**:
   ```powershell
   winget install Python.Python.3.11
   ```
3. Install **Visual C++ Redistributable x64** and **OpenPlanet** (either
   manually or via `setup.cmd` flags below).

### 2. Run one-time setup

```cmd
scripts\windows\setup.cmd -InstallVcRedist -InstallOpenPlanet
```

This automatically:
- Checks Visual C++ Redistributable x64, TrackMania 2020, and OpenPlanet
- Creates `.venv` and installs CUDA-enabled PyTorch if an NVIDIA GPU is detected
  (pass `-CpuOnly` to force CPU)
- Installs `trackmania-ghost-ai` (`pip install -e ".[dev]"`) and `pywin32`
- Runs `python -m tmrl --install` (creates `%USERPROFILE%\TmrlData\` and
  installs the **ViGEmBus** virtual gamepad driver — accept the driver prompt)
- Copies `TMRL_GrabData` into `%USERPROFILE%\OpenplanetNext\Plugins\`
- Copies `tmrl-test.Map.Gbx` and `tmrl-train.Map.Gbx` into your real Windows 11
  `Documents\Trackmania\Maps\My Maps\` and `Maps\Downloaded\` folders (handles OneDrive folder
  redirection automatically)

### 3. Verify your Windows 11 environment

```cmd
scripts\windows\check_env.cmd
```

### 4. Launch TrackMania 2020 & Ghost AI

```cmd
:: Launch & position TM2020 to (0, 0) at 958x488, then start training
scripts\windows\start_all.cmd

:: Or step-by-step:
scripts\windows\launch_trackmania.cmd
scripts\windows\record_reward.cmd
scripts\windows\train.cmd
```

### Available Windows 11 Scripts

| Script | Description |
|--------|-------------|
| `scripts\windows\setup.cmd` / `.ps1` | Complete first-time setup (`.venv`, CUDA PyTorch, `tmrl --install`, OpenPlanet plugin, maps) |
| `scripts\windows\check_env.cmd` / `.ps1` | Pre-flight diagnostics (Python, CUDA, ViGEmBus, OpenPlanet, maps, live window geometry; pass `-RunTmrlCheck` for live LIDAR check) |
| `scripts\windows\launch_trackmania.cmd` / `.ps1` | Auto-detects & launches TrackMania 2020 (Steam/Ubisoft/Epic/`-GamePath`), DPI-aware resize & move to `(0, 0)` `958x488`, focuses window (`-RepositionOnly` to snap an open window) |
| `scripts\windows\record_reward.cmd` / `.ps1` | Focuses TrackMania and runs `python -m tmrl --record-reward` to create `reward.pkl` |
| `scripts\windows\train.cmd` / `.ps1` | Runs training in `-Mode Local` (default), `Split` (3 Windows Terminal tabs: Server / Trainer / Worker), `Server`, `Trainer`, `Worker`, or `WslWorker`, with automatic game focus |
| `scripts\windows\evaluate.cmd` / `.ps1` | Watches the trained AI drive via `tm-evaluate` (`-Weights`, `-Episodes`) or standalone `python -m tmrl --test` (`-Standalone`) |
| `scripts\windows\start_all.cmd` / `.ps1` | One-command launcher that opens & positions TrackMania 2020 and then starts `Train`, `Evaluate`, `RecordReward`, or `CheckEnv` (`-Action`) |

#### Common Examples

```cmd
:: Launch TM2020 and train with Server / Trainer / Worker in 3 Windows Terminal tabs
scripts\windows\start_all.cmd -Action Train -Mode Split -VerboseLogs

:: Launch TM2020 and watch the trained AI drive (standalone tmrl test mode)
scripts\windows\start_all.cmd -Action Evaluate -Standalone

:: Evaluate a specific checkpoint for 10 episodes
scripts\windows\evaluate.cmd -Weights checkpoints\ghost-ai-default_epoch0200.pt -Episodes 10

:: Reposition an already-running TrackMania window to (0, 0) 958x488
scripts\windows\launch_trackmania.cmd -RepositionOnly

:: Run only the Windows worker when Server + Trainer run in WSL2
scripts\windows\train.cmd -Mode WslWorker -PositionGame
```

---

## Manual Setup (Step-by-Step Reference)

### 1. Install TrackMania 2020

Install from Steam, Epic, or Ubisoft Store. Free Starter Access is sufficient.

### 2. Install OpenPlanet

1. Install [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe)
2. Download from [openplanet.dev](https://openplanet.dev/) and run the installer
3. Launch TM2020, press **F3** to confirm OpenPlanet loads

### 3. Install Python and the project

```powershell
# Install Python 3.10+ from python.org (check "Add to PATH")

git clone https://github.com/opentreecz/trackmania-ghost-ai.git
cd trackmania-ghost-ai

python -m venv .venv
.venv\Scripts\activate

pip install -e ".[dev]"
```

### 4. Initialise tmrl

```powershell
python -m tmrl --install
```

This creates `%USERPROFILE%\TmrlData\` and installs the **ViGEmBus** virtual
gamepad driver (accept the driver installation prompt).

### 5. Copy the tmrl plugin and maps

```powershell
copy "%USERPROFILE%\TmrlData\resources\Plugins\TMRL_GrabData.op" ^
     "%USERPROFILE%\OpenplanetNext\Plugins\"

copy "%USERPROFILE%\TmrlData\resources\tmrl-test.Map.Gbx" ^
     "%USERPROFILE%\Documents\Trackmania\Maps\My Maps\"
copy "%USERPROFILE%\TmrlData\resources\tmrl-train.Map.Gbx" ^
     "%USERPROFILE%\Documents\Trackmania\Maps\My Maps\"
```

### 6. Configure the game window

1. Launch TM2020 and load the `tmrl-test` map
2. Settings > Graphics > Display > **Windowed**
3. Settings > Graphics: lowest quality and a **30 FPS** limit, so the game
   leaves enough CPU for the screenshots, LIDAR and the AI (otherwise the
   worker floods the console with `Time-step timed out` warnings)
4. Resize to **958 x 488** pixels
5. Position at the **top-left corner** of your screen
6. Press `3` for cockpit view
7. Press `Alt+C` to hide the car
8. Press **F3** > Developer > reload TMRL Grab Data plugin

### 7. Record your own driving (optional)

See [Human driving and assisted learning](15-human-driving.md) for a complete
practice session, including F8 corrections, training and evaluation.

Stop any training worker first. Use the same map for the reward trajectory,
demonstrations and training. If `TmrlData\reward\reward.pkl` is for a different
map, run `.\scripts\windows\start_all.ps1 -Action RecordReward` once and drive
the center line to the finish. This replaces the reference route. Record it
**before** your demos: the recorder matches laps by the contents of that file,
not by the map name.

```powershell
.\scripts\windows\start_all.ps1 -Action RecordDemo
```

Follow the checklist, press Enter, then wait for the automatic restart. Drive
with your own controller (recommended for analog steering) or keyboard.
The virtual controller handles resets. Check `Your input` for gas, brake and
steering. Drive through the finish without manually respawning. Wait for
`Saved lap` before pressing Ctrl+C in PowerShell. You can keep driving laps;
unfinished attempts and laps with no gas input are discarded. A finished lap
can still contain mistakes: move unwanted `lap-*.npz` files out of
`$HOME\TmrlData\demos` before training.

```powershell
Get-ChildItem "$HOME\TmrlData\demos\lap-*.npz"
.\scripts\windows\start_all.ps1 -Mode Split
```

Look for `Assisted replay: 128 human + 128 AI per batch` in Trainer (a resumed
run shows its current split). Matching
laps and corrections live in a separate checkpointed pool. New files load at
trainer startup. Deleting files doesn't undo a previous import. Without demos,
training uses only AI data. The default 1,000-sample startup threshold counts
online experience, not demonstrations.

`demos.human_fraction: 0.5` controls the split at the start; it shrinks to
`human_fraction_final: 0.1` over the AI's first `human_decay_steps: 200000`
driven steps. New runs with demos start with
200 supervised updates (`pretrain_steps`). After the critic warm-up the actor
also practices the human examples during SAC (`imitation_weight`). Set either
to zero to disable that part. `use_in_training: false` pauses human sampling
without removing stored demonstrations. Older checkpoints that already merged
human laps into online replay retain that mixed history.

To teach corrections, stop the training processes and run:

```powershell
.\scripts\windows\start_all.ps1 -Action Assist
```

The latest trainer policy drives, falling back to worker then pretrained weights.
Keep your physical controls neutral until you hold **F8**. While held, the
virtual gamepad goes neutral and you drive. Center controls before releasing
F8. Only takeover frames are teaching targets; surrounding frames supply
history. Wait for `Saved assistance` at episode end, then Ctrl+C. Corrections
can be saved even without a finish. Restart training on the same map and run
name to import them. This is a separate session, not simultaneous training.

Use a new `run.name` in `configs\training.yaml` for a new track or to start
from the pretrained LIDAR actor instead of resuming an old checkpoint.
On a new pretrained run the critics learn for 5,000 SAC updates before the actor
resumes learning. To stop, press Ctrl+C once in Trainer and wait for `Saved training
progress`, then stop Worker and Server. Mid-epoch saves retain updates and
replay, but the epoch's round counter restarts on resume.

### 8. Train

```powershell
tm-train --config configs\training.yaml --verbose
```

Click the TM2020 window immediately after starting.

---

## WSL2 Hybrid Setup (Worker on Windows, Trainer on WSL2)

This gives you Linux GPU training while the game runs natively on Windows.

### Windows side (worker)

Follow steps 1-6 above. Then run only the worker:

```powershell
tm-worker --config configs\training.yaml
```

### WSL2 side (server + trainer)

```bash
# In WSL2 terminal
cd /mnt/c/Users/YourName/git/trackmania-ghost-ai

# Install CUDA toolkit in WSL2 (if NVIDIA GPU)
# Follow: https://docs.nvidia.com/cuda/wsl-user-guide/

pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Run server + trainer
tm-server --config configs/training.yaml &
tm-train --config configs/training.yaml
```

Network: WSL2 and Windows share `localhost`, so the default
`server_ip: "127.0.0.1"` works without changes.

---

## Troubleshooting (Windows-Specific)

| Problem                          | Solution                                          |
|----------------------------------|---------------------------------------------------|
| `CERTIFICATE_VERIFY_FAILED` during `python -m tmrl --install` | Re-run `scripts\windows\setup.cmd`; it falls back to downloading TMRL resources with Windows networking. If it still fails, install/update your Windows root certificates or manually download `https://github.com/trackmania-rl/tmrl/releases/download/v0.6.0/resources.zip` and extract it to `%USERPROFILE%\TmrlData\`. |
| ViGEmBus install fails           | Download manually from [github.com/ViGEm/ViGEmBus/releases](https://github.com/ViGEm/ViGEmBus/releases) |
| `VIGEM_ERROR_TARGET_NOT_PLUGGED_IN` when training starts | ViGEmBus is installed, but Windows cannot start the virtual Xbox 360 controller, usually because the Xbox 360 controller driver (`xusb22`) is missing. Windows Server does not ship it: install Microsoft's Xbox 360 controller driver (see [ViGEmBus#85](https://github.com/nefarius/ViGEmBus/issues/85)). On Windows 10/11: reboot, check that Device Manager shows exactly one *Nefarius Virtual Gamepad Emulation Bus*, then uninstall ViGEmBus, reboot and install 1.22.0 from [github.com/nefarius/ViGEmBus/releases](https://github.com/nefarius/ViGEmBus/releases). `scripts\windows\check_env.cmd` tests this. |
| `DLL load failed: win32gui`      | `conda install pywin32` or `pip install pywin32`  |
| OpenPlanet missing after update  | Reinstall OpenPlanet (TM2020 updates break it)    |
| Window not at top-left           | Drag to corner, or use `Win+Left` then `Win+Up`  |
| Game window loses focus          | Click TM2020 window after starting the worker     |
| Worker logs `No data from TrackMania for 10 s` (TMRL's own tools: `OpenPlanet stopped sending data since more than 10.0s`) | The TMRL Grab Data plugin only sends while the car is on a loaded map. Load the map; if the Openplanet log (**F3** > Openplanet > Log) shows an error, reload the plugin (**F3** > Developer > (Re)load plugin > TMRL Grab Data). The worker waits, reconnects and restarts the episode by itself. |
| Antivirus blocks vgamepad        | Add an exception for the ViGEmBus driver          |
