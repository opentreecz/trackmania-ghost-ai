# Human driving and assisted learning

Use **RecordDemo** to show the AI a complete lap. Use **Assist** to teach a
specific correction while the AI drives. Both save examples for the **next
trainer startup**. The AI does not learn while you are recording.

## Prepare one map

Complete the [Windows setup](09-platform-windows.md). Stop any running training
processes. Open PowerShell in the project folder, for example:

```powershell
cd E:\trackmania-ghost-ai
.\scripts\windows\check_env.ps1
```

Use a plain road map with dark borders, such as `tmrl-test`. Keep Trackmania
windowed at 958×488, use low graphics and cap the game at 30 FPS. Press **3**
for cockpit view, then **Alt+C** to hide the car. Use **F3** to reload TMRL
Grab Data in OpenPlanet and close the overlay.

**RecordReward creates the reference route, not a driving lesson.** If your
current `reward.pkl` already matches the map, skip this command. Otherwise,
back up the old route first, then run:

```powershell
.\scripts\windows\start_all.ps1 -Action RecordReward
```

Drive down the center of the road to the finish. This replaces the reference
route. The trainer checks the file's contents, not the map name. Even recording
the same route again can make previous demonstrations incompatible.

## Record a complete lap

```powershell
.\scripts\windows\start_all.ps1 -Action RecordDemo
```

1. Follow the launcher checklist, press Enter and wait for the automatic restart.
2. Drive normally. A gamepad lets you demonstrate partial steering. The virtual
   controller handles race resets. Check that `Your input` follows your controls.
3. Finish without manually respawning. Wait for `Saved lap`. Keep driving to
   record more laps, or press **Ctrl+C** in PowerShell.
4. Check the files before training:

```powershell
Get-ChildItem "$HOME\TmrlData\demos\lap-*.npz" | Sort-Object LastWriteTime -Descending
```

The recorder targets 20 samples per second. It stores speed, 19 LIDAR distances,
steering, gas, brake and reward. The trainer reconstructs recent observations
and actions from those samples. Unfinished laps and laps without gas input are
discarded. A finished lap can still contain a crash. Move unwanted files out
of the demos folder before the trainer imports them.

## Correct a corner with F8

```powershell
.\scripts\windows\start_all.ps1 -Action Assist
```

The AI uses the trainer's weights, then worker weights or the configured
pretrained driver if the earlier files are missing.

For example, if the AI brakes too late for a left turn, **hold F8 before the
braking point**. The virtual controls go neutral. Brake, turn and accelerate
through the exit. Center the stick and release the pedals before releasing
**F8**. Check for `Driver: YOU` and `Driver: AI` in the console.

Wait for `Saved assistance` at the end of the attempt before pressing **Ctrl+C**.
An attempt with a takeover and gas input can be saved without finishing. Only
takeover samples count as human examples. Surrounding AI samples provide context.
Check the handoff on a straight first; physical controller behavior still needs
in-game verification on Windows.

## Train and verify the split

```powershell
.\scripts\windows\start_all.ps1 -Mode Split
```

Check **Trainer** for `Assisted replay: 128 human + 128 AI per batch` (a resumed
run shows its current split). The
split applies to examples, not to who steers. It changes as the AI drives:
the human share shrinks linearly to `human_fraction_final` (26 rows) over the
AI's first `human_decay_steps` steps (about 2.8 hours), and those rows go to
the AI's own driving. Your laps teach it to drive at first; later it learns
mostly from itself and only refers back to your laps. These are the defaults in
`configs/training.yaml`:

```yaml
demos:
  dir: null
  use_in_training: true
  human_fraction: 0.5
  human_fraction_final: 0.1
  human_decay_steps: 200000
  pretrain_steps: 200
  pretrain_lr: 0.0001
  imitation_weight: 0.1
  q_filter: true
```

New runs with demos start with 200 imitation updates. The default pretrained
driver then stays fixed for 5,000 reinforcement learning updates while the
critics learn to score actions. After warm-up, the driver continues to practice
human examples alongside reinforcement learning. The default startup threshold
still requires 1,000 online samples.

If the split is missing, check the Trainer log for skipped files, the demos
directory, the reward route, LIDAR mode, window size, time step and backward
penalty. Without matching examples in files or the checkpoint, training uses
AI data alone. Older checkpoints may already contain unlabelled human examples
in their online memory. Use a new `run.name` for a clean split.

## Save, resume and evaluate

Press **Ctrl+C once in Trainer**, wait for `Saved training progress`, then stop
Worker and Server. The default also saves every 10 minutes and at epoch ends.
Closing the terminal can lose progress since the last save.

| Under `$HOME\TmrlData` | Purpose |
|---|---|
| `reward\reward.pkl` | Reference route for progress |
| `demos\lap-*.npz` | Reusable recordings and corrections |
| `checkpoints\<run.name>_t.tcpt` | Networks, optimizer state, update counts, online replay and human examples |
| `weights\<run.name>_t.tmod` | Driver for assistance and evaluation |

Run the same Split command with the same map, route and `run.name` to resume.
New recordings load at startup. Previously imported examples remain in the
checkpoint even if you move their files. A mid-epoch resume restarts the round
counter but keeps completed updates. Choose a new run name for another track.

To compare driving without collecting training data, stop training and run:

```powershell
.\scripts\windows\start_all.ps1 -Action Evaluate -Episodes 5
```

Compare finishes and repeated mistakes on the same map. Record corrections
for the corners the AI still misses, then resume the same run.
