# Strategy: safer starts, fewer wall hits, faster laps

Status: implemented (see "Implementation map" below).

## What the AI learns from today (TMRL 0.7.1, observed in its source)

| Signal | Where | Effect |
|---|---|---|
| Progress reward | `RewardFunction.compute_reward` | `(new_index - old_index) / 100`; route points are 0.1 m apart, so 1 reward per 10 m |
| Finish bonus | `TM2020InterfaceLidar.get_obs_rew_terminated_info` | `+100` (`END_OF_TRACK`) and `terminated=True` |
| No progress | `RewardFunction` | after 70 steps, 10 steps without progress end the episode (`terminated=True`) |
| Backward driving | this project (`backward_penalty`) | losing route points costs the same as gaining them pays |
| Walls | nothing | a wall hit is only "seen" later as lost progress |

Observation: speed (raw plugin `CSmScriptPlayer.Speed`), 4 frames of 19 LIDAR
distances in pixels (beam 0 right, 9 straight ahead, 18 left) and the last two
actions. Action: `[gas, brake, steer]`.

## Diagnosis

1. **Start struggle / back-and-forth.** At a standstill the policy is noisy:
   brake is blocked below `brake_min_speed`, so gas and brake alternate around
   that speed and the car rocks forward/back or zig-zags. The first second of
   every episode is spent on states that all look alike (speed 0, same LIDAR).
2. **Wall hits are free.** Nothing in the reward says "this was a crash". The
   critic must discover the cost through lost progress many steps later, while
   `alpha`/discounting blur it. The AI therefore keeps scraping walls.
3. **No memory of success.** A finished lap is just more replay data. It is
   diluted by thousands of crash samples, and nothing keeps the best line.
4. **Imitation never stops pulling.** Human examples are imitated with a fixed
   weight even where the AI already found a better action, which limits speed.
5. **Progress is not saved as a result.** Only "latest" weights exist; there is
   no "best lap" driver, lap time or per-episode history to compare runs.

## Strategy

### 1. Calm, consistent launch (environment)
- `environment.launch_steps` (default 20 = 1 s): the AI's first steps after a
  reset get full gas and no brake; steering stays with the policy. Every
  episode starts the same, rolling, so learning starts in useful states.
- Human driving and F8 takeover are never overridden.
- The training worker applies the launch and brake rules to the policy's
  action before it steps, so replay stores the control the car actually
  received. Otherwise the critics would learn the effect of "full gas" under
  whatever action the policy happened to output.

### 2. Make wall contact cost something (reward shaping at sampling time)
Shaping is computed in the replay memory from each transition's own
observations, not stored in the replay. So it applies to old checkpoints, to
recorded laps and to elite laps alike, and changing a weight never invalidates
recordings.
- **Crash penalty**: speed lost in one step above `reward.crash_speed_drop`
  is a crash, costing `reward.crash_penalty` times the drop's multiple of the
  threshold (capped at 3x). Braking loses far less speed per step than a wall;
  while the step's action brakes, twice the drop is needed. Reversing counts
  as standing still, so a bounce counts in full. Speeds are the plugin's raw
  values (the same units as `brake_min_speed`).
- **Wall proximity**: when the closest LIDAR beam is below
  `reward.wall_distance` pixels, the step costs up to `reward.wall_penalty`
  (linear: 0 at the threshold, full when touching).
- **Steering jerk**: `reward.steer_change_penalty * |steer_t - steer_t-1|`
  discourages zig-zag, which is a common cause of wall hits.
- Optional strict mode `reward.crash_ends_episode`: a detected crash after the
  launch ends the episode (terminal), cutting off useless post-crash samples.

### 3. Find an ideal line, then make it faster (elite laps + Q-filter)
- The trainer watches incoming episodes. Every AI lap that **finishes** is a
  candidate; the `elite.max_laps` fastest are kept in the checkpoint and saved
  to `TmrlData/elite/elite-*.npz`. A faster lap replaces the slowest one,
  in memory and on disk. Laps of other routes or settings in that folder are
  ignored, so one folder serves all maps.
- Each batch mixes `elite.fraction` of elite transitions, `demos.human_fraction`
  of human transitions, and AI replay for the rest.
- The actor imitates elite and human actions **only where the critics rate
  them better than the actor's own action** (Q-filter). Once the AI finds a
  faster action, imitation of the old one stops. Combined with discounting
  (gamma 0.995: finishing 1 s earlier is worth ~10% more of the +100 finish
  bonus) this ratchets lap times down.
- A new run on the same route starts with the elite laps already found
  (imitation pre-training uses human and elite laps).

### 4. Save achieved learning as results
- The worker saves the driver of every new best finished lap as
  `weights/<run>_best.tmod` with `<run>_best.json` (time, steps, crashes).
  `tm-evaluate --weights best` drives with it.
- Every episode is appended to `TmrlData/stats/<run>_episodes.csv`
  (kind, finished, time, track reward, crashes) for comparison over time.
- Checkpoints keep elite laps and their sampler state; resuming continues.

## Expected effect and how to verify

| Goal | Check |
|---|---|
| Clean start | the first 20 steps show `gas 1.00 brake 0.00`; no rocking |
| Fewer wall hits | `crashes` column in the episode CSV falls over time |
| Ideal path found | trainer logs `New elite lap`; `<run>_best.json` appears |
| Faster and faster | elite lap times and `best` time decrease; `tm-evaluate --weights best` |

Monitoring: the trainer's statistics include `imitation_accepted`, the share
of example rows the Q-filter still imitates. It falls as the AI overtakes its
examples.

Tuning: if the AI becomes timid (brakes everywhere), lower `wall_penalty`
and `crash_penalty`. If it still scrapes walls, raise `wall_distance` a little.
If the crash count stays 0 although it hits walls, lower `crash_speed_drop`.

## Implementation map

| Piece | File |
|---|---|
| Shaping and crash detection | `src/trackmania_ghost_ai/shaping.py` |
| Launch assist, crash info/termination | `src/trackmania_ghost_ai/environment.py` |
| Elite lap pool and disk store | `src/trackmania_ghost_ai/elite.py` |
| Mixed sampling and shaping in replay | `src/trackmania_ghost_ai/memory.py` |
| Q-filtered imitation, new-run/resume wiring | `src/trackmania_ghost_ai/training.py` |
| Best-lap driver and episode log | `src/trackmania_ghost_ai/progress.py` |
| Settings | `configs/training.yaml`, `src/trackmania_ghost_ai/config.py` |
