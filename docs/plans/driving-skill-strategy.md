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
6. **Slow credit assignment.** One-step TD moves a crash's cost back one
   step (0.05 s) per update, so the steering that caused it learns late.
7. **Getting stuck is free.** TMRL ends a no-progress episode as terminal,
   i.e. with value 0. With wall and backward penalties, stopping at a wall can
   look better than driving through a hard section.
8. **Fragile critics.** They see raw LIDAR pixels and plugin speeds, and the
   `critic` settings in the config were ignored (critics copied the actor's).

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
  of human transitions, and AI replay for the rest. The human share shrinks
  over time (see "Learning mostly from itself" below).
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

### 5. Learn more from the same driving (critics and the SAC update)
- **N-step returns** (`algorithm.n_step`, default 3): each replay row sums
  the shaped rewards of the next n steps (discounted, cut at the episode's
  end) and bootstraps from the n-th observation. Crash and wall costs reach
  the causing action n times faster. The memory folds rows when it samples,
  so this works for old checkpoints and recorded laps too and follows the
  config file on resume; `n_step: 1` is plain SAC. Every replay step is still
  shaped individually, and n-step rows never cross an episode boundary.
- **Failure penalty** (`reward.failure_penalty`, default 5): a terminal step
  that did not reach the finish (TMRL's no-progress stop, or
  `crash_ends_episode`) costs this once. A terminal step earning at least 10
  counts as a finish (TMRL's bonus is 100).
- **LayerNorm critics** (`algorithm.critic.layer_norm`, new runs): as in
  RLPD (online RL with 50/50 prior data), normalised critic layers keep value
  estimates stable on raw inputs. The critics now use `algorithm.critic`'s
  own sizes and activation. The actor is unchanged, so TMRL's pretrained
  driver still loads.
- **Scaled critic inputs** (`algorithm.critic.scale_inputs`, new runs):
  speed (km/h) and LIDAR distances (pixels) are divided by 100 before the
  critics see them. Raw, they are about 100 times the size of the actions, so
  a new critic's Q barely depends on the action and the actor gets almost no
  direction. On a toy steering task with realistic input sizes, the actor's
  error after 3,000 updates fell from 0.54 to 0.33 (mean of 3 seeds).
- **One actor step per update**: the Q-filtered imitation term joins the SAC
  actor loss, scaled by the size of the values (as in TD3+BC), so
  `imitation_weight` keeps its meaning as values grow. During the actor
  warm-up only the critics train: no actor backward pass and no stale Adam
  moments when it ends.
- **Imitation pretraining that changes something**: `demos.pretrain_lr`
  (1e-4) instead of the actor's SAC rate (1e-5), which barely moved a
  pretrained actor in 200 steps.
- **Batch sampling** (`steps.py`): TMRL builds every sampled transition
  separately in Python, about 30 ms per 256-row batch. That capped the
  trainer at roughly 25 updates per second, while the default
  `max_training_steps_per_env_step: 4` asks for 80 at 20 Hz, so in practice
  each driven step was learned from about once instead of four times. The
  replay and the lap pools now keep their steps as contiguous NumPy arrays
  and gather a whole batch, n-step returns and shaping included, with array
  indexing: about 1.7 ms per batch at n=3, roughly 18x faster.
  - Rows are identical to TMRL's `get_transition`, including the random move
    away from an episode's first step and the history padding after a reset;
    a test compares every row with TMRL's in both LIDAR modes.
  - The online arrays follow TMRL's lists: new rows are written into
    preallocated space and evicted ones only move a start offset (0.04 s per
    1,000 new steps with a full million in replay). They are not saved in the
    checkpoint; a resumed run rebuilds them once on its first batch (6-8 s for
    a million steps).
  - The lap pools join their laps into one array set after every lap is added
    or evicted.
- **Recent experience first** (`memory.recent_fraction` 0.25,
  `memory.recent_steps` 100,000): with a million steps in replay, uniform
  sampling shows the current policy's newest driving in only one row in a
  million per step, and most rows come from a much worse driver hours ago. A
  quarter of the AI's rows now come from its newest 100,000 steps (about 80
  minutes at 20 Hz), so new mistakes and new lines are learned within
  minutes, while the rest of the batch still covers the whole replay and
  keeps old corners from being forgotten. Expert rows are not affected.
- **Gradient clipping** (`algorithm.grad_clip` 10): the critic and actor
  updates are limited to a gradient norm of 10. Typical norms are about 2;
  the limit only acts on rare spikes, such as the first finish bonus (100)
  or a failure penalty meeting a stale target, which could otherwise throw
  the networks off. The trainer reports `grad_norm_critic` and
  `grad_norm_actor` (before clipping).
- **Mirrored experience** (`memory.mirror_fraction` 0.25, `steps.py`
  `mirror_rows`): TMRL's 19 LIDAR beams are cast every 10 degrees from 90 to
  270, symmetric around straight ahead, from the centre of the screen, and
  the car handles the same turning left or right. So a step mirrored left to
  right (every LIDAR frame reversed, the steering of the action and of the
  action history negated) is one the car could have driven on the mirrored
  road, with the same progress reward and the same crash, wall and zig-zag
  costs. A quarter of every batch, expert rows included, is mirrored. The
  critics see a right-hand corner's lesson applied to left-hand ones too, and
  a track with few left turns still teaches them.
  - TM20LIDAR only: in TM20LIDARPROGRESS the observation includes the
    position on the track, where a mirrored corner would contradict the real
    one.
  - Sampling cost: well under 1 ms per batch.
- **Learning mostly from itself** (`demos.human_fraction_final` 0.1,
  `demos.human_decay_steps` 200,000): with recorded laps, 50% of every batch
  used to be human driving and 20% elite laps, forever, so even after days the
  AI's own driving, where its current mistakes are, filled only 30% of a
  batch. The human share now falls linearly with the steps the AI has driven
  (TMRL's replay ids count every step ever added, so this survives eviction
  and resumes), from 50% to 10% after about 2.8 hours. The AI's share grows
  from 30% to 70%. The remaining human rows keep the Q-filtered imitation
  and the critics' knowledge of your lines alive. A resumed run counts the
  steps it has already driven, so a long-running one moves to 10% at once.
- These settings follow the config file, also for resumed runs, and do not
  change a run's settings fingerprint.

### Safeguards for long runs
- **Broken numbers never reach the networks.** Rows with a non-finite
  observation, action, reward or discount (a glitched frame, say) are dropped
  from the batch before the update (`dropped_rows` in the statistics). A
  critic or actor update whose loss or gradient norm is still not finite,
  for example because the critics diverged, is skipped instead of applied.
  One NaN step used to make every weight NaN, and the next timed save wrote
  that into the checkpoint, losing the whole run. The trainer warns on the
  first skip and every 100th after it. `grad_norm_critic` and
  `grad_norm_actor` are now reported also with `grad_clip: 0`.
- **A time limit the AI can beat.** The worker measures the reward route
  (`TmrlData/reward/reward.pkl`, points 0.1 m apart) and warns when
  `environment.rtgym.ep_max_length` only allows finishing above an average
  of 100 km/h, a speed a learning AI rarely reaches. Episodes that always
  stop at the time limit never earn the finish bonus or an elite lap, so the
  AI could not learn to finish at all. The warning gives the
  `ep_max_length` that allows 100 km/h.

## Expected effect and how to verify

| Goal | Check |
|---|---|
| Clean start | the first 20 steps show `gas 1.00 brake 0.00`; no rocking |
| Fewer wall hits | `crashes` column in the episode CSV falls over time |
| Ideal path found | trainer logs `New elite lap`; `<run>_best.json` appears |
| Faster and faster | elite lap times and `best` time decrease; `tm-evaluate --weights best` |

Monitoring: the trainer's statistics include `imitation_accepted`, the share
of example rows the Q-filter still imitates. It falls as the AI overtakes its
examples. `q_mean` and `backup_mean` should rise slowly and stay close to each
other; `entropy` shows how random the policy still is. `grad_norm_critic`
staying above `grad_clip` most of the time means the critic learning rate is
too high for the reward scale.

Tuning: if the AI becomes timid (brakes everywhere), lower `wall_penalty`
and `crash_penalty`. If it drives recklessly into dead ends, raise
`failure_penalty`. If it still scrapes walls, raise `wall_distance` a little.
If the crash count stays 0 although it hits walls, lower `crash_speed_drop`.

## Implementation map

| Piece | File |
|---|---|
| Shaping and crash detection | `src/trackmania_ghost_ai/shaping.py` |
| Launch assist, crash info/termination, time-limit check | `src/trackmania_ghost_ai/environment.py` |
| Elite lap pool and disk store | `src/trackmania_ghost_ai/elite.py` |
| Mixed sampling and shaping in replay, TMRL list mirror | `src/trackmania_ghost_ai/memory.py` |
| SAC update: n-step backup, warm-up, gradient clipping, Q-filtered imitation, new-run/resume wiring | `src/trackmania_ghost_ai/training.py` |
| N-step rows, batch gathering and shaping, mirroring | `src/trackmania_ghost_ai/steps.py`, `src/trackmania_ghost_ai/demos.py` (`step_arrays`) |
| LayerNorm critics, critic settings | `src/trackmania_ghost_ai/models.py`, `src/trackmania_ghost_ai/agent.py` |
| Best-lap driver and episode log | `src/trackmania_ghost_ai/progress.py` |
| Settings | `configs/training.yaml`, `src/trackmania_ghost_ai/config.py` |
