# Optional realtime execution

Tasks use synchronous execution by default. A task can explicitly opt into
realtime execution in its own `cfg/task_config.yaml`:

```yaml
execution_mode: realtime
num_parallel_envs: 1
obs_mode: decision
engine_para:
  time_scale: 1.0
  capture_frame_rate: 0
realtime:
  transport_interval_seconds: 0.1
  max_episode_sim_seconds: 60
```

Choose the episode deadline for the task's mechanic; 60 seconds is an example.
The ordinary realtime transport interval may be omitted to use 0.1 simulation
seconds, and must be between 0.02 and 1 second. The deadline must be a finite positive value
in the effective configuration. Time spent waiting for the model counts
toward the deadline. Effective YAML/JSON materializes the interval default;
the immutable `config.yaml.bak` is unchanged.

Version 1 requires one sub-environment per Unity process, decision observations,
one-timescale execution, and no initial-observation warmup. Unsupported settings
fail explicitly. Existing synchronous tasks and their action transport retain
their previous behavior. The legacy `direct_env.EnvWrapper` supports sync only;
use `ArkEnv` or `ArkSubEnv` for realtime tasks.
Set `capture_interval: 0` and
`env_wrapper_cfg.video_frame_selection: on_demand` to retain actual realtime
camera samples and open them through the existing SimpleAgent record tools.
[On-demand frame selection](transition-observations.md)

## Vision-only fast policy cadence

For a task that advertises vision-only fast policy, explicitly select
`task_params.fast_policy_input: vision_only`, the supported
`realtime.fast_policy_version` (1 or 2) and `eval.fast_policy: true`. This
profile defaults to 0.2 simulated seconds (5 Hz). If an evaluation override
selects vision-only input, an explicit interval in that override can select
another cadence, such as `transport_interval_seconds: 0.1` for 10 Hz. An
authored vision-only task may also set its own interval. Existing ordinary
realtime and structured fast-policy configurations keep their cadence.

The local fast-policy worker receives the latest authorized RGB snapshot and
simulation timestamp/sequence. Its callback is serial; skipped sequence
numbers indicate discarded intermediate observations. The worker's local IPC
and callback have a 120 ms wall-clock deadline. A returned action also has a
simulation-time freshness window, limited to two transport intervals, the
Player's advertised physics-tick bound, and the remaining delegation budget.
For a 5 ms physics step and the current 50-tick bound, the 5 Hz window is at
most 250 simulated ms. These limits do not guarantee a frame-to-action latency.

A published-program `run_controller` can select multiple ordinary Func
actions, one in flight at a time. During an action, the environment advances
and the visual callback pauses until the actual action completion. Choose
short physical actions for frequent feedback and measure the complete action
cycle. Developers working in the AgentArk Unity project can find the full
application, task-scope and validation contract in its
`docs/realtime-fast-policy.md` (Visual sampling, deadlines and action completion).

## Run a synchronous video task in realtime

For a task that supports realtime control, keep its authored configuration as
the synchronous default. Copy
[`player_feedback.example.yaml`](../config/ark_env/player_feedback.example.yaml)
to a local evaluation configuration and merge the following fields into that
copy. Set the case's `task_name` to the exported task folder and choose a
simulation deadline for that task.

```yaml
env_cfg:
  env_config_overrides:
    override_by_task: true
    execution_mode: realtime
    num_parallel_envs: 1
    obs_mode: decision
    capture_interval: 0
    engine_para:
      time_scale: 1.0
      capture_frame_rate: 0
    realtime:
      transport_interval_seconds: 0.1
      max_episode_sim_seconds: 120
    env_wrapper_cfg:
      video_frame_selection: on_demand
      initial_observation:
        enabled: false
eval:
  cases:
    - case_id: spatula-realtime-107
      task_name: SpatulaFlipServe
      group_seed: 107
      env_id: 0
```

Run the copied configuration with
`python -m agent_ark.ark_eval.run_api_agent --config realtime.yaml`.
The override applies to every case in that file. Use a separate evaluation
configuration for synchronous cases, where `video_frame_selection` and
`capture_interval` come from the authored task. For programmatic evaluation,
pass the same `env_config_overrides` mapping to `ArkEnv`.

Both variants materialize `config.yaml` and `config.json` from the immutable
Mods baseline plus the selected task configuration and local overrides. Check
that the files parse to the same configuration and that `config.yaml.bak`
retains its hash. Static attempt references configured through
`attempt_initial_images` can still load in realtime.

An exported task can provide a ready-to-use `cfg/realtime_profile.yaml`.
Load that file as the `env_config_overrides` mapping for an opt-in run. The
regular `cfg/task_config.yaml` remains the default. The profile specifies
the allowed observation transport and a suitable realtime episode budget.
The task module implements its own continuous stepping. This is important
for private Unity `PhysicsScene` instances, which advance only when task code
simulates them.

## Existing Python API

`reset()` and `step()` keep their signatures and return shapes:

```python
obs, info = env.reset(task_name=task_name, group_seed=seed)
while True:
    observed = obs[0]["realtime"]
    actions = model(obs)  # Unity continues running during this call.
    obs, reward, done, info = env.step(actions, info={
        "expected_epoch": observed["episode_epoch"],
        "observation_seq": observed["observation_seq"],
    })
    if done["__all__"]:
        break
```

The built-in API/Codex evaluation runner forwards these observation identifiers
automatically. Realtime metadata is retained even when `only_return_messages`
is enabled. Each model-visible observation also includes a simulation timestamp
and a reminder that the world continues running during inference.

When realtime sampling is enabled, `env.observe_realtime(seconds=...)` can
collect camera samples while the simulation runs. Use a zero duration for the
latest view or a positive duration for a forward interval of simulation time.
This call submits no action and leaves reward delivery to `step()`.
[Python interface](transition-observations.md#live-realtime-observation)

Only one foreground caller may use an environment's reset/step/close API at a
time. A background worker exclusively owns Unity communication, maintains the
latest image snapshot and optional camera history, and accumulates rewards and
bounded feedback until the foreground consumes them. A communication tick does not consume a model action
or advance task RNG. `step()` waits until its command has been processed, or
returns a terminal result that occurred before the command could be applied.
Command acceptance does not mean that a trajectory has completed.

## Actions, terminal states, and resets

No new command means maintaining the task's existing controller state. Source
is not repeatedly submitted. Task authors must define whether commands are
accepted while another action runs; busy rejections are observable. Code tasks
retain their existing `stop_at_step_boundary` / `keep_until_exit` policies and
the single Code Runtime ABI. Transport snapshots do not trigger logical Code
action boundaries.

An episode may terminate during inference. Its terminal image, reward, and
metadata are retained; the late command is discarded. The worker never resets
an attempt automatically. `ArkEnv` performs its existing attempt progression
only when the foreground consumes that terminal result. Success classification
uses the terminal reward rather than the sum of intervening shaping rewards.

Every episode has an opaque `episode_epoch`. An explicitly supplied old
`expected_epoch` raises `ValueError` before sending anything to Unity. Without
identifiers, a bare action string created before an explicit reset cannot be
distinguished from a new action string. Custom clients with deferred actions
must preserve and forward the identifiers from the observation that produced
the action. A timed-out worker is unusable for further reset/step calls; only
owner-thread cleanup is allowed.

## Timing and compatibility

Realtime protocol v1 requires a newly built compatible base Player. A Player
that does not publish the protocol handshake is rejected. Installing a new
task configuration alone cannot upgrade an old Player.

This backend continuously drives the existing ML-Agents request/reply protocol.
It removes waits for model inference, while short communication, image encoding,
and main-thread action compilation pauses remain possible. One-timescale
configuration does not guarantee exact wall-clock pacing under load.

Observation metadata includes simulation tick/time, observation sequence,
logical action count, command processing status, and the last command's actual
application tick/time. Python adds local monotonic receipt/delivery timestamps
and the submitted command's observation reference. These fields are saved in
trajectory records.

## Replay recorded action timing

Evaluations automatically save the exact actions and dispatch schedule in
the result JSONL for eligible single-agent realtime runs with a v1 Player
timing handshake at reset and no loaded history prefix. Version 1 records
ordinary steps. Version 2 records the transport exchanges and delivered
results for supported fast-policy Func rollouts starting at attempt 1, including
multiple action deliveries under a single controller call. Omit
`eval.record_realtime_replay` to record eligible cases automatically. Set
it to `false` to disable recording or `true` to require support. Synchronous
cases keep their existing defaults.

For a separate compact, image-free copy, set `eval.realtime_replay_output_path`.
Recording is independent of Env history image retention. Set
`replay.realtime: true` to replay a recorded case from either JSONL against the
same Player, task and effective configuration. Replay verifies dispatch timing,
command receipts, rewards and attempt/reset transitions without a model call.
Fast-policy replay needs neither the original policy nor its observation
images. Physics and emulator state can still diverge beyond the recorded checks.
Older action-only records lack dispatch timing.
[Realtime replay setup](evaluation-guide.md#realtime-action-replay)
