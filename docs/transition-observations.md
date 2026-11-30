# Python transition observations

Use `ArkEnv.step_with_video` to get the decision camera views and optional footage alongside the ordinary step result. A call submits one environment step through the same path as `ArkEnv.step`. Any attempt auto-reset still happens under the usual rollout policy.

```python
result = env.step_with_video(
    actions,
    video='frames',
    camera_ids=[1, 0],
    frame_stride=2,
)

obs, reward, done, info = result.obs, result.reward, result.done, result.info
transition = result.transitions[0]  # Unity agent ID
final_image = transition.last[1]    # PIL image from camera 1
png_frames = transition.frames.get(1, ())
```

`transitions` is keyed by Unity agent ID. Each available observation has its action-producing `attempt` and `step`, both 1-based. `last` contains independent copies of the actual final decision or terminal images. When an attempt auto-resets, `result.obs` contains the new attempt's initial observation and `transition.last` still shows the completed attempt. An empty action or script error may have a final image and no footage. During a parallel step, an agent without a new observation has no transition entry.

Each product is keyed by zero-based camera ID, in the order of `camera_ids` when supplied. The default includes all available cameras. `frame_stride` samples the archived PNGs chronologically, starting with the first and retaining the last available sample. The actual final images in `last` are independently available at any stride.

| `video` | Products |
| --- | --- |
| `'none'` | Final images only |
| `'frames'` | Final images and the original, ordered PNG bytes |
| `'mp4'` | Final images and MP4 bytes per camera |
| `'both'` | Final images, ordered PNG bytes, and MP4 bytes per camera |

Footage requires `env_wrapper_cfg.video_frame_selection: on_demand`. Synchronous tasks use `obs_mode: video` and a positive integer `capture_interval`. Their Unity archive contains ordered captures without timestamps and is subject to the transport's frame and byte limits. Realtime tasks use `obs_mode: decision` and integer `capture_interval: 0`. The Python worker retains the camera samples it receives with each existing realtime exchange. Tasks with ordinary decision images can still return `last` without footage. The legacy `transition_only` mode omits decision images, so `step_with_video` rejects it before stepping.

In realtime, `transition.kind` is `'realtime_window'` when an archive is present. The window covers available samples after the previous delivered decision through the current command acknowledgement or terminal observation. Motion may come from an earlier command or the environment's own dynamics during inference. The newly acknowledged command can still be in progress. `transition.timeline` maps each camera to the ordered `observation_seq`, `simulation_time_seconds`, and `simulation_tick` for its samples. It uses the same camera filter and stride as `frames`. The worker retains a bounded sample of early motion and a rolling recent history. `history_truncated` indicates that the full sequence of transport samples could not be retained or returned within those limits.

MP4 output uses FFmpeg with `libx264`, on `PATH` or named by `AGENTARK_FFMPEG`. `playback_fps` sets the encoded playback rate from 1 to 60 and defaults to 12. This value is independent of Unity's capture cadence. Encoding limits cover elapsed time, pixel count, and output bytes. If an encoder fails after the action finishes, the completed step result stays available and `transition.video_errors` contains a status for each affected camera. `video='both'` also preserves the PNGs in that case.

`ArkEnv.step` still returns `(obs, reward, done, info)`. `take_transition_frames()` remains a one-shot read of the latest unfiltered archive. The products returned by `step_with_video` can be retained across later calls to `step`, `reset`, or `close`.

## Live realtime observation

```python
opened = env.observe_realtime(seconds=1.0, camera_ids=[0], video='frames')
live_view = opened.transitions[0].last[0]
observed = opened.realtime
obs, reward, done, info = env.step(actions, info={
    'expected_epoch': observed['episode_epoch'],
    'observation_seq': observed['observation_seq'],
})
```

`observe_realtime` requires a realtime episode with `on_demand` enabled. It returns the raw camera observation map in `opened.obs`, the actual observation token in `opened.realtime`, and filtered visual products in `opened.transitions`. Use `seconds=0` for the latest camera sample. A positive value collects a forward interval of simulation time or stops at the episode's terminal observation, whichever comes first. The last view and sample timestamps report the actual interval observed. Each transition's attempt and step are labeled at the start of the read. The same camera, sampling, and video options are available as for `step_with_video`.

The observation read submits no action, consumes no reward, and leaves the archive cursor and default action token unchanged. The simulation keeps running. A reset, close, or transport fault can interrupt a read. The worker's existing wall-time wait limit applies when the requested simulation interval takes longer to arrive. Clients that issue an action based on a specific live view can forward the token shown above to preserve its provenance.

## SimpleAgent frame selection

The evaluator exposes `view_transition` when the effective task configuration uses `on_demand` and the SimpleAgent file tools are enabled. The next decision receives its usual camera views plus a text index of the available footage. In realtime that index describes an observation window. The tool reads the same workspace records as `list_files` and `view_image`.

```json
{
  "record_id": "transition-a000002-s000045",
  "camera_ids": [0, 1],
  "indices": [2, 6, 11],
  "format": "contact_sheet"
}
```

Use `first`, `last`, and `samples` to sample a range. Use `format: "frames"` to retrieve original PNGs. A contact sheet holds up to 12 labeled tiles and uses one image from the tool budget. Original images each use one image from that budget. The default is four tool images per environment decision. All these reads leave the step counter unchanged. Each camera numbers captures in chronological order. Realtime tool results include the actual simulation times for selected images, including times printed on a contact sheet.

Recent action clips share the existing bounded workspace. One bounded terminal slot keeps the final clip readable at the end of the rollout, even when the regular record quota is full. To enable read-only Codex feedback after an on-demand SimpleAgent rollout, set the model's `player_feedback: {enabled: true, transition_review: true}`. Enable `simple_agent.tools` and multimodal trajectory saving with images. The feedback request can inspect records and has no action tool.

## Saved evaluation trajectories

Image-enabled `eval.trajectory_save` outputs can contain a `terminal_transition_records` field for the final recorded step. Each entry includes the original zero-based evaluator `turn_index`, the `agent_id`, the producing `attempt` and `step`, and a `cameras` map of ordered PNGs. Realtime entries also keep `kind`, `timeline`, and `history_truncated`. The JSONL reader returns camera keys as strings and PNG data as bytes. Prefix exports include a terminal clip only when its producing attempt is within the exported history prefix. Model requests and tool-opened images have their own trace.
