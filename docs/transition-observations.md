# Python transition observations

Use `ArkEnv.step_with_video` to get the final camera views and optional action footage alongside the ordinary step result. A call submits one environment step through the same path as `ArkEnv.step`. Any attempt auto-reset still happens under the usual rollout policy.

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

Footage requires a synchronous task configured with `obs_mode: video` and `env_wrapper_cfg.video_frame_selection: on_demand`. Unity captures the task's cameras at its configured `capture_interval`; camera selection and stride filter the existing archive in Python. The archive can already be sampled by the transport's per-camera frame and per-step byte limits. The archive contains no capture timestamps. Tasks with ordinary decision images can still return `last` without footage. The legacy `transition_only` mode omits decision images, so `step_with_video` rejects it before stepping.

MP4 output uses FFmpeg with `libx264`, on `PATH` or named by `AGENTARK_FFMPEG`. `playback_fps` sets the encoded playback rate from 1 to 60 and defaults to 12. This value is independent of Unity's capture cadence. Encoding limits cover elapsed time, pixel count, and output bytes. If an encoder fails after the action finishes, the completed step result stays available and `transition.video_errors` contains a status for each affected camera. `video='both'` also preserves the PNGs in that case.

`ArkEnv.step` still returns `(obs, reward, done, info)`. `take_transition_frames()` remains a one-shot read of the unfiltered, latest action archive. The products returned by `step_with_video` can be retained across later calls to `step`, `reset`, or `close`.

## SimpleAgent frame selection

The evaluator exposes `view_transition` when the effective task configuration uses `on_demand` and the SimpleAgent file tools are enabled. The next decision still receives the usual final views. Its transition index gives the ID and frame counts for the preceding action. The tool reads the same workspace records as `list_files` and `view_image`.

```json
{
  "record_id": "transition-a000002-s000045",
  "camera_ids": [0, 1],
  "indices": [2, 6, 11],
  "format": "contact_sheet"
}
```

Use `first`, `last`, and `samples` to sample a range. Use `format: "frames"` to retrieve original PNGs. A contact sheet holds up to 12 labeled tiles and uses one image from the tool budget. Original images each use one image from that budget. The default is four tool images per environment decision. All these reads leave the step counter unchanged. Each camera numbers captures in chronological order. A shared index has no simulated timestamp guarantee across cameras.

Recent action clips share the existing bounded workspace. One bounded terminal slot keeps the final clip readable at the end of the rollout, even when the regular record quota is full. To enable read-only Codex feedback after an on-demand SimpleAgent rollout, set the model's `player_feedback: {enabled: true, transition_review: true}`. Enable `simple_agent.tools` and multimodal trajectory saving with images. The feedback request can inspect records and has no action tool.

## Saved evaluation trajectories

Image-enabled `eval.trajectory_save` outputs can contain a `terminal_transition_records` field for the action that ends the rollout. Each entry includes the original zero-based evaluator `turn_index`, the `agent_id`, the action-producing `attempt` and `step`, and a `cameras` map of ordered PNGs. The JSONL reader returns camera keys as strings and PNG data as bytes. Prefix exports include a terminal clip only when its action-producing attempt is within the exported history prefix. These records are audit footage. Model requests and tool-opened images have their own trace.
