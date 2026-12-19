"""Image retention is independent of the delivered ArkEnv observation deltas."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from agent_ark.agent.simple_agent.agent import SimpleAgent
from agent_ark.agent.simple_agent.types import ImagePart
from agent_ark.ark_env.ark_env import ArkEnv, ArkRolloutContext
from agent_ark.ark_env.context_manager import ContextManager, HistoryContext
from agent_ark.ark_env.direct_env import EnvInfoManager


def _config(**history):
    base = {"max_attempts": 3, "max_steps_per_attempt": 2, "env_wrapper_cfg": {"context_manager": {
        "history": {"max_history_attempts": 3, "bucket_mode": "task_group_seed"},
        "messages": {"enabled": True, "append_only": True, "return_mode": "delta"},
    }}}
    return EnvInfoManager._apply_env_config_overrides(base, {"env_wrapper_cfg": {"context_manager": {
        "history": {"bucket_mode": "none", **history},
        "messages": {"only_return_messages": True},
    }}})


def _observation(index, *, extra=False):
    obs = {"step_msg": f"frame {index}", "vis": [[Image.new("RGB", (3, 2), (index, 0, 0))]]}
    if extra:
        obs["attempt_initial_images"] = [
            {"index": 1, "sha256": f"hash-{index}", "image": Image.new("RGB", (2, 2), (0, index, 0))}
        ]
    return {1: obs}


def _rollout(reroll, image_format, **history):
    # Only substitute the Unity transport. Use real reset, step, auto-reset,
    # history publication and export code, including the stable agent id map.
    cfg = _config(**history)
    cfg["reroll_group_seed_on_same_task"] = reroll
    cfg["env_wrapper_cfg"]["context_manager"]["messages"]["image_part_format"] = image_format
    resets = iter([(_observation(i, extra=True), {}) for i in (1, 4, 7)])
    steps = iter([
        (_observation(i), {1: float(i == 9)}, {1: i % 3 == 0, "__all__": i % 3 == 0},
         {"func_render_errors": {1: "invalid"}} if i == 6 else {})
        for i in (2, 3, 5, 6, 8, 9)
    ])
    transport = SimpleNamespace(env_info_mgr=SimpleNamespace(env_config=cfg), ml_unity_id_map={1: 7},
                                reset=lambda **kwargs: next(resets), step=lambda *args, **kwargs: next(steps))
    with patch("agent_ark.ark_env.ark_env.ArkSubEnv", return_value=transport):
        env = ArkEnv({})
    initial, _ = env.reset(task_name="fixture", group_seed=42)
    events = [initial]
    for i in range(6):
        obs, _, done, _ = env.step({7: {"action": f"move-{i}", "assistant": f"answer-{i}"}})
        events.append(obs)
        assert done["__all__"] == (i == 5)
        if history.get("retain_images") is False:
            ctx = env.rollout_ctx
            json.dumps(ctx.history_ctx.current_episode(7))
            json.dumps(ctx.history_ctx.sample_batch([7]))
            assert "base64" not in json.dumps(ctx._msg_state_by_uid)
    return [json.dumps(event[7]).encode() for event in events], env.export_finalized_attempts()


@pytest.mark.parametrize("reroll", [False, True])
@pytest.mark.parametrize("image_format", ["openai", "raw_base64"])
def test_three_attempts_keep_live_image_bytes_and_only_drop_historical_pixels(reroll, image_format):
    baseline, full = _rollout(reroll, image_format)
    explicit, retained = _rollout(reroll, image_format, retain_images=True)
    live, compact = _rollout(reroll, image_format, retain_images=False)
    assert live == baseline == explicit
    assert full == retained
    # The second auto-reset omits an invalid action's terminal camera image.
    # Even same-seed resets deliver the new initial attachment.
    agent = object.__new__(SimpleAgent)
    agent.context_config = SimpleNamespace(max_archive_image_bytes=4096)
    image_counts = [
        sum(isinstance(part, ImagePart) for msg in agent._messages(json.loads(event)) for part in msg.parts)
        for event in live
    ]
    assert image_counts == [2, 1, 2 + int(reroll), 1, 1 + int(reroll), 1, 1]
    assert [len(episode) for episode in compact[7]] == [2, 2, 2]
    assert compact[7][-1][-1]["reward"] == 1
    assert compact[7][1][-1]["omit_next_obs_images"]
    assert "base64" not in json.dumps(compact)
    for episode in full[7]:
        for step in episode:
            for obs in (step["obs"], step["next_obs"]):
                assert isinstance(obs.pop("vis")[0][0], Image.Image)
                for attachment in obs.get("attempt_initial_images", []):
                    assert isinstance(attachment.pop("image"), Image.Image)
    assert compact == full


@pytest.mark.parametrize("section, overrides", [
    ("messages", {"enabled": False}), ("messages", {"only_return_messages": False}),
    ("messages", {"append_only": False}), ("messages", {"return_mode": "full"}),
    ("history", {"bucket_mode": "task_group_seed"}), ("history", {"share_across_agents": True}),
    ("history", {"retain_images": "false"}),
])
def test_incompatible_modes_fail_explicitly(section, overrides):
    cfg = _config(retain_images=False)
    cfg["env_wrapper_cfg"]["context_manager"][section].update(overrides)
    with pytest.raises(ValueError, match="history.retain_images"):
        ArkRolloutContext().on_reset(cfg, _observation(1))


def test_seeded_or_legacy_message_rebuild_cannot_use_compact_history():
    cfg = _config(retain_images=False)
    with pytest.raises(ValueError, match="seeded"):
        ArkRolloutContext().on_reset(cfg, _observation(1), history_snapshot={1: [[{"obs": _observation(2)[1]}]]})
    with pytest.raises(ValueError, match="ArkEnv"):
        ContextManager().on_reset(cfg, {1: 7}, _observation(1))
    context = ArkRolloutContext()
    context.on_reset(cfg, _observation(1))
    with pytest.raises(ValueError, match="image-bearing"):
        context.on_attempt_reset(cfg, _observation(3), history_snapshot={1: [[{"next_obs": _observation(2)[1]}]]})


def test_filter_before_copy_and_do_not_mix_pools_on_reconfiguration():
    class UncopyableFrame:
        def __deepcopy__(self, memo):
            raise AssertionError("history copied a frame")

    ctx = HistoryContext({"max_history_attempts": 2})
    ctx.record(7, _observation(1)[1], "old", 0, True)
    ctx.configure({"max_history_attempts": 2, "retain_images": False})
    frame = UncopyableFrame()
    raw = {"vis": [[frame]], "video_pil": [frame], "video_raw": b"png", "step_msg": "hello",
           "attempt_initial_images": [{"index": 1, "image": frame}], "previous_attempt_terminal_obs": {"vis": [frame]}}
    ctx.record(7, raw, "new", 1, True)
    assert raw["vis"][0][0] is frame
    assert ctx.take_finalized_episodes()[7] == [
        [{"obs": {"step_msg": "hello", "attempt_initial_images": [{"index": 1}]}, "next_obs": None,
          "action": "new", "assistant": None, "reward": 1, "done": True}]
    ]
