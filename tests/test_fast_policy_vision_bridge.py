"""Exercise the explicit camera-only contract through the native submission and host."""
from copy import deepcopy

import pytest
from PIL import Image

from test_fast_policy_bridge import FakePlayer
from agent_ark.agent.simple_agent.action_submission import register_submission
from agent_ark.agent.simple_agent.tools import ToolRegistry
from agent_ark.ark_env.direct_env import EnvInfoManager, EnvWrapper
from agent_ark.ark_env.fast_policy import FastPolicyLease, execute_policy, validate_policy_request
from agent_ark.ark_env.realtime import RealtimeWorker, materialize_realtime_config, validate_realtime_config
from agent_ark.ark_eval.fast_policy import build_fast_policy_submission, eval_fast_policy_options, eval_task_resume_name


def config(version=2, mode="vision_only"):
    return {"execution_mode": "realtime", "action_mode": "func", "time_between_decisions": 1,
            "engine_para": {"time_scale": 1}, "task_params": {"fast_policy_input": mode},
            "realtime": {"max_episode_sim_seconds": 120, "fast_policy_version": version}}


def test_vision_requires_explicit_version_and_input():
    assert validate_realtime_config(config())
    assert validate_realtime_config(config(1))
    assert validate_realtime_config(config(0, "structured"))
    with pytest.raises(ValueError, match="requires"):
        validate_realtime_config(config(0))
    for value in ("camera", "both", None, True, 0, []):
        with pytest.raises(ValueError, match="fast_policy_input"):
            validate_realtime_config(config(2, value))


@pytest.mark.parametrize("version", [1, 2])
def test_authored_vision_profile_defaults_to_5hz_without_mutation(version):
    task = config(version)
    assert EnvWrapper._build_unity_env_params_payload(task)["realtime"]["transport_interval_seconds"] == 0.2
    assert "transport_interval_seconds" not in task["realtime"]
    task["realtime"]["transport_interval_seconds"] = 0.1
    assert validate_realtime_config(task)["transport_interval_seconds"] == 0.1
    assert validate_realtime_config(config(version, "structured"))["transport_interval_seconds"] == 0.1


@pytest.mark.parametrize("requested,expected", [
    ({}, 0.2), ({"fast_policy_version": 2}, 0.2),
    ({"transport_interval_seconds": 0.1}, 0.1), ({"transport_interval_seconds": 0.05}, 0.05),
])
def test_vision_override_supersedes_structured_task_cadence(requested, expected):
    task = config(mode="structured")
    task["realtime"]["transport_interval_seconds"] = 0.1
    overrides = {"task_params": {"fast_policy_input": "vision_only"}}
    if requested:
        overrides["realtime"] = requested
    before = deepcopy((task, overrides))
    merged = EnvInfoManager._apply_env_config_overrides(task, overrides)
    effective = materialize_realtime_config(merged)
    assert effective["realtime"] == dict(task["realtime"], transport_interval_seconds=expected)
    assert EnvWrapper._build_unity_env_params_payload(merged)["realtime"] == effective["realtime"]
    assert (task, overrides) == before


@pytest.mark.parametrize("invalid", [None, False, True, 0, 0.01, 1.1, float("nan"), "inf", "invalid"])
def test_vision_override_does_not_replace_invalid_explicit_cadence(invalid):
    overrides = {"task_params": {"fast_policy_input": "vision_only"},
                 "realtime": {"transport_interval_seconds": invalid}}
    with pytest.raises(ValueError, match="transport_interval_seconds"):
        materialize_realtime_config(EnvInfoManager._apply_env_config_overrides(config(), overrides))
    with pytest.raises(ValueError, match="transport_interval_seconds"):
        eval_fast_policy_options({"fast_policy": True}, {"env_config_overrides": overrides})


@pytest.mark.parametrize("invalid", [None, False, 1, [], "invalid"])
def test_vision_resume_rejects_invalid_realtime_mapping(invalid):
    overrides = dict(config(), realtime=invalid)
    with pytest.raises(ValueError, match="realtime.*mapping"):
        eval_fast_policy_options({"fast_policy": True}, {"env_config_overrides": overrides})


@pytest.mark.parametrize("program", [False, True])
def test_vision_default_resume_matches_explicit_5hz_but_not_legacy_null(program):
    evaluation = {"fast_policy": True}
    if program:
        evaluation.update(execution_profile="local_experimental", vision_program={"enabled": True})
    overrides = config()
    env = {"env_config_overrides": overrides}
    implicit = eval_fast_policy_options(evaluation, env)
    assert "transport_interval_seconds" not in overrides["realtime"]
    assert implicit["fast_policy_eval"]["transport_interval_seconds"] == 0.2
    key = eval_task_resume_name("Game", implicit)
    old = {"fast_policy_eval": dict(implicit["fast_policy_eval"], transport_interval_seconds=None)}
    assert eval_task_resume_name("Game", old) != key
    for explicit in (0.2, "0.20"):
        overrides["realtime"]["transport_interval_seconds"] = explicit
        assert eval_fast_policy_options(evaluation, env) == implicit
        assert validate_realtime_config(overrides)["transport_interval_seconds"] == 0.2
    overrides["realtime"]["transport_interval_seconds"] = 0.1
    assert eval_task_resume_name("Game", eval_fast_policy_options(evaluation, env)) != key


def test_vision_resume_identity_keeps_structured_keys_and_separates_frame_rates():
    evaluation = {"fast_policy": True}
    legacy = eval_fast_policy_options(evaluation)
    assert legacy == eval_fast_policy_options(evaluation, {"env_config_overrides": config(2, "structured")})
    keys = {eval_task_resume_name("Game", legacy)}
    for interval in (0.1, 0.2):
        overrides = config()
        overrides["realtime"]["transport_interval_seconds"] = interval
        case = eval_fast_policy_options(evaluation, {"env_config_overrides": overrides})
        result = {"fast_policy_eval": dict(case["fast_policy_eval"], enabled=True)}
        assert eval_task_resume_name("Game", case) == eval_task_resume_name("Game", result)
        keys.add(eval_task_resume_name("Game", case))
    assert len(keys) == 3


@pytest.mark.parametrize("version", [1, 2])
def test_vision_selection_and_host_require_one_camera_no_sensor(version):
    manifest = dict(version=version, fields={}, cameras=[0], input_mode="vision_only")
    selection = build_fast_policy_submission(manifest)
    register_submission(ToolRegistry(), selection)
    schema = selection.spec.schema
    assert "fields" not in schema["properties"] and "camera_ids" in schema["required"]
    assert 'sample["time_s"]' in selection.instructions and "rgb_blob" in selection.instructions
    request = dict(source="def on_sample(sample,state):\n    return 'wait'",
                   action={"name": "Tap", "arguments": {}})
    _, result = selection.normalize(dict(request, camera_ids=[0]))
    assert result["fields"] == [] and result["camera_ids"] == [0]
    for fields, cameras in (([], []), (["angle"], [0]), ([], [0, 1]), ([], [False])):
        with pytest.raises(ValueError):
            selection.normalize(dict(request, fields=fields, camera_ids=cameras))
        with pytest.raises(ValueError):
            validate_policy_request(manifest, fields, cameras, 2, 0)
    # Legacy tasks advertising a camera alone never opt in implicitly.
    del manifest["input_mode"]
    old = build_fast_policy_submission(manifest)
    assert "fields" in old.spec.schema["properties"] and "rgb_blob" not in old.instructions
    assert old.normalize(request)[1]["camera_ids"] == []
    assert validate_policy_request(manifest, [], [], 2, 0)[1] is None


class CameraPlayer(FakePlayer):
    def __init__(self):
        super().__init__()
        self.vision = True
        self.camera_enabled = self.camera_allowed = True
        self.scoped = False
        self.active = True
        self.mixed = False

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.vision:
            info["_realtime_worker_vision_only"] = True
        return obs, info

    def _result(self, index, reward):
        obs, rewards, done, info = super()._result(index, reward)
        extension = info["realtime"]["fast_policy"]
        if not self.mixed:
            extension.update(fields={}, values={})
        if self.scoped:
            extension.update(version=2, ready=self.active, scope_id="game" if self.active else None,
                             scope_revision=1, actions=["Tap"] if self.active else [],
                             camera_ids=[0] if self.active else [])
        obs[1]["realtime"] = deepcopy(info["realtime"])
        return obs, rewards, done, info


@pytest.mark.parametrize("scoped", [False, True])
def test_camera_only_handshake_and_reset_never_enable_mixed_profile(scoped):
    player = CameraPlayer()
    player.scoped = scoped
    worker = RealtimeWorker(player.reset, player.tick, player.close, timeout=2)
    try:
        obs, info = worker.reset()
        assert "_realtime_worker_vision_only" not in info and "fast_policy" not in obs[1]["realtime"]
        assert worker.fast_policy_manifest()["input_mode"] == "vision_only"
        if scoped:
            player.active = False
            worker.reset()
            inactive = worker.fast_policy_manifest()
            assert inactive["scope_id"] is None and inactive["input_mode"] == "vision_only"
            player.active = True
        player.mixed = True
        worker.reset()
        with worker._snapshots_changed:
            assert worker._fast_policy_manifest() is None
        player.vision = False
        worker.reset()
        legacy = worker.fast_policy_manifest()
        assert "input_mode" not in legacy and "orbit_deg" in legacy["fields"]
    finally:
        worker.close()


@pytest.mark.parametrize("malformed", [{}, {"values": {"hidden": 9}}, {"camera_ids": None},
                                       {"camera_ids": [False]}, {"camera_id": False}, {"camera_ids": [0, 1]}])
def test_sample_gap_missing_image_and_midstream_leak(malformed):
    start = {"observation_seq": 1, "simulation_time": 0.0}
    lease = FastPolicyLease(1, "episode", start, {"camera_ids": [0]}, 0.1, 5, vision_only=True)
    lease.scope_revision, lease.subscription_id = 2, 11
    samples = []
    class Reader:
        def read_fast_snapshot(self, lease, after_sequence, wall_deadline):
            seq = {1: 3, 3: 4, 4: 7}[after_sequence]
            image = [Image.new("RGB", (2, 2), (seq, 0, 1))] if seq != 4 else []
            extension = dict(fields={}, values={}, camera_ids=[0], camera_id=0, scope_id="game",
                             scope_revision=2, ready=True, sample_valid=True, subscription_id=11)
            if seq == 7:
                extension.update(malformed)
            return {1: {"vis": [image]}}, {"observation_seq": seq, "simulation_time": seq / 10}, extension

    class Capture:
        def __init__(self, source, *, sensor_names, allow_rgb, vision_only):
            assert allow_rgb and vision_only and tuple(sensor_names) == ("seq", "time_s", "skipped")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def evaluate(self, values, rgb, timeout_s):
            assert rgb.data[0] == values["seq"]
            samples.append(values)
            return "wait" if len(samples) == 1 else "finish"

    result = execute_policy(Reader(), lease, {}, "", (), 0, 2, 0, worker_type=Capture)
    assert result["missing_frames"] == 1
    assert samples[0] == dict(seq=3, time_s=.3, skipped=1)
    if malformed:
        assert result["status"] == "rejected_subscription" and len(samples) == 1
    else:
        assert result["status"] == "finished_without_action" and result["skipped"] == 4
        assert samples[1] == dict(seq=7, time_s=.7, skipped=3)
