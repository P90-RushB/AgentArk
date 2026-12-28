"""Offline application transport, runner and trajectory contracts."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_ark.agent.codex_agent import CodexAgent, CodexRunOutput
from agent_ark.agent.simple_agent.agent import SimpleAgent
from agent_ark.agent.simple_agent.encoding import encode_png
from agent_ark.agent.simple_agent.types import ModelCompletion, ToolCall
from agent_ark.ark_eval.fast_policy import (
    build_application_choices, case_with_transport, eval_fast_policy_options, eval_task_resume_name,
    resolve_vision_publication_limit, step_fast_policy, vision_publication_budget_basis, vision_workspace,
)
from agent_ark.ark_eval.run_api_agent import build_model_runtimes, evaluate_case, forward_agent_with_trace
from agent_ark.ark_eval.trajectory_io import build_eval_trajectory_record


MANIFEST = dict(version=2, input_mode="vision_only", scope_id="test", scope_revision=7,
                ready=True, cameras=[0], fields={}, actions=["Tap"], values={"secret": "private telemetry"})
OVERRIDES = {"execution_mode": "realtime", "action_mode": "func", "task_params": {"fast_policy_input": "vision_only"},
             "realtime": {"fast_policy_version": 2, "transport_interval_seconds": 0.1}}
EVALUATION = {"fast_policy": True, "execution_profile": "local_experimental",
              "vision_program": {"enabled": True, "mode": "controller", "max_sim_seconds": 2,
                                 "max_actions_per_delegation": 3}}
OBS = {1: {"messages": [{"role": "user", "content": "Visible control"}],
           "decision_context": "Current capability"}}
FUNC = {"name": "Tap", "arguments": {"text": "<literal>"}}
RULE = {"action": FUNC, "source": "def on_sample(sample, state):\n    return 'trigger'", "camera_ids": [0]}


def options(evaluation=EVALUATION, overrides=OVERRIDES):
    return eval_fast_policy_options(evaluation, {"env_config_overrides": overrides})


def envelope(name, **arguments):
    return "<agentark>" + json.dumps({"name": name, "arguments": arguments}) + "</agentark>"


@pytest.mark.parametrize("manifest", [dict(version=1, fields={}, cameras=[0]), MANIFEST])
def test_equivalent_native_and_codex_application_decisions(manifest):
    choices = build_application_choices(manifest, None)

    class NativeModel:
        async def complete(self, request):
            assert [tool.name for tool in request.tools] == ["submit_action", "run_fast_policy"]
            return ModelCompletion("Select action", tool_calls=(ToolCall("a", "run_fast_policy", json.dumps(RULE)),))

    simple = SimpleAgent(model_backend=NativeModel())
    simple.enable_application_choices(choices)
    try:
        native = simple.forward_with_details(OBS)[1]
    finally:
        simple.close()
    codex = CodexAgent(action_transport="legacy")
    prompts = []
    ordinary = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
    responses = iter([envelope("run_fast_policy", **RULE), ordinary, ordinary])

    def respond(rendered, **kwargs):
        prompts.append(rendered.prompt)
        return CodexRunOutput(next(responses))

    codex._run_codex_with_timeout = respond
    codex.enable_application_choices(choices)
    selected = codex.forward_with_details(OBS)[1]
    assert selected["action_selection"] == native["action_selection"]
    assert selected["action"] == native["action"] and r"\u003cliteral\u003e" in native["action"]
    assert "Current capability" in prompts[0] and "private telemetry" not in prompts[0]
    assert "run_fast_policy" in prompts[0] and "publish_policy" not in prompts[0]
    assert codex.forward_with_details(OBS)[1] == {"action": ordinary, "assistant": ordinary}
    codex.reset()
    assert codex.forward_with_details(OBS)[1]["action"] == ordinary
    assert "run_fast_policy" not in prompts[-1] and "Current capability" not in prompts[-1]


@pytest.mark.parametrize("text", [
    envelope("run_fast_policy", **RULE) + "<tool_call>{}</tool_call>",
    envelope("run_controller", policy_id="a" * 64),
    '<agentark>{"name":"x","name":"run_fast_policy","arguments":{}}</agentark>',
    '<agentark>{"name":"run_fast_policy","arguments":{"n":1e999}}</agentark>',
    '<agentark>{"name":"run_fast_policy","arguments":{"n":NaN}}</agentark>',
    envelope("run_fast_policy", **dict(RULE, camera_ids=[False])),
])
def test_invalid_application_selection_never_becomes_a_func(text):
    agent = CodexAgent(action_transport="legacy")
    agent.enable_application_choices(build_application_choices(MANIFEST, None))
    agent._run_codex_with_timeout = lambda *a, **k: CodexRunOutput(text)
    with pytest.raises(ValueError):
        agent.forward_with_details(OBS)
    assert agent.last_trace_by_agent[1]["assistant_raw"] == text


@pytest.mark.parametrize("suffix", [
    " cover?", "㈂廷信息  \nError: PROCESSING_DEADLINE_EXCEEDED\nYou have 3260 weighted tokens left",
    "é" * 128,
])
def test_opted_in_codex_preserves_completed_response_and_marks_short_suffix(tmp_path, suffix):
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write")
    choices = build_application_choices(MANIFEST, options()["fast_policy_eval"]["vision_program"])
    agent.enable_application_choices(choices)
    args = dict(camera_id=0, max_frames=1, max_sim_ms=500)
    text = " \n" + envelope("capture_frames", **args) + suffix
    agent._run_codex_with_timeout = lambda *a, **k: CodexRunOutput(text, commands=({"kind": "existing"},))
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)):
        answer, trace = forward_agent_with_trace(agent, OBS)
    assert answer[1] == {"assistant": text, "action": None,
                         "action_selection": {"name": "capture_frames", "arguments": args}}
    assert trace["1"]["assistant_raw"] == trace["1"]["model_requests"][0]["completion"] == text
    assert trace["1"]["agent_events"] == [{"kind": "existing"}, {
        "kind": "codex_application_suffix_ignored", "suffix_bytes": len(suffix.encode()), "transport_version": 3}]


@pytest.mark.parametrize("response", [
    "prefix BLOCK tail", '"BLOCK" tail', "BLOCKBLOCK", "BLOCK\nBLOCK note", "BLOCK <tool_call>",
    "<code>example</code>BLOCK note", "BLOCK </AGENTARK>", "BLOCK {", "BLOCK }", "BLOCK [", "BLOCK ]",
    "BLOCK `", "BLOCK >", "BLOCK \x00", "BLOCK \x1b", "BLOCK \u202e", "BLOCK " + "é" * 128,
    "<AGENTARK>{}</AGENTARK> tail", "<agentark>{bad json}</agentark> tail",
    '<agentark>{"name":"capture_frames","name":"capture_frames","arguments":{}}</agentark> tail',
    envelope("publish_policy", entrypoint="<TOOL_CALL>nested.py") + " tail",
    envelope("publish_policy", entrypoint="<agentark>nested.py") + " tail",
    envelope("publish_policy", entrypoint="<params>.py").replace("<params>", r"\u003cparams>") + " tail",
])
def test_codex_suffix_recovery_fails_closed(tmp_path, response):
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write")
    agent.enable_application_choices(build_application_choices(MANIFEST, options()["fast_policy_eval"]["vision_program"]))
    text = response.replace("BLOCK", envelope("run_fast_policy", **RULE))
    agent._run_codex_with_timeout = lambda *a, **k: CodexRunOutput(text)
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)), pytest.raises(ValueError):
        agent.forward_with_details(OBS)
    assert "agent_events" not in agent.last_trace_by_agent[1]


def test_codex_suffix_recovery_never_handles_timeout_ordinary_or_legacy(tmp_path):
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write", timeout_s=2)
    choices = build_application_choices(MANIFEST, None)
    block = envelope("run_fast_policy", **RULE)
    agent._run_codex = lambda *a, **k: CodexRunOutput(block + " cover?")
    agent.enable_application_choices(choices)
    with agent.application_workspace(tmp_path), pytest.raises(ValueError, match="standalone"):
        agent.forward_with_details(OBS)
    agent.enable_application_choices(choices)
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)):
        ordinary = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
        agent._run_codex = lambda *a, **k: CodexRunOutput(ordinary)
        answer, trace = forward_agent_with_trace(agent, OBS)
        assert answer[1]["action"] == ordinary and "agent_events" not in trace["1"]
        agent._run_codex = lambda *a, **k: CodexRunOutput(block + "\n")
        assert "agent_events" not in forward_agent_with_trace(agent, OBS)[1]["1"]

        def timeout(*args, **kwargs):
            raise TimeoutError(block + " cover?")

        agent._run_codex = timeout
        with pytest.raises(TimeoutError):
            agent.forward_with_trace(OBS)
        assert not agent.last_trace_by_agent


def _offline_workspace_sdk(run, *, timeout_s=None):
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write", timeout_s=timeout_s)
    agent._sandbox_cls = SimpleNamespace(workspace_write="workspace_write")
    agent._approval_mode_cls = SimpleNamespace(deny_all="deny_all")
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    agent.enable_application_choices(build_application_choices(MANIFEST, options()["fast_policy_eval"]["vision_program"]))
    return agent


def test_codex_correction_uses_registered_choice_and_only_the_current_thread(tmp_path):
    from agent_ark.interaction.application import ApplicationChoice, ApplicationSpec

    answer = envelope("custom", key=2)
    replies = iter(["<agentark>{bad json}</agentark>", answer, "<tool_call>{}</tool_call>"])
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        return SimpleNamespace(final_response=next(replies))

    agent = _offline_workspace_sdk(run)
    agent.reset()
    agent.enable_application_choices((ApplicationChoice(
        ApplicationSpec("custom", "Select a value", '{"type":"object"}'), "",
        lambda args: (None, args)),))
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)):
        agent._threads[20] = SimpleNamespace(run=lambda *a, **k: pytest.fail("cross-agent correction"))
        result, trace = agent.forward_with_trace(OBS)
        assert result[1] == {"action": None, "assistant": answer,
                             "action_selection": {"name": "custom", "arguments": {"key": 2}}}
        assert [request["attempt"] for request in trace[1]["model_requests"]] == [1, 2]
        assert agent.forward_with_details(OBS)[1]["action"] == "<tool_call>{}</tool_call>"
    assert len(prompts) == 3 and "custom" in prompts[0] and "custom" not in prompts[-1]
    assert "resubmit" in prompts[1] and "Visible control" not in prompts[1]


@pytest.mark.parametrize("initial, status", [
    (None, "completed"), (" \t", "completed"), (envelope("run_fast_policy", **RULE), "interrupted"),
    (envelope("run_fast_policy", **RULE) * 2, "completed"),
    (envelope("publish_policy", entrypoint="<params>.py").replace("<params>", r"\u003cparams>"), "completed"),
])
def test_codex_workspace_ambiguous_or_incomplete_turn_never_replayed(tmp_path, initial, status):
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        return SimpleNamespace(final_response=initial, status=status, usage={"total": {"total_tokens": 71}},
                               items=[SimpleNamespace(type="agentMessage", text="<tool_call>{}</tool_call>")])

    agent = _offline_workspace_sdk(run)
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)), pytest.raises(
            RuntimeError if status != "completed" else ValueError):
        agent.forward_with_details(OBS)
    assert len(prompts) == 1
    trace = agent.last_trace_by_agent[1]
    request, = trace["model_requests"]
    assert request["status"] == status and request["completion"] == (initial or "")
    assert request["usage"] == trace["usage"] == {"total": {"total_tokens": 71}}
    assert "action_extracted" not in trace


@pytest.mark.parametrize("kind", ["func", "application"])
def test_codex_mixed_reply_dispatches_only_the_resubmitted_selection(approved_files, kind):
    original = '<tool_call>{"name":"Tap","arguments":{"text":"original"}}</tool_call>'
    mixed = original + "\n" + "echo " * 10000 + (
        '<tool_call>{"name":"FUNC_NAME","arguments":{...}}</tool_call> '
        '<agentark>{"name":"CHOICE_NAME","arguments":{...}}</agentark>'
    )
    accepted = ('<tool_call>{"name":"Tap","arguments":{"text":"corrected"}}</tool_call>'
                if kind == "func" else envelope("capture_frames", camera_id=0, max_frames=2, max_sim_ms=500))
    calls, dispatched = [], []

    def run(prompt, **kwargs):
        assert not dispatched
        calls.append(prompt)
        return SimpleNamespace(final_response=mixed if len(calls) == 1 else accepted,
                               usage={"total": {"total_tokens": 30 + len(calls)}})

    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "sandbox": "workspace_write", "timeout_s": None}])[0]
    model["agent"] = _offline_workspace_sdk(run)
    case = dict(case_id="test", task_name="Game", group_seed=1, **python_case(approved_files))

    class Env(ProgramEnv):
        def step(self, payload, info):
            assert kind == "func" and info["observation_seq"] == 10 and len(calls) == 2
            assert payload[1] == {"action": accepted, "assistant": accepted}
            dispatched.append(payload[1]["action"])
            return self.transition(4, "done", 1, 1)

        def capture_frames(self, workspace, info, **kwargs):
            assert kind == "application" and info["observation_seq"] == 10 and len(calls) == 2
            dispatched.append(kwargs)
            return self.transition(4, "done", 1)

    result = evaluate_case(Env(), model, case)
    assert len(dispatched) == 1 and len(calls) == 2 and result["turns"] == 1
    assert "Resubmit exactly one action" in calls[1] and "echo " not in calls[1]
    trace = result["steps"][0]["raw_response_by_agent"]["1"]
    first, retry = trace["model_requests"]
    assert first["completion"] == mixed and first["submission_status"] == "rejected"
    assert retry["completion"] == accepted and retry["submission_status"] == "accepted"
    assert not retry["request_images"] and trace["assistant_raw"] == accepted
    assert trace["usage"] == retry["usage"] == {"total": {"total_tokens": 32}}


@pytest.mark.parametrize("mode", ["per_agent", "per_turn"])
def test_codex_mixed_legacy_reply_resubmits_on_its_own_thread(mode):
    launches = []
    params = "<params>{\"value\":2}</params>"

    def start(**kwargs):
        prompts = []
        launches.append(prompts)

        def run(prompt, **kwargs):
            prompts.append(prompt)
            return SimpleNamespace(final_response=(
                '<params>{\"value\":1}</params><tool_call>{}</tool_call>' if len(prompts) == 1 else params
            ))

        return SimpleNamespace(run=run)

    agent = CodexAgent(action_transport="legacy", thread_mode=mode, timeout_s=None)
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=start)
    answer, trace = agent.forward_with_trace(OBS)
    assert [len(prompts) for prompts in launches] == [2]
    assert answer[1] == {"action": params, "assistant": params}
    first, retry = trace[1]["model_requests"]
    assert first["submission_status"] == "rejected" and retry["submission_status"] == "accepted"
    assert len(agent._threads) == (1 if mode == "per_agent" else 0)


def test_codex_literal_alternate_tag_in_func_arguments_does_not_trigger_a_retry(tmp_path):
    response = '<tool_call>{"name":"Tap","arguments":{"text":"<agentark> sample"}}</tool_call>'
    agent = _offline_workspace_sdk(lambda *args, **kwargs: SimpleNamespace(final_response=response))
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)):
        actions, trace = agent.forward_with_trace(OBS)
    assert actions[1]["assistant"] == response
    assert actions[1]["action"] == response.replace("<agentark>", r"\u003cagentark\u003e")
    assert len(trace[1]["model_requests"]) == 1 and "agent_events" not in trace[1]


def test_codex_passes_a_literal_func_in_legacy_params_as_data():
    value = {"text": '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'}
    original = "<params>" + json.dumps(value) + "</params>"

    def run(prompt, **kwargs):
        return SimpleNamespace(final_response=original)

    agent = CodexAgent(action_transport="legacy", timeout_s=None)
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    payload = agent.forward_with_details(OBS)[1]
    assert payload["assistant"] == original
    action = payload["action"]
    assert action.startswith("<params>") and action.endswith("</params>") and "<tool_call>" not in action
    assert json.loads(action[len("<params>"):-len("</params>")]) == value


def test_codex_preserves_legacy_code_with_unpaired_action_markers():
    source = 'public sealed class RobotAction { const string Marker = "<tool_call>"; }'
    original = "<code>" + source + "</code>"
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        return SimpleNamespace(final_response=original)

    agent = CodexAgent(action_transport="legacy", timeout_s=None)
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    assert agent.forward_with_details(OBS)[1] == {"action": source, "assistant": original}
    assert len(prompts) == 1


@pytest.mark.parametrize("outer", ["params", "code"])
def test_codex_does_not_execute_an_alternate_action_nested_in_a_legacy_envelope(outer):
    inner = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
    initial = f"<{outer}>{inner}</{outer}>"
    corrected = '<tool_call>{"name":"Wait","arguments":{"seconds":0.1}}</tool_call>'
    outputs = iter((initial, corrected))
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        return SimpleNamespace(final_response=next(outputs))

    agent = CodexAgent(action_transport="legacy", timeout_s=None)
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    answer = agent.forward_with_details(OBS)
    assert len(prompts) == 2 and answer[1]["action"] == corrected


@pytest.mark.parametrize("sdk_accepts_images", [False, True])
def test_codex_mixed_legacy_reply_keeps_remote_image_transport_compatible(sdk_accepts_images):
    remote = "https://example.invalid/camera?token=private-value"
    obs = {1: {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Select one action"},
        {"type": "image_url", "image_url": {"url": remote}},
    ]}]}}
    initial = '<tool_call>{"name":"Tap","arguments":{}}</tool_call><params>{}</params>'
    corrected = '<tool_call>{"name":"Wait","arguments":{"seconds":0.1}}</tool_call>'
    outputs = iter((initial, corrected))
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        return SimpleNamespace(final_response=next(outputs))

    agent = CodexAgent(action_transport="legacy", timeout_s=None)
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    if sdk_accepts_images:
        agent._text_input_cls = agent._image_input_cls = SimpleNamespace
    answer, trace = agent.forward_with_trace(obs)
    assert answer[1]["action"] == corrected and len(prompts) == 2
    if sdk_accepts_images:
        assert prompts[0][1].url == remote
    else:
        assert isinstance(prompts[0], str)
    first, retry = trace[1]["model_requests"]
    assert first["request_transport"]["image_count"] == int(sdk_accepts_images)
    assert not first["request_images"] and not retry["request_images"]
    assert "private-value" not in str(trace)


@pytest.mark.parametrize("outcome,error", [
    ({"response": "<params>{}</params>"}, ValueError),
    ({"final_response": "<params>{}</params>", "status": "interrupted"}, RuntimeError),
    ({"final_response": "<params>{}</params>", "items": [{"type": "fileChange", "changes": []}]}, ValueError),
])
def test_codex_legacy_correction_requires_completed_final_response_without_tools(outcome, error):
    initial = {"final_response": '<tool_call>{"name":"Tap","arguments":{}}</tool_call><params>{}</params>'}
    replies = iter((initial, outcome))
    calls = []

    def run(prompt, **kwargs):
        calls.append(prompt)
        return next(replies)

    agent = CodexAgent(action_transport="legacy", timeout_s=None, thread_mode="per_turn")
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kwargs: SimpleNamespace(run=run))
    with pytest.raises(error):
        agent.forward_with_trace(OBS)
    assert len(calls) == 2
    trace = agent.last_trace_by_agent[1]
    assert "action_extracted" not in trace
    assert trace["assistant_raw"] == initial["final_response"]


@pytest.mark.parametrize("reply, tool", [
    ('<tool_call>{"name":"Tap","arguments":{}}</tool_call><agentark>{}</agentark>', False),
    ('<tool_call>{"name":"Tap","name":"Wait","arguments":{}}</tool_call>', False),
    ('<tool_call>{"name":"Tap","arguments":{}}</tool_call> extra', False),
    ('<tool_call>{"name":"Tap","arguments":{}}</tool_call>', True),
])
def test_codex_mixed_reply_rejects_invalid_repair_without_a_third_turn(tmp_path, reply, tool):
    initial = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>' + envelope("run_fast_policy", **RULE)
    calls = []

    def run(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return SimpleNamespace(final_response=initial)
        assert len(calls) == 2
        items = [SimpleNamespace(type="fileChange", changes=[], status="completed")] if tool else []
        return SimpleNamespace(final_response=reply, items=items)

    agent = _offline_workspace_sdk(run)
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)), pytest.raises(ValueError):
        agent.forward_with_trace(OBS)
    first, retry = agent.last_trace_by_agent[1]["model_requests"]
    assert first["submission_status"] == retry["submission_status"] == "rejected"
    assert first["completion"] == initial and retry["completion"] == reply
    assert "action_extracted" not in agent.last_trace_by_agent[1]


@pytest.mark.parametrize("correction,tool", [
    ("<agentark>{bad json}</agentark>", False),
    ('<tool_call>{"name":"Tap","arguments":{}}</tool_call>', False),
    (envelope("run_fast_policy", **RULE) + " another suffix", False),
    (envelope("run_fast_policy", **RULE) + "\x1c", False),
    (envelope("run_fast_policy", **RULE), True),
    (TimeoutError("private provider details"), False),
])
def test_codex_workspace_one_corrective_turn_no_fallback_or_tool_replay(approved_files, correction, tool):
    prompts = []
    initial = "<agentark>{bad json}</agentark>"

    def run(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            return SimpleNamespace(final_response=initial, usage={"total": {"total_tokens": 55}})
        if isinstance(correction, Exception):
            raise correction
        items = [SimpleNamespace(type="fileChange", changes=[], status="completed")] if tool else []
        return SimpleNamespace(final_response=correction, items=items)

    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": None}])[0]
    model["agent"] = agent = _offline_workspace_sdk(run)
    case = dict(case_id="test", task_name="Game", group_seed=1, **python_case(approved_files))
    with pytest.raises(TimeoutError if isinstance(correction, Exception) else ValueError) as caught:
        evaluate_case(ProgramEnv(), model, case)
    assert len(prompts) == 2 and "resubmit" in prompts[1] and initial not in prompts[1]
    assert not agent._threads and agent._application_root is None
    failed = caught.value._agentark_partial_rollout["failed_turn"]
    assert failed["env_action_status"] == "not_submitted" and failed["phase"] == "agent_forward"
    trace = failed["raw_response_by_agent"]["1"]
    first, retry = trace["model_requests"]
    assert trace["assistant_raw"] == first["completion"] == initial and "action_extracted" not in trace
    assert first["submission_status"] == "rejected"
    assert trace["usage"] == {"total": {"total_tokens": 55}}
    if isinstance(correction, Exception):
        assert retry["status"] == "failed" and retry["error_type"] == "TimeoutError"
        assert "private provider details" not in str(trace)
    else:
        assert retry["status"] == "completed" and retry["submission_status"] == "rejected"
        assert retry["completion"] == correction
    if tool:
        assert trace["agent_events"][-1]["type"] == "fileChange"


@pytest.mark.parametrize("elapsed,expected_timeouts", [(30, [30]), (28, [30, 2])])
def test_codex_workspace_correction_shares_one_decision_deadline(tmp_path, monkeypatch, elapsed, expected_timeouts):
    import queue
    from agent_ark.agent import codex_agent

    now = [42]
    timeouts, calls = [], []

    class RequestQueue(queue.Queue):
        def get(self, *, timeout):
            timeouts.append(timeout)
            return super().get(timeout=timeout)

    def run(prompt, **kwargs):
        calls.append(prompt)
        now[0] += elapsed if len(calls) == 1 else 3
        return SimpleNamespace(final_response=envelope("run_fast_policy", **RULE) + ("\x1c" if len(calls) == 1 else ""))

    monkeypatch.setattr(codex_agent, "queue", SimpleNamespace(Queue=RequestQueue, Empty=queue.Empty))
    monkeypatch.setattr(codex_agent, "time", SimpleNamespace(monotonic=lambda: now[0]))
    agent = _offline_workspace_sdk(run, timeout_s=30)
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)), pytest.raises(
            TimeoutError, match="decision deadline"):
        agent.forward_with_details(OBS)
    assert timeouts == expected_timeouts and len(calls) == len(timeouts)
    assert "action_extracted" not in agent.last_trace_by_agent[1]
    assert all(call["submission_status"] == "rejected" for call in agent.last_trace_by_agent[1]["model_requests"])


@pytest.mark.parametrize("bad_flag", [True, 0, "false", None, RuntimeError("private SDK settings")])
def test_codex_workspace_configuration_must_be_verified_before_first_thread(tmp_path, monkeypatch, bad_flag):
    events = []

    class FakeSDK:
        def __init__(self, config):
            self._client = self
            events.append(config.config_overrides)

        def request(self, method, params, *, response_model):
            if isinstance(bad_flag, Exception):
                raise bad_flag
            return response_model(config={"agents": {"enabled": False},
                                          "features": {"multi_agent": False, "multi_agent_v2": bad_flag}})

        def thread_start(self, **kwargs):
            pytest.fail("Unverified configuration must never start a thread")

        def close(self):
            events.append("closed")

    monkeypatch.setitem(sys.modules, "openai_codex", SimpleNamespace(
        Codex=FakeSDK, CodexConfig=SimpleNamespace, ApprovalMode=SimpleNamespace(deny_all="deny_all"),
        Sandbox=SimpleNamespace(workspace_write="workspace_write")))
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write", timeout_s=None)
    agent.enable_application_choices(build_application_choices(MANIFEST, None))
    with agent.application_workspace(tmp_path, base_executables=(sys.executable,)), pytest.raises(
            RuntimeError, match="single-player") as error:
        agent.forward_with_details(OBS)
    assert len(events) == 2 and events[-1] == "closed" and "private" not in str(error.value)
    assert not agent._threads and agent._codex is None and agent._verified_player_flags is None


def test_program_resume_keys_and_legacy_defaults():
    assert options({"vision_program": {"enabled": False}}) == {}
    legacy = options({"fast_policy": True})
    assert options({"fast_policy": True, "vision_program": {"enabled": False}}) == legacy
    standard = options()
    trigger = options({**EVALUATION, "vision_program": {"enabled": True}})
    extended = options(overrides={**OVERRIDES, "task_params": {**OVERRIDES["task_params"], "vision_controller": True}})
    shorter = options({**EVALUATION, "vision_program": {**EVALUATION["vision_program"], "max_sim_seconds": 1}})
    keys = set()
    for case in (legacy, standard, trigger, extended, shorter):
        key = eval_task_resume_name("Game", case)
        assert eval_task_resume_name("Game", {"fast_policy_eval": dict(case["fast_policy_eval"], enabled=True)}) == key
        keys.add(key)
    assert len(keys) == 5


@pytest.mark.parametrize('limit', [0, -2, False, True, 1.5, None, '128', 'AUTO'])
def test_program_publication_limit_requires_positive_integer_or_auto(limit):
    with pytest.raises(ValueError, match='max_unique_publications'):
        options({**EVALUATION, 'vision_program': dict(EVALUATION['vision_program'], max_unique_publications=limit)})


def test_new_publication_profile_and_old_resume_identity():
    current = options()
    profile = current['fast_policy_eval']
    assert profile['vision_program']['max_unique_publications'] == 128
    previous_program = {key: value for key, value in profile['vision_program'].items()
                        if key != 'max_unique_publications'}
    previous = {'fast_policy_eval': dict(profile, vision_program=previous_program)}
    historical_key = eval_task_resume_name('Game', previous)
    assert historical_key != eval_task_resume_name('Game', current)
    assert 'max_unique_publications' not in previous_program
    assert case_with_transport(previous, {'replay': True}) == previous
    assert case_with_transport(previous, {})['fast_policy_eval'] == profile

    def profile_for(limit):
        return options({**EVALUATION, 'vision_program': dict(EVALUATION['vision_program'], max_unique_publications=limit)})

    explicit = profile_for(128)
    assert eval_task_resume_name('Game', explicit) == eval_task_resume_name('Game', current)
    assert eval_task_resume_name('Game', profile_for(5)) != historical_key
    automatic = profile_for('auto')
    automatic_case = dict(automatic, task_name='Game', max_attempts=30)
    key = eval_task_resume_name('Game', automatic_case)
    assert key != eval_task_resume_name('Game', dict(automatic_case, max_attempts=5))
    live_profile = case_with_transport(automatic_case, {})['fast_policy_eval']
    result = {'fast_policy_eval': dict(live_profile, effective_max_unique_publications=12600)}
    assert eval_task_resume_name('Game', result) == key
    assert resolve_vision_publication_limit(live_profile['vision_program'], 12600) == 12600
    assert resolve_vision_publication_limit(explicit['fast_policy_eval']['vision_program'], 10) == 128
    def instructions(case):
        choices = build_application_choices(MANIFEST, case['fast_policy_eval']['vision_program'])
        return next(choice.instructions for choice in choices if choice.spec.name == 'publish_policy')
    assert instructions(previous) == instructions(current)
    assert 'allows 5 unique program versions' in instructions(profile_for(5))
    assert 'model decision budget' in instructions(automatic)
    with pytest.raises(ValueError, match='positive case model decision budget'):
        resolve_vision_publication_limit(live_profile['vision_program'], None)


def test_auto_publication_budget_basis_mirrors_attempt_alias_precedence():
    runtime = {'max_steps_per_attempt': '7', 'env_wrapper_cfg': {'ark_env': {'max_attempts': 3}}}
    assert vision_publication_budget_basis(runtime, resolved=True) == {
        'max_attempts': 3, 'max_steps_per_attempt': 7,
    }
    runtime['rollout_max_attempts'] = 4
    assert vision_publication_budget_basis(runtime)['max_attempts'] == 4
    runtime['max_attempts'] = -2
    assert vision_publication_budget_basis(runtime)['max_attempts'] == 1
    assert vision_publication_budget_basis(runtime, {'rollout_max_attempts': 5})['max_attempts'] == 5
    assert vision_publication_budget_basis({'max_steps_per_attempt': 7}, resolved=True)['max_attempts'] == 1


@pytest.mark.parametrize("invalid", [
    {"fast_policy": False}, {"execution_profile": "unknown"}, {"vision_program": True},
    {"vision_program": {"enabled": True, "mode": "unsafe"}},
    {"vision_program": {"enabled": True, "max_sim_seconds": float("nan")}},
    {"vision_program": {"enabled": True, "max_actions_per_delegation": 2}},
    {"vision_program": {"enabled": True, "mode": "controller", "max_actions_per_delegation": True}},
])
def test_program_activation_is_explicit_and_bounded(invalid):
    with pytest.raises(ValueError):
        options({**EVALUATION, **invalid})
    with pytest.raises(ValueError):
        options(overrides={})


def python_case(files, exercise=False):
    config = dict(EVALUATION["vision_program"], python_environment=files, exercise_program=exercise)
    return options(dict(EVALUATION, vision_program=config))


@pytest.fixture
def approved_files(tmp_path):
    (tmp_path / "numpy-1-py3-none-any.whl").write_bytes(b"offline fixture")
    (tmp_path / "private.txt").write_text("excluded")
    return {"base_executables": [sys.executable], "wheelhouse": str(tmp_path)}


def test_python_environment_is_explicit_and_content_bound(approved_files, tmp_path):
    for invalid in (None, True, {}, dict(approved_files, network_access=True),
                    dict(approved_files, wheelhouse="relative"), dict(approved_files, base_executables=[]),
                    dict(approved_files, base_executables=["python"]), dict(approved_files, base_executables=True)):
        with pytest.raises(ValueError):
            python_case(invalid)
    case = python_case(approved_files)
    cfg = case["fast_policy_eval"]["vision_program"]
    key = eval_task_resume_name("Game", case)
    assert key != eval_task_resume_name("Game", options())
    assert key == eval_task_resume_name("Game", {"fast_policy_eval": case["fast_policy_eval"]})
    assert tmp_path.name not in key and sys.executable not in str(cfg)
    (tmp_path / "private.txt").write_text("still excluded")
    assert key == eval_task_resume_name("Game", python_case(approved_files))
    (tmp_path / "numpy-1-py3-none-any.whl").write_bytes(b"changed")
    assert key != eval_task_resume_name("Game", python_case(approved_files))
    with pytest.raises(ValueError, match="changed"), vision_workspace(object(), cfg, python_files=approved_files):
        pytest.fail("changed files must never reach the agent")
    (tmp_path / "numpy-1-py3-none-any.whl").rename(tmp_path / "other.whl")
    with pytest.raises(ValueError, match="NumPy"):
        python_case(approved_files)


def test_publication_interpreter_selection_is_opt_in_and_relative(approved_files):
    def publication(case):
        choices = build_application_choices(MANIFEST, case["fast_policy_eval"]["vision_program"])
        return next(c for c in choices if c.spec.name == "publish_policy")

    ordinary = publication(options())
    enabled = publication(python_case(approved_files))
    assert "python_executable" not in ordinary.spec.schema["properties"]
    assert "Dependencies must be installed in the host Python" in ordinary.instructions
    assert "python_executable" in enabled.spec.schema["properties"]
    assert "--no-index --find-links wheelhouse numpy" in enabled.instructions
    legacy = dict(entrypoint="main.py")
    assert ordinary.normalize(legacy) == enabled.normalize(legacy) == (None, dict(legacy, assets=[]))
    relative = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    selected = dict(legacy, python_executable=relative)
    assert enabled.normalize(selected) == (None, dict(selected, assets=[]))
    with pytest.raises(ValueError):
        ordinary.normalize(selected)
    for bad in (None, 1, "", sys.executable, "../" + relative, "python", "venv/Scripts/tool.exe", r"..\python"):
        with pytest.raises(ValueError):
            enabled.normalize(dict(legacy, python_executable=bad))


def test_dispatch_revalidates_program_budgets_and_binding():
    cfg = options()["fast_policy_eval"]["vision_program"]
    choices = build_application_choices(MANIFEST, cfg)
    by_name = {choice.spec.name: choice for choice in choices}
    assert "run_controller" not in {c.spec.name for c in build_application_choices(MANIFEST, dict(cfg, mode="trigger"))}
    fixed = by_name["run_fast_policy"]
    with pytest.raises(ValueError):
        fixed.normalize(dict(RULE, policy_id="a" * 64))
    with pytest.raises(ValueError):
        fixed.normalize(dict(action=FUNC, camera_ids=[0]))
    args = dict(policy_id="a" * 64, camera_id=0, max_sim_ms=1000, max_actions=2)

    def send(request, action=None):
        payload = {"action": action, "action_selection": {"name": "run_controller", "arguments": request}}
        return step_fast_policy(None, {1: payload}, {}, choices=choices, workspace=object())

    for bad in ({"camera_id": False}, {"max_sim_ms": 2001}, {"max_actions": 4}, {"policy_id": "../file"}):
        with pytest.raises(ValueError):
            send({**args, **bad})
    with pytest.raises(RuntimeError, match="does not match"):
        send(args, "extra action")


def test_native_application_choices_preserve_native_pairs_and_reject_mixed_batches(monkeypatch):
    from agent_ark.agent.api_agent import APIAgent
    from agent_ark.agent.simple_agent.tools import ToolRegistry
    from agent_ark.agent.simple_agent.types import ToolSpec

    def unexpected_xml(*_):
        pytest.fail("An application selection cannot be reparsed as task XML")

    monkeypatch.setattr(APIAgent, "_extract_action", unexpected_xml)
    cfg = options()["fast_policy_eval"]["vision_program"]
    choices = build_application_choices(MANIFEST, cfg)
    requests, executed = [], []
    capture = dict(camera_id=0, max_frames=2, max_sim_ms=500)
    policy = "a" * 64
    control = dict(policy_id=policy, camera_id=0, max_sim_ms=500, max_actions=2)
    responses = iter([
        (ToolCall("side", "side_effect", "{}"), ToolCall("bad", "capture_frames", json.dumps(capture))),
        (ToolCall("one", "capture_frames", json.dumps(capture)),),
        (ToolCall("two", "publish_policy", '{"entrypoint":"policy.py"}'),),
        (ToolCall("three", "run_controller", json.dumps(control)),),
        (ToolCall("four", "run_fast_policy", json.dumps(dict(action=FUNC, camera_ids=[0], policy_id=policy))),),
    ])

    class Model:
        async def complete(self, request):
            requests.append(request)
            return ModelCompletion("Selected.", tool_calls=next(responses))

    def setup(registry):
        registry.register(ToolSpec("side_effect", "Do something", '{"type":"object"}'),
                          lambda *_: executed.append(1))

    agent = SimpleAgent(model_backend=Model(), tool_setup=setup, simple_agent_config={
        "tools": {"limits": {"max_model_rounds": 2}}})
    try:
        agent.enable_application_choices(choices)
        rows = [agent.forward_with_trace(OBS) for _ in range(4)]
        assert not executed
        payloads = [row[0][1] for row in rows]
        assert [p["action_selection"]["name"] for p in payloads] == [
            "capture_frames", "publish_policy", "run_controller", "run_fast_policy"]
        assert [p["action"] for p in payloads[:3]] == [None] * 3
        assert payloads[3]["action"].startswith("<tool_call>")
        assert payloads[1]["action_selection"]["arguments"] == {"entrypoint": "policy.py", "assets": []}
        assert rows[0][1][1]["model_requests"][0]["status"] == "rejected"
        assert "batch_rejected" in str(requests[1].messages) and "run_controller" in str(requests[1].messages)
        retained = requests[2].messages
        selected = next(i for i, m in enumerate(retained) if m.tool_calls and m.tool_calls[0].call_id == "one")
        assert retained[selected + 1].tool_call_id == "one"
        assert "next observation" in retained[selected + 1].parts[0].text
        assert "oneOf" in next(t for t in requests[0].tools if t.name == "run_fast_policy").schema
        with pytest.raises(ValueError, match="unsupported tool schema"):
            ToolRegistry().register(next(t for t in requests[0].tools if t.name == "run_fast_policy"), lambda *_: ())
    finally:
        agent.close()


COMMAND = {"enabled": True, "executor": "local_experimental"}


def test_command_identity_and_activation_are_independent_of_record_tools(tmp_path):
    from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity

    def identity(**tools):
        return build_evaluation_identity({"agent_type": "simple", "provider": "codex",
                                          "simple_agent": {"tools": tools}})

    assert identity() == identity(command={"enabled": False})
    assert identity() != identity(command=COMMAND)
    assert identity(command=COMMAND) == identity(command=COMMAND, workspace_parent=str(tmp_path))
    assert identity(command=COMMAND) != identity(command=dict(COMMAND, max_sessions=1))
    agent = SimpleAgent()
    try:
        agent.enable_application_choices(build_application_choices(MANIFEST, None))
        with pytest.raises(ValueError, match="command"), agent.application_workspace(tmp_path):
            pytest.fail("Registration cannot implicitly enable command execution")
        assert "command" not in agent.configuration_summary()["tools"]
    finally:
        agent.close()


class ProgramEnv:
    max_attempts = 1
    max_steps_per_attempt = 6
    _selected_env_cfg = OVERRIDES
    policy_id = None

    def reset(self, **kwargs):
        return OBS, {"sub_env": {"reset": {"realtime": self.meta(10)}}}

    def meta(self, seq, n=0):
        return dict(episode_epoch="epoch", observation_seq=seq, logical_actions=n)

    def fast_policy_manifest(self):
        return MANIFEST

    def run_fast_policy(self, *args, **kwargs):
        raise AssertionError("Dynamic submissions must never invoke the fixed trigger")

    def transition(self, step, message, reward, n=0, **extra):
        return ({1: {"messages": [{"role": "user", "content": message}]}},
                {1: reward}, {"__all__": step == 4},
                {"attempt": {"index": 1, "done": step == 4}, "rollout": {"success": step == 4},
                 "sub_env": {"step": {"realtime": self.meta(10 + step, n)}}, **extra})

    def capture_frames(self, workspace, info, **kwargs):
        assert info["fast_policy_scope_revision"] == 7 and info["observation_seq"] == 10
        assert kwargs == dict(camera_id=0, max_frames=2, max_sim_ms=500)
        return self.transition(1, "frames saved", .25, fast_policy={"logical_actions_delta": 0},
                               capture_frames={"status": "captured"})

    def publish_policy(self, workspace, entrypoint, assets, info):
        assert info["observation_seq"] == 11
        self.policy_id = workspace.publish(entrypoint, assets).policy_id
        return self.transition(2, self.policy_id, .25, fast_policy={"logical_actions_delta": 0},
                               publish_policy={"status": "published", "policy_id": self.policy_id})

    def run_controller(self, program, info, **kwargs):
        assert info["observation_seq"] == 12 and program.policy_id == self.policy_id
        assert kwargs == dict(camera_id=0, max_actions=2, max_sim_ms=500)
        steps = [{"action": "Tap", "reward": {1: .5}}, {"action": "Tap", "reward": {1: .25}}]
        return self.transition(3, "two actions", .75, 2, fast_policy={"logical_actions_delta": 1},
                               controller={"logical_actions_delta": 2, "steps": steps})

    def step(self, payload, info):
        assert "action_selection" not in payload[1] and info["observation_seq"] == 13
        return self.transition(4, "done", .5, 3)


@pytest.mark.parametrize('decision_budget,expected', [(None, 140), (150, 150)])
def test_runner_auto_publication_limit_survives_attempt_reset(decision_budget, expected):
    class Env(ProgramEnv):
        max_attempts = 2
        max_steps_per_attempt = 70

        def reset(self, **kwargs):
            self.attempt = 1
            self.sequence = 10
            self.ids = []
            return OBS, {'attempt': {'index': 1}, 'sub_env': {'reset': {'realtime': self.meta(self.sequence)}}}

        def transition(self, *, done=False, **extra):
            self.sequence += 1
            final = done and self.attempt == self.max_attempts
            info = {'attempt': {'index': self.attempt, 'done': done, 'auto_reset': done and not final},
                    'rollout': {'success': final}, 'sub_env': {'step': {'realtime': self.meta(self.sequence)}},
                    **extra}
            if done and not final:
                self.attempt += 1
                info['sub_env']['reset'] = {'realtime': self.meta(self.sequence)}
            return OBS, {}, {'__all__': final}, info

        def publish_policy(self, workspace, entrypoint, assets, info):
            assert workspace.max_unique_publications == expected
            if self.ids:
                assert workspace.resolve(self.ids[0]).policy_id == self.ids[0]
            program = workspace.publish(entrypoint, assets)
            self.ids.append(program.policy_id)
            return self.transition(fast_policy={'logical_actions_delta': 0},
                                   publish_policy={'status': 'published', 'policy_id': program.policy_id})

        def step(self, payload, info):
            assert 'EndAttempt' in payload[1]['action']
            assert len(self.ids) == 65 * self.attempt
            return self.transition(done=True)

    class Planner:
        def reset(self):
            self.turn = 0

        def enable_application_choices(self, choices):
            assert 'publish_policy' in {choice.spec.name for choice in choices}

        @contextmanager
        def application_workspace(self, directory, **_):
            self.root = Path(directory)
            yield

        def forward_with_details(self, obs):
            self.turn += 1
            if self.turn in (66, 132):
                return {1: {'action': '<tool_call>{"name":"EndAttempt","arguments":{}}</tool_call>'}}
            (self.root / 'policy.py').write_text(f'x={self.turn}', encoding='utf-8')
            return {1: {'action': None, 'action_selection': {'name': 'publish_policy',
                                                           'arguments': {'entrypoint': 'policy.py'}}}}

    evaluation = {**EVALUATION, 'vision_program': dict(EVALUATION['vision_program'], max_unique_publications='auto')}
    if decision_budget is not None:
        evaluation['fast_policy_tool_turn_budget'] = decision_budget
    case = dict(case_id='auto-publications', task_name='Game', group_seed=1, max_attempts=2, **options(evaluation))
    model = dict(agent=Planner(), name='scripted', model='scripted', provider=None, base_url=None, api_key_env=None,
                 agent_type='simple')
    env = Env()
    result = evaluate_case(env, model, case)
    assert result['rollout_success'] and result['turns'] == 132
    assert len(set(env.ids)) == 130
    assert result['fast_policy_eval']['vision_program']['max_unique_publications'] == 'auto'
    assert result['fast_policy_eval']['effective_max_unique_publications'] == expected
    assert result['fast_policy_eval']['effective_tool_turn_budget'] == expected
    assert eval_task_resume_name('Game', result) == eval_task_resume_name('Game', case)


def test_simple_codex_standard_runner_shares_only_the_case_command_directory(approved_files, tmp_path):
    """Exercise the actual host shell, publication registry and structured Codex parser, offline."""
    model = build_model_runtimes([{
        "name": "planner", "agent_type": "simple", "provider": "codex", "reasoning_effort": "ultra",
        "simple_agent": {"tools": {"command": COMMAND}},
    }])[0]
    case = dict(case_id="test", task_name="Game", group_seed=1, **python_case(approved_files, exercise=True))
    agent = model["agent"]
    backend = agent._backend
    requests, roots = [], []

    class Env(ProgramEnv):
        def capture_frames(self, workspace, info, **kwargs):
            roots.append(workspace.root)
            assert (workspace.root / "wheelhouse").is_dir()
            return super().capture_frames(workspace, info, **kwargs)

    env = Env()
    source = "def on_sample(rgb, sample, state): return 'wait'"
    if os.name == "nt":
        command = (f'Set-Content -LiteralPath model.py -Encoding Ascii -Value "{source}"\n'
                   '& $env:AGENTARK_PYTHON_1 --version')
    else:
        command = f'printf "%s\\n" "{source}" > model.py\n"$AGENTARK_PYTHON_1" --version'

    async def complete(request):
        requests.append(request)
        names = {tool.name for tool in request.tools}
        assert names == {"submit_action", "capture_frames", "publish_policy", "run_controller", "run_fast_policy",
                         "exec_command", "write_stdin", "cancel_command", "view_workspace_image"}
        turn = len(requests)
        if turn == 1:
            assert "create your own Python venv" in str(request.messages)
            assert tmp_path.name not in str(request.messages)
            name, args = "capture_frames", dict(camera_id=0, max_frames=2, max_sim_ms=500)
        elif turn == 2:
            name, args = "exec_command", dict(cmd=command, yield_time_ms=5000)
        elif turn == 3:
            assert (roots[0] / "model.py").read_text().strip() == source
            assert any(m.tool_call_id == "t2" and "Python 3." in str(m.parts) for m in request.messages)
            name, args = "publish_policy", dict(entrypoint="model.py")
        elif turn == 4:
            name, args = "run_controller", dict(policy_id=env.policy_id, camera_id=0, max_actions=2, max_sim_ms=500)
        else:
            name, args = "submit_action", dict(format="tool_call", content='{"name":"Tap","arguments":{}}')
        return backend._parse(json.dumps({"text": "Next.", "tool_calls": [
            {"id": f"t{turn}", "name": name, "arguments_json": json.dumps(args)}]}), request)

    backend.complete = complete
    try:
        result = evaluate_case(env, model, case)
        assert len(requests) == 5 and result["turns"] == 4
        assert not roots[0].exists() and agent._application_root is None and not agent._states
        assert not backend._config()["features"]["shell_tool"]
        calls = result["steps"][1]["raw_response_by_agent"]["1"]["model_requests"]
        assert calls[0]["parameters"]["reasoning_effort"] == "ultra"
        assert calls[0]["tool_calls"][0]["name"] == "exec_command"
        assert result["steps"][1]["published_program"]["source"].strip() == source
        assert result["steps"][2]["logical_actions_delta"] == 2
        assert result["attempt_rewards"][0]["logical_actions"] == 3
    finally:
        agent.close()


def test_simple_command_preview_scope_changes_and_failure_cleanup(monkeypatch, tmp_path):
    from agent_ark.agent.simple_agent.command import CommandWorkspace
    from agent_ark.agent.simple_agent.types import AgentReuseError
    from importlib.resources import files
    from agent_ark.utils.parse_utils import parse_system_task_prompt

    wrapper = parse_system_task_prompt(files("agent_ark.ark_env").joinpath(
        "info", "system_prompt_func.txt").read_text(encoding="utf-8"))[0]
    obs = {1: {"messages": [{"role": "system", "content": wrapper}, *OBS[1]["messages"]]}}
    seen = []
    original = CommandWorkspace.cancel_all

    def cancel(work):
        seen.append("cancel")
        return original(work)

    class Model:
        async def complete(self, request):
            if seen:
                raise RuntimeError("synthetic interruption")
            return ModelCompletion("Done.", tool_calls=(ToolCall("normal", "submit_action",
                json.dumps({"format": "tool_call", "content": json.dumps(FUNC)})),))

    monkeypatch.setattr(CommandWorkspace, "cancel_all", cancel)
    agent = SimpleAgent(model_backend=Model(), simple_agent_config={"tools": {"command": COMMAND}})
    try:
        agent.enable_application_choices(build_application_choices(MANIFEST, options()["fast_policy_eval"]["vision_program"]))
        with pytest.raises(RuntimeError, match="synthetic interruption"), agent.application_workspace(tmp_path):
            preview = str(agent.build_request_messages(obs))
            assert "exec_command" in preview and "Do not output code" not in preview
            with pytest.raises(AgentReuseError, match="single agent"):
                agent.forward_with_details({1: obs[1], 2: obs[1]})
            assert not agent._states and not list(tmp_path.iterdir())
            assert agent.forward_with_details(obs)[1]["action"].startswith("<tool_call>")
            next_obs = {1: {"messages": [{"role": "user", "content": "Auto-reset started attempt 2."}]}}
            agent.build_request_messages(next_obs)
            assert not seen
            agent.forward_with_details(next_obs)
        assert len(seen) >= 2 and not agent._states and agent._application_root is None
    finally:
        agent.close()


def test_simple_command_exit_allows_only_read_only_transition_review(tmp_path):
    from agent_ark.agent.simple_agent.types import AgentReuseError
    feedback = {"summary": "No defects.", "information_reveal_assessment": {
        "classification": "complete_initially", "evidence": "Visible.", "attempts_considered": [1]},
        "task_defects": [], "non_defect_observations": [], "uncertainties": []}

    class Model:
        async def complete(self, request):
            names = {tool.name for tool in request.tools}
            if "submit_action" in names:
                assert "exec_command" in names
                return ModelCompletion("Selected.", tool_calls=(ToolCall("done", "submit_action",
                    json.dumps({"format": "tool_call", "content": json.dumps(FUNC)})),))
            assert names == {"list_files", "view_image", "view_transition"}
            return ModelCompletion("<player_feedback>" + json.dumps(feedback) + "</player_feedback>")

    agent = SimpleAgent(model_backend=Model(), simple_agent_config={
        "tools": {"enabled": True, "workspace_parent": str(tmp_path), "command": COMMAND}})
    root = tmp_path / "case"
    root.mkdir()
    try:
        agent.enable_transition_tools()
        agent.enable_application_choices(build_application_choices(MANIFEST, options()["fast_policy_eval"]["vision_program"]))
        with agent.application_workspace(root):
            agent.forward_with_details(OBS)
        assert agent._states[1].commands is None
        with pytest.raises(AgentReuseError, match="Reset"):
            agent.forward_with_details(OBS)
        assert agent.collect_transition_feedback(OBS[1], agent_idx=1)["status"] == "ok"
        agent.reset()
        assert not agent._states
    finally:
        agent.close()


@pytest.mark.parametrize("timeout_s,context_timeout", [(10, 0.2), (0.2, 10)])
def test_simple_command_poll_cannot_outlive_decision_limit(timeout_s, context_timeout):
    import asyncio
    import time
    from agent_ark.agent.simple_agent.types import AgentLimitError

    class Model:
        async def complete(self, request):
            cmd = "Start-Sleep -Seconds 10" if os.name == "nt" else "sleep 10"
            return ModelCompletion("", tool_calls=(ToolCall("slow", "exec_command",
                json.dumps({"cmd": cmd, "yield_time_ms": 5000})),))

    agent = SimpleAgent(model_backend=Model(), timeout_s=timeout_s, simple_agent_config={
        "tools": {"command": COMMAND}, "context": {"timeout_seconds": context_timeout}})
    start = time.monotonic()
    try:
        with pytest.raises((AgentLimitError, asyncio.TimeoutError)):
            agent.forward_with_details(OBS)
    finally:
        agent.close()
    assert time.monotonic() - start < 4


def test_sdk_workspace_offline_venv_is_case_local(approved_files, tmp_path, monkeypatch):
    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": None}])[0]
    case = dict(case_id="test", task_name="Game", group_seed=1, **python_case(approved_files, exercise=True))
    assert case["fast_policy_eval"]["vision_program"]["exercise_prompt_version"] == 4
    relative = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    agent, roots = model["agent"], []
    monkeypatch.setenv("PIP_INDEX_URL", "private-endpoint")

    class Env(ProgramEnv):
        def publish_policy(self, workspace, entrypoint, assets, info, python_executable):
            assert workspace.root == roots[0] and python_executable == relative
            assert entrypoint == "model.py" and assets == []
            return self.transition(4, "invalid_program", 0, fast_policy={"logical_actions_delta": 0},
                                   publish_policy={"status": "invalid_program"})

    def start(**kwargs):
        root = Path(kwargs["cwd"])
        roots.append(root)
        config = kwargs["config"]
        assert config["sandbox_workspace_write"]["network_access"] is False
        policy = config["shell_environment_policy"]
        env = policy["set"]
        assert policy["inherit"] == "none" and "PIP_INDEX_URL" not in env
        assert env["PIP_NO_INDEX"] == env["PIP_REQUIRE_VIRTUALENV"] == "1"
        assert env["AGENTARK_PYTHON_1"] == sys.executable
        assert env["PIP_FIND_LINKS"] == (root / "wheelhouse").as_uri()
        if os.name == "nt":
            assert ".EXE" in env["PATHEXT"]
        wheel, = (root / "wheelhouse").iterdir()
        assert wheel.read_bytes() == b"offline fixture"
        assert not wheel.samefile(tmp_path / wheel.name)

        def run(prompt, **kwargs):
            assert "create your own Python venv" in prompt and "through the menu" not in prompt
            assert relative in prompt and "AGENTARK_PYTHON_1" in prompt
            assert "Use only installed dependencies" not in prompt
            assert sys.executable not in prompt and tmp_path.name not in prompt
            reply = envelope("publish_policy", entrypoint="model.py", python_executable=relative)
            return SimpleNamespace(final_response=reply, items=[])

        return SimpleNamespace(run=run)

    agent._sandbox_cls = SimpleNamespace(workspace_write="workspace_write")
    agent._approval_mode_cls = SimpleNamespace(deny_all="deny_all")
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=start)
    result = evaluate_case(Env(), model, case)
    assert not roots[0].exists() and not agent._application_pythons
    assert result["steps"][0]["fast_policy_selection"]["arguments"]["python_executable"] == relative
    assert tmp_path.name not in str(result) and sys.executable not in str(result)
    from agent_ark.ark_eval.run_api_agent import _eval_case_model_resume_key, _eval_result_resume_key, build_error_result
    from agent_ark.ark_eval.run_parallel_api_eval import build_parallel_eval_jobs, _parallel_job_resume_key
    key = _eval_case_model_resume_key(case, model)
    assert _eval_result_resume_key(result) == key
    assert _eval_result_resume_key(build_error_result(model, case, TimeoutError())) == key
    job, = build_parallel_eval_jobs([case], [{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                             "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": None}])
    assert _parallel_job_resume_key(job) == key
    assert result["fast_policy_eval"]["vision_program"]["codex_transport_version"] == 3
    old = eval_task_resume_name("Game", case)
    assert key[0] != old and _eval_case_model_resume_key(case, dict(model, agent_type="simple"))[0] == old
    legacy = dict(case, **options())
    assert _eval_case_model_resume_key(legacy, model)[0] == eval_task_resume_name("Game", legacy)


def test_codex_resubmits_rejected_application_once_before_dispatch(approved_files, monkeypatch):
    """Offline replay of a completed SDK response with U+0019 after a publication."""
    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": 30}])[0]
    agent = model["agent"]
    case = dict(case_id="test", task_name="Game", group_seed=1, **python_case(approved_files))
    relative = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
    clean = ('<agentark>{"name":"publish_policy","arguments":{"entrypoint":"chest2.py",'
             '"python_executable":"' + relative + '"}}</agentark>')
    initial = clean + "\x19"
    launches, prompts, dispatched = [], [], []
    settings = {"features": {"multi_agent": False, "multi_agent_v2": False},
                "agents": {"enabled": False}, "unrelated": "do-not-log"}

    class Env(ProgramEnv):
        def publish_policy(self, workspace, entrypoint, assets, info, python_executable):
            assert len(prompts) == 2 and info["observation_seq"] == 10
            dispatched.append((entrypoint, assets, python_executable))
            return self.transition(4, "invalid_program", 0, fast_policy={"logical_actions_delta": 0},
                                   publish_policy={"status": "invalid_program"})

    class FakeSDK:
        def __init__(self, config):
            self._client = self
            self.cwd = config.cwd
            launches.append(config.config_overrides)

        def request(self, method, params, *, response_model):
            assert method == "config/read" and params == {"cwd": self.cwd, "includeLayers": False}
            launches.append(method)
            return response_model(config=settings)

        def thread_start(self, **kwargs):
            assert launches[-1] == "config/read"
            for section in ("agents", "features"):
                for key in settings[section]:
                    assert kwargs["config"][section][key] is False
            launches.append("thread")
            return self

        def run(self, prompt, **kwargs):
            assert not dispatched
            prompts.append(prompt)
            items = [SimpleNamespace(type="userMessage"), SimpleNamespace(type="reasoning")]
            if len(prompts) == 1:
                items.append(SimpleNamespace(type="commandExecution", command="build-once", aggregated_output="ok",
                                             exit_code=0, duration_ms=8, status="completed"))
            items.append(SimpleNamespace(type="agentMessage"))
            return SimpleNamespace(final_response=initial if len(prompts) == 1 else clean, items=items,
                                   status=SimpleNamespace(value="completed"),
                                   usage={"total": {"total_tokens": 100 + len(prompts)}})

        def close(self):
            launches.append("close")

    monkeypatch.setitem(sys.modules, "openai_codex", SimpleNamespace(
        Codex=FakeSDK, CodexConfig=SimpleNamespace, ApprovalMode=SimpleNamespace(deny_all="deny_all"),
        Sandbox=SimpleNamespace(workspace_write="workspace_write")))
    result = evaluate_case(Env(), model, case)
    assert launches == [("agents.enabled=false", "features.multi_agent=false", "features.multi_agent_v2=false"),
                        "config/read", "thread", "close"]
    assert result["turns"] == 1 and dispatched == [("chest2.py", [], relative)]
    assert len(prompts) == 2 and "resubmit" in prompts[1] and "Fast policy capability" not in prompts[1]
    trace = result["steps"][0]["raw_response_by_agent"]["1"]
    assert trace["assistant_raw"] == clean and "do-not-log" not in str(trace)
    first, retry = trace["model_requests"]
    assert first["completion"] == initial and retry["completion"] == clean
    assert first["status"] == retry["status"] == "completed"
    assert first["submission_status"] == "rejected" and retry["submission_status"] == "accepted"
    assert first["usage"]["total"]["total_tokens"] == 101
    assert trace["usage"] == retry["usage"] == {"total": {"total_tokens": 102}}
    assert retry["request_messages"] == [{"role": "user", "content": [{"type": "text", "text": prompts[1]}]}]
    assert not retry["request_images"]
    assert retry["request_transport"]["verified_player_flags"] == dict.fromkeys(agent._PLAYER_FLAGS, False)
    assert [e["kind"] for e in trace["agent_events"] if e["kind"] != "codex_item"] == [
        "codex_command", "codex_application_correction"]
    assert agent._verified_player_flags is None and not agent._threads


def test_sdk_workspace_program_rollout_and_logical_action_accounting(monkeypatch):
    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": None}])[0]
    case = dict(case_id="test", task_name="Game", group_seed=1, **options())
    program = "def on_sample(rgb, sample, state):\n    return 'wait'\n"
    starts, prompts = [], []
    env = ProgramEnv()
    agent = model["agent"]
    monkeypatch.setenv("TEST_API_KEY", "not-a-model-input")

    def start(**kwargs):
        root = Path(kwargs["cwd"])
        assert not list(root.iterdir())
        starts.append(kwargs)

        def run(prompt, **kwargs):
            prompts.append(prompt)
            items = []
            if len(prompts) == 1:
                reply = envelope("capture_frames", camera_id=0, max_frames=2, max_sim_ms=500)
            elif len(prompts) == 2:
                (root / "model.py").write_bytes(program.encode())
                items.append(SimpleNamespace(type="commandExecution", command="python --version",
                                             aggregated_output="python", exit_code=0, duration_ms=8, status="completed"))
                reply = envelope("publish_policy", entrypoint="model.py")
            elif len(prompts) == 3:
                assert env.policy_id in prompt
                reply = envelope("run_controller", policy_id=env.policy_id, camera_id=0, max_actions=2, max_sim_ms=500)
            else:
                reply = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
            return SimpleNamespace(final_response=reply, items=items)

        return SimpleNamespace(run=run)

    agent._sandbox_cls = SimpleNamespace(workspace_write="workspace_write")
    agent._approval_mode_cls = SimpleNamespace(deny_all="deny_all")
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=start)
    result = evaluate_case(env, model, case)
    assert result["turns"] == 4 and result["total_reward"] == 1.75
    assert result["attempt_rewards"][0]["logical_actions"] == 3
    assert len(starts) == 1 and not Path(starts[0]["cwd"]).exists() and not agent._threads
    assert starts[0]["approval_mode"] == "deny_all"
    policy = starts[0]["config"]["shell_environment_policy"]
    assert policy["inherit"] == "none" and "TEST_API_KEY" not in policy["set"]
    assert "publish_policy" in prompts[0] and "publish_policy" not in prompts[1]
    assert all("Fast policy capability" in prompt and "private telemetry" not in prompt for prompt in prompts)
    assert "def on_sample(rgb" not in prompts[2]
    assert result["steps"][1]["raw_response_by_agent"]["1"]["agent_events"][0]["exit_code"] == 0
    record = build_eval_trajectory_record(result=result, case=case, model_runtime=model,
                                           history_snapshot={}, prefix_attempts=None, include_agent_trace=False)
    capture, publish, control = record["fast_policy_delegations"]
    assert capture["capture_frames"]["status"] == "captured"
    assert publish["published_program"]["source"] == program
    assert len(control["controller"]["steps"]) == 2


def test_exercise_objective_is_case_local_and_has_separate_resume_key():
    exercise = options({**EVALUATION, "vision_program": {**EVALUATION["vision_program"], "exercise_program": True}})
    default = options()
    assert eval_task_resume_name("Game", exercise) != eval_task_resume_name("Game", default)
    cfg = exercise["fast_policy_eval"]
    assert cfg["vision_program"]["exercise_prompt_version"] == 3
    previous = {"fast_policy_eval": dict(cfg, vision_program=dict(cfg["vision_program"], exercise_prompt_version=2))}
    assert eval_task_resume_name("Game", exercise) != eval_task_resume_name("Game", previous)
    for case, enabled in ((exercise, True), (default, False)):
        choices = build_application_choices(MANIFEST, case["fast_policy_eval"]["vision_program"])
        agent = CodexAgent(action_transport="legacy")
        agent.enable_application_choices(choices)
        messages = agent.build_request_messages(OBS)[1]
        prompt = agent._messages_to_prompt(messages, agent_idx=1)
        assert ("multiple physical actions from live gameplay pixels" in prompt) is enabled
        if enabled:
            assert "First decision only: submit capture_frames" in messages[0]["content"]
            assert prompt.index("live visual controller") < prompt.index("Visible control")
            objective = messages[0]["content"]
            assert "one brief block per turn" in objective and "workspace shell" in objective
            assert objective.index("publish_policy") < objective.index("run_controller") < objective.index("active play")
            agent._threads[1] = object()
            assert "First decision only" not in str(agent.build_request_messages(OBS))


@pytest.mark.parametrize("kwargs", [
    {}, {"sandbox": "workspace_write", "context_mode": "lean"},
    {"sandbox": "workspace_write", "thread_mode": "per_turn"},
    {"sandbox": "workspace_write", "black_box_playtest": True},
    {"sandbox": "workspace_write", "cwd": "elsewhere"},
])
def test_program_never_promotes_other_shell_settings(tmp_path, kwargs):
    agent = CodexAgent(**kwargs)
    agent.enable_application_choices(build_application_choices(MANIFEST, None))
    with pytest.raises(ValueError, match="workspace_write"), agent.application_workspace(tmp_path):
        pytest.fail("incompatible profiles must never open a workspace")


def test_program_workspace_reclaimed_on_bad_selection():
    model = build_model_runtimes([{"name": "planner", "provider": "codex", "codex_action_transport": "legacy",
                                  "codex_context_mode": "default", "sandbox": "workspace_write", "timeout_s": None}])[0]
    case = dict(case_id="test", task_name="Game", group_seed=1, **options())
    agent = model["agent"]
    roots = []

    def malformed(*args, **kwargs):
        roots.append(agent._application_root)
        return CodexRunOutput("<agentark>{bad json}</agentark>")

    agent._run_codex_with_timeout = malformed
    with pytest.raises(ValueError, match="finite") as failure:
        evaluate_case(ProgramEnv(), model, case)
    assert len(roots) == 1 and not roots[0].exists() and agent._application_root is None
    assert failure.value._agentark_partial_rollout["failed_turn"]["env_action_status"] == "not_submitted"


def test_prefix_exports_retain_all_controller_steps_without_reset_state():
    attempt = {"index": 1, "auto_reset": True, "next_attempt_group_seed": 123}
    control = {"steps": [{"attempt": attempt, "action": "Tap"}]}
    selection = {"name": "run_controller", "arguments": {}}
    step = {"turn_index": 0, "fast_policy_selection": selection, "info": {"attempt": attempt, "controller": control}}
    result = {**options(), "steps": [step, {"turn_index": 1, "fast_policy_selection": selection,
                                           "info": {"attempt": {"index": 2}}}]}
    record = build_eval_trajectory_record(result=result, case={}, model_runtime={},
                                           history_snapshot={1: [[]]}, prefix_attempts=1)
    assert len(record["fast_policy_delegations"]) == 1 and len(record["agent_trace"]["steps"]) == 1
    assert "next_attempt_group_seed" not in str(record)
    assert record["fast_policy_delegations"][0]["controller"]["steps"][0]["action"] == "Tap"
    assert attempt["next_attempt_group_seed"] == 123


def test_legacy_single_func_adapter_receives_native_type_without_program_fallback():
    from agent_ark.agent.simple_agent.action_submission import AlternateSubmission
    from agent_ark.ark_eval.run_api_agent import _run_case_rollout
    from agent_ark.interaction.application import selected_func

    class Legacy:
        def reset(self):
            self.registered = None

        def enable_alternate_submission(self, submission):
            assert isinstance(submission, AlternateSubmission)
            assert "submit_action or run_fast_policy" in submission.native_instructions()
            self.registered = submission

        def forward_with_details(self, obs):
            action, arguments = self.registered.normalize(RULE)
            return {1: {"action": selected_func(action),
                        "action_selection": {"name": self.registered.spec.name, "arguments": arguments}}}

    class Env(ProgramEnv):
        def run_fast_policy(self, code_act, **kwargs):
            assert kwargs["source"] == RULE["source"]
            return self.transition(4, "done", .5, 1)

    case = dict(case_id="test", task_name="Game", group_seed=1)
    agent = Legacy()
    runtime = {"name": "legacy", "agent": agent}
    result = _run_case_rollout(Env(), runtime, {**case, **options({"fast_policy": True})})
    assert result["rollout_success"] and result["fast_policy_eval"]["enabled"]
    agent.application_workspace = lambda root: None
    with pytest.raises(ValueError, match="compatible agent"):
        _run_case_rollout(Env(), runtime, {**case, **options()})
    assert agent.registered is None


def test_program_sdk_image_audit_records_only_sent_bytes_and_preserves_input_order(tmp_path):
    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write", timeout_s=None)
    agent._text_input_cls = lambda text: {"type": "text", "text": text}
    agent._image_input_cls = lambda url: {"type": "image", "url": url}
    sent, assets = [], {}

    def run(inputs, **kwargs):
        sent.append(inputs)
        return SimpleNamespace(final_response='<tool_call>{"name":"Tap","arguments":{}}</tool_call>', items=[])

    agent._get_thread = lambda _: SimpleNamespace(run=run)
    raw = encode_png(b"\x01\x02\x03" * 2, 2, 1)
    digest = hashlib.sha256(raw).hexdigest()
    url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    image = {"type": "image_url", "image_url": {"url": url}}
    obs = {1: {"messages": [{"role": "user", "content": [image, image]}]}}
    _, ordinary = forward_agent_with_trace(agent, obs, image_assets=assets)
    assert "model_requests" not in ordinary["1"] and not assets
    agent.enable_application_choices(build_application_choices(MANIFEST, None))
    with agent.application_workspace(tmp_path):
        _, trace = forward_agent_with_trace(agent, obs, image_assets=assets)
    request = trace["1"]["model_requests"][0]
    assert request["request_transport"]["image_count"] == 2
    assert [part["url"] for part in sent[-1][1:]] == [url, url]
    parts = request["request_messages"][0]["content"]
    assert parts[0] == sent[-1][0]
    assert [part["image_url"]["url"] for part in parts[1:]] == ["agentark-trace-image:" + digest] * 2
    assert list(assets) == [digest] and assets[digest]["data_url"] == url and url not in str(request)
    assert [(image["part_index"], image["sha256"], image["bytes"], image["width"], image["height"])
            for image in request["request_images"]] == [(index, digest, len(raw), 2, 1) for index in (1, 2)]


@pytest.mark.parametrize("filename", ["system_prompt_func.txt", "system_prompt_func_brief_rationale.txt",
                                      "system_prompt_func_zh.txt"])
def test_program_sdk_replaces_only_known_func_output_format(tmp_path, filename):
    from importlib.resources import files
    from agent_ark.utils.parse_utils import parse_system_task_prompt

    template = files("agent_ark.ark_env").joinpath("info", filename).read_text(encoding="utf-8")
    wrapper = parse_system_task_prompt(template)[0]
    messages = [{"role": "system", "content": [{"type": "text", "text": wrapper}]},
                {"role": "user", "content": "Original task and visible observation"}]
    obs = {1: {"messages": messages}}
    sent = []

    def run(inputs, **kwargs):
        sent.append(inputs)
        return SimpleNamespace(final_response='<tool_call>{"name":"Tap","arguments":{}}</tool_call>', items=[])

    agent = CodexAgent(action_transport="legacy", sandbox="workspace_write", timeout_s=None)
    agent._sandbox_cls = SimpleNamespace(workspace_write="workspace_write")
    agent._approval_mode_cls = SimpleNamespace(deny_all="deny_all")
    agent._ensure_codex = lambda: SimpleNamespace(thread_start=lambda **kw: SimpleNamespace(run=run))
    expected = CodexAgent(action_transport="legacy")._messages_to_prompt(messages, agent_idx=1)
    agent.forward_with_details(obs)
    assert sent.pop() == expected
    agent.reset()
    exercise = options({**EVALUATION, "vision_program": {**EVALUATION["vision_program"], "exercise_program": True}})
    agent.enable_application_choices(build_application_choices(MANIFEST, exercise["fast_policy_eval"]["vision_program"]))
    with agent.application_workspace(tmp_path):
        agent.forward_with_details(obs)
        agent.forward_with_details(OBS)
        custom = {"role": "system", "content": wrapper + "\nCustom environment instruction"}
        assert agent._workspace_pin(custom) == custom
    first, second = sent
    assert first.index("First decision only: submit capture_frames") < first.index("Original task")
    assert "First decision only" not in second
    for prompt in sent:
        assert "<think>" not in prompt and "Do not output any code." not in prompt
        assert "Briefly explain your intended action" not in prompt
        assert "<agentark>" in prompt and "<tool_call>" in prompt and "workspace shell" in prompt
    assert messages[0]["content"][0]["text"] == wrapper
