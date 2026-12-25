"""Offline tests for the Codex app-server dynamic-tool selection boundary."""
from __future__ import annotations

import json
import sys
import threading
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest

from agent_ark.agent.codex_native_tools import NativeSubmissionError, NativeToolTransport
from agent_ark.interaction.application import ApplicationChoice, ApplicationSpec, selected_func


def choice(name="run_fast_policy", *, action=None):
    def normalize(arguments):
        if set(arguments) != {"ticks"} or type(arguments["ticks"]) is not int or arguments["ticks"] < 1:
            raise ValueError("Expected positive ticks")
        return action, arguments

    return ApplicationChoice(
        ApplicationSpec(name, "Select a bounded application operation", json.dumps({
            "type": "object", "properties": {"ticks": {"type": "integer", "minimum": 1}},
            "required": ["ticks"], "additionalProperties": False,
        })), "Use positive ticks.", normalize,
    )


def request(*, thread="thread-1", turn="turn-1", call="call-1", tool="submit_action", arguments=None):
    return {"threadId": thread, "turnId": turn, "callId": call, "tool": tool,
            "arguments": {"format": "raw", "content": "wait"} if arguments is None else arguments}


def item(call, **overrides):
    return SimpleNamespace(root=SimpleNamespace(**{
        "type": "dynamicToolCall", "id": "sdk-item-1", "namespace": None, "tool": call["tool"],
        "status": "completed", "success": True, "arguments": call["arguments"], **overrides,
    }))


def result(call, *, items=None, status="completed", turn_id=None):
    return SimpleNamespace(id=turn_id or call["turnId"], status=status, final_response=None,
                           items=[item(call)] if items is None else items)


@pytest.mark.parametrize(("format", "content", "expected"), [
    ("tool_call", '{"name":"Tap","arguments":{"text":"<literal>"}}',
     '<tool_call>{"name":"Tap","arguments":{"text":"\\u003cliteral\\u003e"}}</tool_call>'),
    ("code", "public sealed class AgentAction : CodeAction { }", "public sealed class AgentAction : CodeAction { }"),
    ("params", "left, 0.25", "<params>left, 0.25</params>"),
    ("raw", "wait", "wait"),
])
def test_native_submission_translates_existing_action_formats(format, content, expected):
    transport = NativeToolTransport(())
    slot = transport.begin("thread-1")
    call = request(arguments={"format": format, "content": content})
    reply = transport.handle_request("item/tool/call", call)
    assert reply["success"] is True
    assert "has not executed" in reply["contentItems"][0]["text"]
    selection = transport.finish(slot, result(call))
    assert selection.action == expected and selection.action_selection is None
    assert selection.audit["calls"][0]["arguments"] == call["arguments"]
    assert selection.audit["sdk_item_id"] == "sdk-item-1"
    assert selection.audit["status"] == "accepted"


@pytest.mark.parametrize("with_func", [False, True])
def test_application_choice_has_direct_parameters_and_normalizes_once(with_func):
    action = {"name": "Tap", "arguments": {"text": "<x>"}} if with_func else None
    transport = NativeToolTransport((choice(action=action),))
    registrations = transport.registrations
    assert [spec["name"] for spec in registrations] == ["submit_action", "run_fast_policy"]
    assert registrations[1]["inputSchema"]["required"] == ["ticks"]
    assert all(spec["type"] == "function" and spec["deferLoading"] is False for spec in registrations)
    slot = transport.begin("thread-1")
    call = request(tool="run_fast_policy", arguments={"ticks": 2})
    assert transport.handle_request("item/tool/call", call)["success"] is True
    selection = transport.finish(slot, result(call))
    assert selection.action_selection == {"name": "run_fast_policy", "arguments": {"ticks": 2}}
    assert selection.action == selected_func(action)
    assert not transport.handle_request("item/tool/call", call)["success"]


def test_registrations_are_detached_and_disallow_collision():
    transport = NativeToolTransport((choice(),))
    registrations = transport.registrations
    registrations[0]["inputSchema"].clear()
    assert transport.registrations[0]["inputSchema"]["required"] == ["format", "content"]
    with pytest.raises(ValueError, match="distinct"):
        NativeToolTransport((choice("submit_action"),))


@pytest.mark.parametrize("call", [
    request(arguments={"format": "params", "content": "<params>nested</params>"}),
    request(arguments={"format": "tool_call", "content": '{"name":"Tap","name":"Bad","arguments":{}}'}),
    request(arguments={"format": "tool_call", "content": '{"name":"Tap","arguments":{"x":1e999}}'}),
    request(arguments={"format": "raw", "content": "x" * 131072}),
    request(arguments={"format": "raw", "content": "\ud800"}),
    request(arguments={"format": "raw", "content": 123}),
    request(arguments={"format": "raw", "content": "x", "extra": True}),
    request(tool="run_fast_policy", arguments={"ticks": True}),
    request(tool="run_fast_policy", arguments={"ticks": 0}),
    request(tool="unavailable"),
    {**request(), "namespace": "foreign"},
    {**request(), "callId": None},
])
def test_invalid_native_arguments_never_return_selection(call):
    transport = NativeToolTransport((choice(),))
    slot = transport.begin("thread-1")
    assert not transport.handle_request("item/tool/call", call)["success"]
    with pytest.raises(NativeSubmissionError) as error:
        transport.finish(slot, result(call))
    assert error.value.audit["status"] == "rejected"
    assert error.value.audit["calls"][0]["status"] == "rejected"


def test_duplicate_submission_rejects_whole_turn_then_fresh_turn_can_correct():
    transport = NativeToolTransport((choice(),))
    slot = transport.begin("thread-1")
    first = request()
    second = request(call="call-2", tool="run_fast_policy", arguments={"ticks": 1})
    assert transport.handle_request("item/tool/call", first)["success"]
    assert not transport.handle_request("item/tool/call", second)["success"]
    with pytest.raises(NativeSubmissionError, match="exactly one") as rejected:
        transport.finish(slot, result(first, items=[item(first), item(second)]))
    assert rejected.value.audit["call_count"] == 2

    correction = transport.begin("thread-1")
    assert not transport.handle_request("item/tool/call", first)["success"]
    corrected = request(call="call-3", turn="turn-2", tool="run_fast_policy", arguments={"ticks": 3})
    assert transport.handle_request("item/tool/call", corrected)["success"]
    accepted = transport.finish(correction, result(corrected))
    assert accepted.action_selection["arguments"] == {"ticks": 3}


def test_missing_callback_or_conflicting_turn_is_rejected():
    transport = NativeToolTransport(())
    call = request()
    slot = transport.begin("thread-1")
    with pytest.raises(NativeSubmissionError, match="exactly one"):
        transport.finish(slot, result(call))
    slot = transport.begin("thread-1")
    call = request(turn="turn-2")
    assert transport.handle_request("item/tool/call", call)["success"]
    with pytest.raises(NativeSubmissionError, match="identity differ"):
        transport.finish(slot, result(call, turn_id="turn-3"))


@pytest.mark.parametrize("evidence", [
    lambda call: result(call, items=[]),
    lambda call: result(call, items=[item(call), item(call)]),
    lambda call: result(call, items=[item(call, tool="another")]),
    lambda call: result(call, items=[item(call, arguments={"format": "raw", "content": "changed"})]),
    lambda call: result(call, items=[item(call, namespace="foreign")]),
    lambda call: result(call, items=[item(call, success=False)]),
    lambda call: result(call, items=[item(call, status="inProgress")]),
    lambda call: result(call, status="interrupted"),
])
def test_callback_alone_is_not_execution_authority(evidence):
    transport = NativeToolTransport(())
    slot = transport.begin("thread-1")
    call = request()
    assert transport.handle_request("item/tool/call", call)["success"]
    with pytest.raises(NativeSubmissionError):
        transport.finish(slot, evidence(call))


def test_tools_may_prepare_before_but_not_continue_after_native_submission():
    transport = NativeToolTransport(())
    slot = transport.begin("thread-1")
    call = request()
    setup = SimpleNamespace(type="commandExecution")
    final = SimpleNamespace(type="agentMessage")
    assert transport.handle_request("item/tool/call", call)["success"]
    accepted = transport.finish(slot, result(call, items=[setup, item(call), final]))
    assert accepted.action == "wait"
    slot = transport.begin("thread-1")
    call = request(turn="turn-2")
    assert transport.handle_request("item/tool/call", call)["success"]
    with pytest.raises(NativeSubmissionError, match="continued with other work"):
        transport.finish(slot, result(call, items=[item(call), setup, final]))


def test_other_thread_or_cancelled_turn_cannot_use_slot():
    transport = NativeToolTransport(())
    slot = transport.begin("thread-1")
    assert not transport.handle_request("item/tool/call", request(thread="other"))["success"]
    call = request()
    assert transport.handle_request("item/tool/call", call)["success"]
    assert transport.cancel(slot)["status"] == "cancelled"
    assert not transport.handle_request("item/tool/call", call)["success"]
    with pytest.raises(NativeSubmissionError):
        transport.finish(slot, result(call))
    with pytest.raises(RuntimeError):
        transport.begin("thread-1")
    transport.begin("other")
    assert len(transport.cancel_active()) == 1
    with pytest.raises(RuntimeError):
        transport.begin("fresh")


def test_timeout_before_slot_creation_invalidates_transport():
    transport = NativeToolTransport(())
    assert transport.cancel_active() == []
    with pytest.raises(RuntimeError):
        transport.begin("thread-1")


@pytest.fixture
def fake_sdk(monkeypatch):
    class Config:
        experimental_api = True

    class Thread:
        def __init__(self, client, thread_id):
            self.client = client
            self.id = thread_id

    class Client:
        def __init__(self, config, approval_handler):
            self.config = config
            self.callback = approval_handler
            self.events = []

        def start(self):
            self.events.append("start")

        def initialize(self):
            self.events.append("initialize")

        def thread_start(self, params):
            self.events.append(params)
            return SimpleNamespace(thread=SimpleNamespace(id="sdk-thread"))

        def close(self):
            self.events.append("close")

    sdk = ModuleType("openai_codex")
    sdk.CodexConfig = Config
    sdk.Thread = Thread
    client = ModuleType("openai_codex.client")
    client.CodexClient = Client
    monkeypatch.setitem(sys.modules, "openai_codex", sdk)
    monkeypatch.setitem(sys.modules, "openai_codex.client", client)
    return sdk


def test_sdk_native_registration_does_not_depend_on_model_provider(fake_sdk):
    class Sandbox(Enum):
        workspace_write = "workspace-write"

    class Approval(Enum):
        deny_all = "deny_all"

    transport = NativeToolTransport((choice(),))
    cfg = fake_sdk.CodexConfig()
    assert transport.create_client(cfg) is transport
    client = transport._client
    assert client.events == ["start", "initialize"]
    with transport:
        thread = transport.thread_start(model="test-model", model_provider="another-provider", cwd="sandbox",
                                        sandbox=Sandbox.workspace_write, approval_mode=Approval.deny_all,
                                        base_instructions="", developer_instructions="", ephemeral=True,
                                        config={"features": {"shell_tool": True}})
        assert thread.client is client and thread.id == "sdk-thread"
        expected = {"model": "test-model", "modelProvider": "another-provider", "cwd": "sandbox",
                    "sandbox": "workspace-write", "approvalPolicy": "never", "baseInstructions": "",
                    "developerInstructions": "", "ephemeral": True, "config": {"features": {"shell_tool": True}},
                    "dynamicTools": list(transport.registrations)}
        assert client.events[-1] == expected
        assert client.callback("item/commandExecution/requestApproval", {}) == {"decision": "decline"}
        assert client.callback("item/fileChange/requestApproval", {}) == {"decision": "decline"}
        assert client.callback("item/permissions/requestApproval", {})["permissions"] == {}
        with pytest.raises(ValueError, match="deny_all"):
            transport.thread_start(approval_mode="auto_review")
    assert client.events[-1] == "close"


def test_missing_experimental_tools_fails_without_fallback(fake_sdk):
    transport = NativeToolTransport(())
    cfg = fake_sdk.CodexConfig()
    cfg.experimental_api = False
    with pytest.raises(RuntimeError, match="experimental"):
        transport.create_client(cfg)

    cfg.experimental_api = True
    transport.create_client(cfg)

    def fail(_params):
        raise RuntimeError("private diagnostic")

    transport._client.thread_start = fail
    with pytest.raises(RuntimeError, match="could not register") as error:
        transport.thread_start()
    assert "private diagnostic" not in str(error.value)
    transport.close()


def test_close_during_sdk_start_prevents_late_thread_and_closes_late_process(fake_sdk, monkeypatch):
    transport = NativeToolTransport(())
    client_type = sys.modules["openai_codex.client"].CodexClient
    entered = threading.Event()
    resume = threading.Event()
    clients = []
    failures = []

    def delayed_start(client):
        clients.append(client)
        entered.set()
        assert resume.wait(2)
        client.events.append("late start")

    monkeypatch.setattr(client_type, "start", delayed_start)

    def create():
        try:
            transport.create_client(fake_sdk.CodexConfig())
        except RuntimeError as error:
            failures.append(error)

    worker = threading.Thread(target=create, daemon=True)
    worker.start()
    assert entered.wait(2)
    try:
        transport.close()
    finally:
        resume.set()
    worker.join(2)
    assert not worker.is_alive() and failures
    assert clients[0].events == ["close", "late start", "close"]
    assert transport._client is None
    with pytest.raises(RuntimeError):
        transport.begin("late-thread")
