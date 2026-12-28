"""Offline tests for the continuous SDK callback / evaluator rendezvous."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from agent_ark.agent.codex_native_tools import NativeSubmissionError, NativeToolTransport
from agent_ark.interaction.application import ApplicationChoice, ApplicationSpec


def request(observation_id=347912, *, turn="turn-1", call="call-1", arguments=None):
    return {"threadId": "thread-1", "turnId": turn, "callId": call, "tool": "submit_action",
            "arguments": ({"format": "raw", "content": "wait", "observation_id": observation_id}
                          if arguments is None else arguments)}


def item(call, **overrides):
    return SimpleNamespace(root=SimpleNamespace(**{
        "type": "dynamicToolCall", "id": "item-" + call["callId"], "namespace": None,
        "tool": call["tool"], "status": "completed", "success": True,
        "arguments": call["arguments"], **overrides,
    }))


def result(*items, status="completed", turn="turn-1"):
    return SimpleNamespace(id=turn, status=status, items=list(items))


def invoke(transport, call):
    replies = []
    worker = threading.Thread(target=lambda: replies.append(transport.handle_request("item/tool/call", call)),
                              daemon=True)
    worker.start()
    return worker, replies


def join(worker, replies):
    worker.join(2)
    assert not worker.is_alive() and len(replies) == 1
    return replies[0]


def outcome(text="Next environment observation"):
    return [{"type": "inputText", "text": text}]


def test_continuous_registration_isolated_from_original_transport():
    transport = NativeToolTransport((), continuous=True)
    spec = transport.registrations[0]
    assert spec["inputSchema"]["required"] == ["format", "content", "observation_id"]
    assert spec["inputSchema"]["properties"]["observation_id"]["type"] == "integer"
    assert "actual outcome" in spec["description"]
    assert NativeToolTransport(()).registrations[0]["inputSchema"]["required"] == ["format", "content"]
    with pytest.raises(RuntimeError, match="continuous session"):
        transport.begin("thread-1")
    with pytest.raises(RuntimeError, match="not registered"):
        NativeToolTransport(()).begin_continuous("thread-1", 1)


def test_continuous_application_tool_preserves_existing_fast_policy_arguments():
    def normalize(arguments):
        if arguments != {"policy_id": "test-policy"}:
            raise ValueError("Unexpected fast policy arguments")
        return None, arguments

    choice = ApplicationChoice(ApplicationSpec("run_controller", "Run a published policy", json.dumps({
        "type": "object", "properties": {"policy_id": {"type": "string"}},
        "required": ["policy_id"], "additionalProperties": False,
    })), "Use a published policy", normalize)
    transport = NativeToolTransport((choice,), continuous=True)
    assert transport.registrations[1]["inputSchema"]["required"] == ["policy_id", "observation_id"]
    session = transport.begin_continuous("thread-1", 347912)
    call = {**request(arguments={"policy_id": "test-policy", "observation_id": 347912}),
            "tool": "run_controller"}
    worker, replies = invoke(transport, call)
    selection = session.next_selection(2)
    assert selection.action is None
    assert selection.action_selection == {"name": "run_controller", "arguments": {"policy_id": "test-policy"}}
    session.deliver(outcome(), None, terminal=True)
    assert join(worker, replies)["success"]
    transport.finish_continuous(session, result(item(call)))
    assert session.next_selection(2) is None


def test_continuous_two_actions_share_turn_and_return_real_multimodal_outcome():
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    first = request()
    first_worker, first_replies = invoke(transport, first)
    first_selection = session.next_selection(2)
    assert first_selection.action == "wait"
    assert first_selection.audit["observation_id"] == 347912
    assert first_selection.audit["call_id"] == "call-1"
    assert first_worker.is_alive() and not first_replies
    same_observation = request(call="parallel-call")
    assert not transport.handle_request("item/tool/call", same_observation)["success"]
    assert not transport.handle_request("item/tool/call", request(347913, call="guess"))["success"]
    assert not transport.handle_request("item/tool/call", request(turn="wrong-turn", call="other-turn"))["success"]

    observation_id = 940233651
    contents = [*outcome(f"Observation {observation_id}"),
                {"type": "inputImage", "imageUrl": "data:image/png;base64,YQ=="}]
    with pytest.raises(ValueError, match="fresh"):
        session.deliver(contents, 347912)
    session.deliver(contents, observation_id)
    assert join(first_worker, first_replies) == {"success": True, "contentItems": contents}

    # App-server may serialize callbacks from the same old model response.
    # Neither a stale observation nor the same SDK call ID is execution authority.
    stale = request(call="stale")
    assert not transport.handle_request("item/tool/call", stale)["success"]
    assert not transport.handle_request("item/tool/call", request(observation_id))["success"]
    second = request(observation_id, call="call-2")
    second_worker, second_replies = invoke(transport, second)
    second_selection = session.next_selection(2)
    assert second_selection.action == "wait"
    assert second_selection.audit["call_count"] == 6  # five rejected + accepted
    assert second_selection.audit["turn_id"] == first_selection.audit["turn_id"]
    session.deliver(outcome("Done"), None, terminal=True)
    assert join(second_worker, second_replies)["success"]
    terminal_call = request(observation_id, call="after-terminal")
    assert not transport.handle_request("item/tool/call", terminal_call)["success"]

    sdk_result = result(item(first), item(stale, success=False), item(second))
    transport.finish_continuous(session, sdk_result)
    assert session.next_selection(2) is None and session.result is sdk_result
    assert session.audit["status"] == "completed"
    accepted = [call for call in session.audit["calls"] if call["status"] == "accepted"]
    assert [call["sdk_item_id"] for call in accepted] == ["item-call-1", "item-call-2"]
    assert all(call["delivery_status"] == "delivered" for call in accepted)
    assert session.audit["call_count"] == 8
    # Old turn callback cannot accidentally be routed into a new turn.
    next_turn = transport.begin_continuous("thread-1", 8792)
    assert not transport.handle_request("item/tool/call", request(8792))["success"]
    transport.finish_continuous(next_turn, result(turn="turn-2"))
    assert next_turn.next_selection(2) is None


@pytest.mark.parametrize("arguments", [
    {"format": "raw", "content": "wait"},
    {"format": "raw", "content": "wait", "observation_id": True},
    {"format": "raw", "content": "wait", "observation_id": 123},
    {"format": "raw", "content": "wait", "observation_id": 347912, "other": 1},
])
def test_invalid_call_can_be_corrected_without_advancing_environment(arguments):
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    bad = request(call="bad", arguments=arguments)
    assert not transport.handle_request("item/tool/call", bad)["success"]
    good = request()
    worker, replies = invoke(transport, good)
    selection = session.next_selection(2)
    assert [call["status"] for call in selection.audit["calls"]] == ["rejected", "accepted"]
    session.deliver(outcome(), None, terminal=True)
    assert join(worker, replies)["success"]
    transport.finish_continuous(session, result(item(good)))
    assert session.next_selection(2) is None


def test_large_rejected_payload_keeps_bounded_audit_and_allows_recovery():
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    bad = request(call="bad", arguments={"format": "raw", "content": "x" * 10000,
                                          "observation_id": 1})
    assert not transport.handle_request("item/tool/call", bad)["success"]
    rejected = session.audit["calls"][0]
    assert rejected["arguments_bytes"] > 10000 and len(rejected["arguments_sha256"]) == 64
    assert "arguments" not in rejected and rejected["call_id"] == "bad"
    good = request()
    worker, replies = invoke(transport, good)
    selection = session.next_selection(2)
    assert selection.action == "wait"
    session.deliver(outcome(), None, terminal=True)
    assert join(worker, replies)["success"]
    transport.finish_continuous(session, result(item(good)))
    assert session.next_selection(2) is None


@pytest.mark.parametrize("mode", ["session", "transport", "cancel", "sdk-failure"])
def test_cancel_unblocks_outstanding_callback_and_prevents_second_selection(mode):
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    worker, replies = invoke(transport, request())
    assert session.next_selection(2).action == "wait"
    if mode == "session":
        session.close()
    elif mode == "transport":
        transport.close()
    elif mode == "cancel":
        assert transport.cancel_active()[0]["status"] == "cancelled"
    else:
        transport.fail_continuous(session, RuntimeError("secret error payload"))
    assert not join(worker, replies)["success"]
    with pytest.raises(RuntimeError) as error:
        session.next_selection(2)
    assert "secret error payload" not in str(error.value)
    assert not transport.handle_request("item/tool/call", request(call="late"))["success"]


def test_wait_timeout_closes_session_even_before_first_callback():
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    with pytest.raises(TimeoutError, match="timed out"):
        session.next_selection(.01)
    assert "timed out" in session.audit["reason"]
    assert not transport.handle_request("item/tool/call", request())["success"]
    transport.finish_continuous(session, result())
    with pytest.raises(RuntimeError, match="busy"):
        transport.begin_continuous("thread-1", 123)


def test_unexpected_sdk_completion_unblocks_pending_callback():
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    worker, replies = invoke(transport, request())
    assert session.next_selection(2).action == "wait"
    transport.finish_continuous(session, result())
    assert not join(worker, replies)["success"]
    with pytest.raises(NativeSubmissionError, match="pending"):
        session.next_selection(2)


@pytest.mark.parametrize("bad_result", [result(), result(status="interrupted"), result(turn="another")])
def test_native_turn_requires_matching_successful_sdk_items(bad_result):
    transport = NativeToolTransport((), continuous=True)
    session = transport.begin_continuous("thread-1", 347912)
    worker, replies = invoke(transport, request())
    assert session.next_selection(2).action == "wait"
    session.deliver(outcome(), None, terminal=True)
    assert join(worker, replies)["success"]
    transport.finish_continuous(session, bad_result)
    with pytest.raises(NativeSubmissionError) as error:
        session.next_selection(2)
    assert error.value.audit["status"] == "failed"
    assert session.audit["calls"][0]["delivery_status"] == "delivered"
    with pytest.raises(RuntimeError, match="busy"):
        transport.begin_continuous("thread-1", 123)
