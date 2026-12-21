"""Offline coverage for optional decision-scoped developer messages."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from agent_ark.agent.simple_agent import (
    AgentInputIdentity, AgentLimitError, AgentRequest, AgentReuseError, CallableModel,
    Message, ModelCompletion, SimpleAgent, SimpleRuntime, SimpleRuntimeConfig,
)


def request(number, context="", *, episode="a", incarnation=0, history="carry"):
    identity = AgentInputIdentity("run", "case", episode, "seat", incarnation, str(number))
    return AgentRequest(identity, (Message.text("developer", "rules"), Message.text("user", "x" * 400)),
                        history, context)


@pytest.mark.parametrize("policy", ["whole_turn_v1", "message_chunks_v1", "tool_rounds_v1"])
@pytest.mark.parametrize("current", ["scope-new", ""])
def test_current_snapshot_or_clear_is_protected_and_old_state_is_excluded_from_summary(policy, current):
    calls = []

    async def model(value):
        calls.append(value)
        return ModelCompletion("useful memory" if value.purpose == "summary" else "go")

    config = SimpleRuntimeConfig(decision_context_policy="append_v1", compaction_policy=policy,
                                 recent_turns=1, max_context_characters=760)
    runtime = SimpleRuntime(CallableModel(model), config)
    asyncio.run(runtime.complete(request(1, "scope-old")))
    asyncio.run(runtime.complete(request(2, current)))
    first, summary, final = calls
    assert summary.purpose == "summary" and all(m.role != "developer" for m in summary.messages)
    assert "scope-old" not in str(summary.messages) and "scope-old" not in str(final.messages)
    assert "useful memory" in str(final.messages) and final.messages[0] == first.messages[0]
    assert final.messages[-2] == request(2).messages[-1] and final.messages[-1].role == "developer"
    assert (current or "expired") in final.messages[-1].parts[0].text
    original, latest = [entry for entry in runtime.history_snapshot if entry.kind == "input"]
    assert original.messages == first.messages and latest.messages[-1] == final.messages[-1]
    assert final.messages[-1] not in runtime.review_snapshot and final.messages[0] in runtime.review_snapshot
    asyncio.run(runtime.complete(request(3, episode="b")))
    assert calls[-2].purpose == "summary" and "expired" in str(calls[-1].messages[-1])


def test_rejected_or_duplicate_inputs_do_not_consume_clears_or_leak_across_scopes():
    runtime = SimpleRuntime(CallableModel(lambda _: ModelCompletion("go")),
                            SimpleRuntimeConfig(decision_context_policy="append_v1", max_archive_characters=3000))
    active = request(1, "active")
    runtime.accept_input(active)
    runtime.accept_input(active)
    with pytest.raises(AgentReuseError, match="conflicting"):
        runtime.accept_input(replace(active, decision_context="other"))
    with pytest.raises(AgentReuseError, match="conflicting"):
        runtime.accept_input(replace(active, messages=active.messages + active.decision_messages, decision_context=""))
    with pytest.raises(AgentLimitError, match="archive"):
        runtime.accept_input(request(2, "x" * 3000))
    clear = request(2)
    runtime.accept_input(clear)
    runtime.accept_input(clear)
    assert len(runtime.history_snapshot) == 2 and "expired" in str(runtime.working_snapshot[-1])
    runtime.accept_input(request(3, "active"))
    runtime.accept_input(request(4, incarnation=1))
    assert runtime.working_snapshot == request(4).messages
    runtime.accept_input(request(5, "active", incarnation=1))
    runtime.accept_input(request(6, episode="b", history="omit"))
    assert runtime.working_snapshot == request(6).messages
    runtime.close()
    runtime.reset()
    runtime.accept_input(request(1))
    assert runtime.working_snapshot == request(1).messages


@pytest.mark.parametrize("policy", [None, "pinned_v1", "append_v1"])
def test_litellm_chat_preview_matches_request_without_consuming_context(monkeypatch, policy):
    calls = []

    async def complete(**kwargs):
        calls.append(kwargs["messages"])
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "go"}}]}

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=complete))
    agent = SimpleAgent(api_key="synthetic-test", simple_agent_config={
        "backend": "litellm", "litellm": {"model": "openai/test-model"},
        "context": {} if policy is None else {"decision_context_policy": policy},
    })
    try:
        for state in ("scope-old", "scope-new", "scope-new", ""):
            obs = {0: {"messages": [{"role": "user", "content": "observation"}], "decision_context": state}}
            preview = agent.build_request_messages(obs)[0]
            assert agent.forward(obs) == {0: "go"} and preview == calls[-1]
        first, second, third, cleared = calls
        if policy == "append_v1":
            for prior, current in zip(calls, calls[1:]):
                assert current[:len(prior)] == prior and current[-1]["role"] == "developer"
            assert "scope-new" in str(second[-1]) and "scope-new" in str(third[-1])
            assert "expired" in str(cleared[-1])
        else:
            assert first[-2]["content"][0]["text"] == "scope-old" and first[-1]["role"] == "user"
            assert "scope-old" not in str(second) and "scope-new" not in str(cleared)
    finally:
        agent.close()
