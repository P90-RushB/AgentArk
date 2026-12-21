"""Offline regressions for working context admission with opaque replay."""
import asyncio
from dataclasses import replace
import json

import pytest

from agent_ark.agent.simple_agent import CallableModel, SimpleRuntime, SimpleRuntimeConfig, ToolRegistry
from agent_ark.agent.simple_agent.runtime import _metrics
from agent_ark.agent.simple_agent.types import (
    AgentInputIdentity, AgentLimitError, AgentRequest, LiteLLMAssistantState, Message,
    ModelCompletion, TextPart, ToolCall,
)


def request(number, text):
    identity = AgentInputIdentity("run", "session", "episode", "agent", 0, str(number))
    return AgentRequest(identity, (Message.text("user", text),))


def native_reply(size):
    payload = {"role": "assistant", "content": "done", "responses_output": [
        {"type": "reasoning", "summary": [], "encrypted_content": "x" * size},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
    ]}
    return LiteLLMAssistantState("offline", json.dumps(payload, separators=(",", ":")))


def test_context_policies_require_explicit_opt_in():
    assert SimpleRuntimeConfig().context_budget_policy == "legacy_v1"
    assert SimpleRuntimeConfig().decision_context_policy == "pinned_v1"
    for key in ("context_budget_policy", "decision_context_policy"):
        with pytest.raises(ValueError, match="unsupported"):
            SimpleRuntimeConfig(**{key: "unknown"})


@pytest.mark.parametrize("options,restart", [
    ({}, True),
    ({"context_budget_policy": "legacy_v1"}, True),
    ({"context_budget_policy": "separate_native_v1"}, False),
    ({"context_budget_policy": "separate_native_v1", "max_context_bytes": 500_000}, True),
    ({"context_budget_policy": "separate_native_v1", "max_context_tokens": 100_000}, True),
])
def test_fresh_decision_retains_replay_until_an_active_bound_requires_restart(options, restart):
    async def run():
        calls = []
        native = native_reply(260_000)

        async def model(value):
            assert value.purpose == "action"
            calls.append(value)
            return ModelCompletion("done", native_assistant=native if len(calls) == 1 else None)

        runtime = SimpleRuntime(CallableModel(model), SimpleRuntimeConfig(**options), tools=ToolRegistry())
        await runtime.complete(request(1, "a" * 150_000))
        prefix = runtime.working_snapshot
        # The combined representation fits the hard character cap, but is
        # already past the 75% fresh-decision watermark.
        characters, byte_count, _, _ = _metrics(prefix)
        assert 393_216 < characters < 524_288 and 375_000 < byte_count < 500_000
        await runtime.complete(request(2, "next"))
        events = [entry for entry in runtime.history_snapshot if entry.compaction_json is not None]
        assert len(events) == int(restart)
        if restart:
            assert json.loads(events[0].compaction_json)["stage"] == "restart"
            assert all(m.native_assistant is None for m in calls[1].messages)
        else:
            assert calls[1].messages[:len(prefix)] == prefix
            assert calls[1].input_tokens > 100_000
        saved = next(entry for entry in runtime.history_snapshot if entry.kind == "completion")
        assert saved.messages[0].native_assistant == native
    asyncio.run(run())


def test_character_separation_keeps_visible_calls_and_hard_byte_and_token_limits():
    native = native_reply(1000)
    call = ToolCall("id", "echo", '{"value":"界"}')
    messages = (Message("assistant", (TextPart("done"),), native_assistant=native),
                Message("assistant", (), (call,)), Message("tool", (TextPart("result"),), tool_call_id="id"))
    visible = sum(map(len, ("done", call.call_id, call.name, call.arguments_json, "result")))
    full, size, _, _ = _metrics(messages)
    assert full == visible + len(native.message_json)
    cfg = SimpleRuntimeConfig(context_budget_policy="separate_native_v1", max_context_characters=visible,
                              max_context_bytes=size, summary_input_characters=visible)
    runtime = SimpleRuntime(CallableModel(lambda _: asyncio.sleep(0)), cfg)
    assert runtime._fits(messages)
    assert runtime._monotone_limit_excess(messages) == ()
    assert not runtime._fits(messages, summary=True)
    assert runtime._monotone_limit_excess(messages, summary=True) == ("summary_input_characters",)
    tokens = runtime._model_request(messages, "action").input_tokens
    assert tokens >= len(native.message_json) // 4
    for bound, cost in (("max_context_characters", visible), ("max_context_bytes", size),
                        ("max_context_tokens", tokens + cfg.output_reserve_tokens)):
        runtime.config = replace(cfg, **{bound: cost - 1})
        assert not runtime._fits(messages)
        assert runtime._monotone_limit_excess(messages) == (bound,)


def test_real_visible_overflow_still_summarizes_without_native_state():
    async def run():
        calls = []

        async def model(value):
            calls.append(value.purpose)
            if value.purpose == "summary":
                assert all(m.native_assistant is None for m in value.messages)
                return ModelCompletion("Prior action done.")
            return ModelCompletion("done", native_assistant=native_reply(6000))

        cfg = SimpleRuntimeConfig(context_budget_policy="separate_native_v1", max_context_characters=4000,
                                  recent_turns=1)
        runtime = SimpleRuntime(CallableModel(model), cfg)
        await runtime.complete(request(1, "old" * 1000))
        await runtime.complete(request(2, "new" * 500))
        assert calls == ["action", "summary", "action"]
    asyncio.run(run())


@pytest.mark.parametrize("bound,error", [
    ("max_archive_characters", "immutable archive"),
    ("max_archive_bytes", "immutable archive"),
    ("max_protocol_output_bytes", "protocol output"),
])
def test_replay_remains_bounded_at_archive_and_single_response_admission(bound, error):
    async def model(value):
        return ModelCompletion("done", native_assistant=native_reply(6000))

    cfg = SimpleRuntimeConfig(context_budget_policy="separate_native_v1", **{bound: 4000})
    runtime = SimpleRuntime(CallableModel(model), cfg)
    with pytest.raises(AgentLimitError, match=error):
        asyncio.run(runtime.complete(request(1, "start")))
