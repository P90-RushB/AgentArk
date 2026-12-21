"""Observer-only cache metrics and evaluation identities."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from agent_ark.agent.simple_agent import Message, ModelRequest, SimpleAgent
from agent_ark.agent.simple_agent.action_submission import SUBMISSION_SPEC
from agent_ark.agent.simple_agent.cache import cache_counts, cache_totals
from agent_ark.agent.simple_agent.models import ModelResponseError
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity


def identity(options, **kwargs):
    return build_evaluation_identity({"agent_type": "simple", "provider": "openai", "model": "demo",
                                      "simple_agent": options, **kwargs})


def test_only_native_responses_transport_changes_identity_and_auth(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "other")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "old")
    monkeypatch.setenv("OPENAI_API_KEY", "intended")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    assert identity({}) == identity({"api": "chat_completions"}) == identity({"cache_diagnostics": True})
    lite = {"backend": "litellm", "litellm": {"api": "responses", "model": "openai/demo"}}
    assert identity(lite) == identity(dict(lite, cache_diagnostics=True))
    urls = ["https://api.openai.com/v1", "https://api.openai.com/v1/"]
    for api in ("responses", "responses_websocket"):
        expected = identity({"api": api})
        for url in urls:
            assert identity({"api": api, "cache_diagnostics": False}, base_url=url) == expected
        assert identity({"api": api}, base_url="https://other.invalid/v1") != expected
        agent = SimpleAgent(provider="openai", model="demo", simple_agent_config={"api": api})
        assert agent.base_url == urls[0] and agent._api_key == "intended"
        assert "intended" not in json.dumps(agent.configuration_summary())
        agent.close()
    assert len({identity(o)["config_sha256"] for o in
                ({}, lite, {"api": "responses"}, {"api": "responses_websocket"})}) == 4


@pytest.mark.parametrize("options,params", [
    ({"api": "bad"}, {}), ({"api": "responses"}, {"model": None}),
    ({"api": "responses"}, {"provider": "codex"}),
    ({"api": "responses_websocket"}, {"provider": "auto"}),
    ({"api": "responses"}, {"thinking": {"type": "enabled"}}),
    ({"backend": "litellm", "litellm": {"model": "openai/demo"}, "api": "responses"}, {}),
    ({"cache_diagnostics": 1}, {}), ({"cache_diagnostics": True}, {"provider": "codex"}),
])
def test_invalid_api_options_rejected_before_resume_and_construction(options, params):
    with pytest.raises(ValueError):
        identity(options, **params)
    with pytest.raises(ValueError):
        SimpleAgent(simple_agent_config=options, **{"provider": "openai", "model": "demo", **params})


def test_provider_counts_are_not_inferred_or_double_counted():
    unknown = {"cached_tokens": None, "cache_write_tokens": None}
    assert cache_counts(None) == unknown
    assert cache_counts({"input_tokens_details": {"cached_tokens": True, "cache_write_tokens": -3}}) == unknown
    assert cache_counts(SimpleNamespace(
        input_tokens_details=SimpleNamespace(model_fields_set=set(), cached_tokens=0))) == unknown
    assert cache_counts({"prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4},
                         "cache_read_input_tokens": 11, "cache_creation_input_tokens": 5}) == {
        "cached_tokens": 0, "cache_write_tokens": 4}
    assert cache_counts({"cache_read_input_tokens": 7, "cache_creation_input_tokens": 5}) == {
        "cached_tokens": 7, "cache_write_tokens": 5}
    assert cache_counts({"prompt_cache_hit_tokens": 13})["cached_tokens"] == 13
    calls = [{"purpose": p, "cache": {"cached_tokens": n}, "usage": {"input_tokens": total}}
             for p, n, total in (("action", 4, 8), ("action", 0, 2), ("summary", None, 20))]
    stats = cache_totals(calls)
    assert stats["action"]["hit_rate"] == 0.4 and stats["total"]["covered_input_tokens"] == 10
    assert stats["total"]["read_reports"] == 2 and stats["total"]["calls"] == 3
    assert stats["summary"]["hit_rate"] is None and stats["summary"]["cached_tokens"] is None
    assert stats["total"]["cache_write_tokens"] is None


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_litellm_preserves_historical_parameter_order_with_tools(api):
    player = SimpleAgent(model="demo", reasoning_effort="low", timeout_s=3, simple_agent_config={
        "backend": "litellm", "litellm": {"model": "openai/demo", "api": api}})
    try:
        request = ModelRequest((Message.text("user", "state"),), tools=(SUBMISSION_SPEC,))
        options = player._backend.request_parameters(request)
        sdk = ["model", "num_retries", "max_retries", "drop_params"]
        output = (["max_output_tokens", "store", "include", "temperature", "reasoning"] if api == "responses"
                  else ["max_completion_tokens", "temperature", "reasoning_effort"])
        assert list(options) == sdk + output + ["timeout", "tools", "tool_choice"]
    finally:
        player.close()


@pytest.mark.parametrize("route", ["native", "litellm", "litellm_responses"])
def test_cache_diagnostics_do_not_change_the_request_or_legacy_usage(monkeypatch, route):
    sent = []
    response = route == "litellm_responses"
    usage = ({"input_tokens": 20, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 5}}
             if response else {"prompt_tokens": 20, "completion_tokens": 4,
                               "prompt_tokens_details": {"cached_tokens": 5}})
    usage.update(total_tokens=24)

    async def create(**kwargs):
        sent.append(kwargs)
        if response:
            return {"output": [{"type": "message", "role": "assistant",
                                "content": [{"type": "output_text", "text": "go"}]}],
                    "status": "completed" if len(sent) < 3 else "failed", "usage": usage}
        return {"choices": [{"message": {"content": "go"}, "finish_reason": "stop" if len(sent) < 3 else "length"}],
                "usage": usage}

    async def close():
        pass

    options = {}
    if route != "native":
        options = {"backend": "litellm", "litellm": {"model": "openai/demo",
                                                    "api": "responses" if response else "chat_completions"}}
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=create, aresponses=create))
    obs = {0: {"messages": [{"role": "user", "content": "repeat"}]}}
    for diagnostics in (False, True):
        agent = SimpleAgent(provider="openai", api_key="synthetic", model="demo",
                            simple_agent_config=dict(options, cache_diagnostics=diagnostics))
        if route == "native":
            agent._backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                                                    close=close)
        try:
            _, trace = agent.forward_with_trace(obs)
            record, = trace[0]["model_requests"]
            assert trace[0]["usage"] == {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24}
            assert record["response_metadata"]["usage"] == usage
            if not diagnostics:
                assert "cache" not in record and "cache" not in trace[0]["agent_usage"]
                continue
            assert sent[0] == sent[1]
            assert record["cache"]["cached_tokens"] == 5 and record["cache"]["matched_items"] == 0
            with pytest.raises(ModelResponseError):
                agent.forward(obs)
            failed = agent.last_trace_by_agent[0]
            assert failed["agent_usage"]["cache"]["action"]["hit_rate"] == 0.25
            assert failed["model_requests"][0]["cache"]["matched_items"] == record["cache"]["logical_items"]
        finally:
            agent.close()
