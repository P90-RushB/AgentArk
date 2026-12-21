"""Summary-only native cache controls. No provider calls."""
import inspect
import json
from types import SimpleNamespace

import pytest

from agent_ark.agent.simple_agent import SimpleAgent
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity
from agent_ark.ark_eval.run_api_agent import build_model_runtimes, load_eval_config
from agent_ark.ark_eval.run_parallel_api_eval import _model_stub
from test_simple_agent_responses import API, KEY, MODEL, Socket, agent, connect, obs, reply, terminal


@pytest.mark.parametrize("api", ["responses", API])
@pytest.mark.parametrize("disabled", [False, True])
def test_summary_only_cache_policy_on_sdk_wire(monkeypatch, api, disabled):
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    responses = pytest.importorskip("openai.resources.responses")
    if "prompt_cache_options" not in inspect.signature(responses.AsyncResponses.create).parameters:
        pytest.skip("requires agent-ark[responses]")
    http_requests = []

    async def handle(request):
        http_requests.append(json.loads(request.content))
        response = reply(len(http_requests))
        response["usage"].pop("input_tokens_details")
        return httpx.Response(200, json=response)

    ws = Socket([terminal(reply(i)) for i in range(8)])
    connect(monkeypatch, ws)
    options = {"context": {"max_context_characters": 2600, "recent_turns": 1, "summary_output_tokens": 512}}
    if disabled:
        options["summary_prompt_cache"] = "disabled"
    player = agent(api, options=options)
    try:
        model = player._state(0).model.backend
        model.client = openai.AsyncOpenAI(api_key=KEY, base_url="https://example.invalid/v1",
                                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        for _ in range(6):
            _, trace = player.forward_with_trace(obs("x" * 400))
            if trace[0]["agent_usage"]["summary_calls"]:
                break
        summaries = [r for r in trace[0]["model_requests"] if r["purpose"] == "summary"]
        sent = [p for p in http_requests if p["max_output_tokens"] == 512]
        assert sent and len(sent) == len(summaries)
        for packet, record in zip(sent, summaries):
            assert packet == {"input": record["request_messages"], **record["parameters"]}
            assert "prompt_cache_breakpoint" not in json.dumps(packet)
            if disabled:
                assert packet["prompt_cache_options"] == {"mode": "explicit"}
            else:
                assert "prompt_cache_options" not in packet
            assert record["cache"]["cache_write_tokens"] is None
        actions = ws.sent if api == API else [p for p in http_requests if p["max_output_tokens"] == 128]
        assert actions and all("prompt_cache_options" not in packet for packet in actions)
    finally:
        player.close()


@pytest.mark.parametrize("api", ["responses", API])
def test_summary_cache_yaml_and_resume_identity(tmp_path, api):
    path = tmp_path / "operator.yaml"
    path.write_text(f"""
env_cfg:
  runtime_sandbox:
    enabled: true
models:
  - agent_type: simple
    provider: openai
    model: {MODEL}
    simple_agent:
      api: {api}
      summary_prompt_cache: disabled
""", encoding="utf-8")
    config, = load_eval_config(str(path))["models"]
    runtime, = build_model_runtimes([config])
    player = runtime["agent"]
    try:
        summary = player.configuration_summary()
        assert summary["summary_prompt_cache"] == "disabled"
        assert "decision_context_policy" not in summary["context"]
        assert "context_budget_policy" not in summary["context"]
        identity = runtime["evaluation_identity"]
        assert identity == _model_stub(config, 0)["evaluation_identity"]
        original = build_evaluation_identity(dict(config, simple_agent={"api": api}))
        assert original != identity
    finally:
        player.close()


@pytest.mark.parametrize("provider,options", [
    ("openai", {}), ("codex", {}), ("auto", {}),
    ("openai", {"api": "responses"}), ("openai", {"api": API}),
    ("openai", {"backend": "litellm", "litellm": {"model": "openai/demo", "api": "responses"}}),
])
def test_explicit_default_is_portable_and_preserves_identity(provider, options):
    config = dict(provider=provider, model=MODEL)
    explicit = dict(options, summary_prompt_cache="default")
    original = build_evaluation_identity(dict(config, agent_type="simple", simple_agent=options))
    assert original == build_evaluation_identity(dict(config, agent_type="simple", simple_agent=explicit))
    player = SimpleAgent(**config, simple_agent_config=explicit)
    try:
        assert "summary_prompt_cache" not in player.configuration_summary()
    finally:
        player.close()


@pytest.mark.parametrize("options", [
    {"api": "responses", "summary_prompt_cache": None},
    {"api": "responses", "summary_prompt_cache": False},
    {"api": "responses", "summary_prompt_cache": "implicit"},
    {"summary_prompt_cache": "disabled"},
    {"api": "chat_completions", "summary_prompt_cache": "disabled"},
    {"backend": "litellm", "litellm": {"model": "openai/demo", "api": "responses"},
     "summary_prompt_cache": "disabled"},
])
def test_reject_invalid_summary_cache_before_resume_and_construction(options):
    with pytest.raises(ValueError, match="summary_prompt_cache"):
        SimpleAgent(provider="openai", model=MODEL, simple_agent_config=options)
    with pytest.raises(ValueError, match="summary_prompt_cache"):
        build_evaluation_identity(dict(agent_type="simple", provider="openai", model=MODEL, simple_agent=options))


def test_summary_cache_requires_owned_backend():
    async def complete(request):
        pytest.fail("custom backend must not be called")

    with pytest.raises(ValueError, match="model_backend"):
        agent(options={"summary_prompt_cache": "disabled"}, model_backend=SimpleNamespace(complete=complete))
