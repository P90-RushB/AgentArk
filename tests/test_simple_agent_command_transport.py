"""Offline regression for nested command JSON in the opted-in Codex transport."""
import asyncio
import json
from unittest.mock import patch

import pytest

from agent_ark.agent.simple_agent import (
    AgentInputIdentity, AgentLimitError, AgentRequest, CommandConfig, CommandWorkspace,
    Message, SimpleAgent, ToolRegistry, ToolSpec,
)
from agent_ark.agent.simple_agent import codex_model
from agent_ark.agent.simple_agent.codex_model import CodexModel, ModelResponseError
from agent_ark.agent.simple_agent.models import SubmissionResponseError
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity
from agent_ark.ark_eval.run_api_agent import build_model_runtimes
from agent_ark.ark_eval.run_parallel_api_eval import _model_stub
from test_simple_agent_codex_model import call, envelope, fake_sdk, request, successful


@pytest.fixture
def commands(tmp_path):
    with CommandWorkspace(tmp_path, CommandConfig(True, "local_experimental")) as workspace:
        registry = ToolRegistry()
        workspace.register(registry)
        return request(tools=registry.specs)


def raw(args, name="exec_command"):
    return envelope(calls=[dict(id="build_test_01", name=name, arguments_json=args)])


def test_multiline_command_preserves_raw_sdk_response_and_exact_command(fake_sdk, commands):
    # Same failing shape as the observed here-string, including 126 literal line breaks.
    cmd = "@'\n" + "print('ok')\n" * 124 + "'@ | Set-Content -Encoding ascii check.py\npython check.py"
    args = '{"cmd":"' + cmd + '","yield_time_ms":15000}'
    with pytest.raises(json.JSONDecodeError) as error:
        json.loads(args)
    assert error.value.pos == 10 and args.count("\n") == 126
    response = raw(args)
    fake_sdk.scripts = [successful(response)]
    backend = CodexModel(command_tools=True)
    completion = asyncio.run(backend.complete(commands))
    assert json.loads(completion.tool_calls[0].arguments_json) == dict(cmd=cmd, yield_time_ms=15000)
    metadata = backend.last_response_metadata
    assert metadata["assistant_raw"] == response and metadata["sdk_items"][-1]["text"] == response
    assert metadata["command_argument_recoveries"] == [dict(call_id="build_test_01", name="exec_command")]
    inputs = backend.request_transport(commands)["inputs"]
    assert inputs == fake_sdk.requests[0][0] and r"echo one\\necho two" in inputs[0]["text"]
    with pytest.raises(ModelResponseError):
        CodexModel()._parse(response, commands)
    assert "multiline cmd" not in CodexModel().request_transport(commands)["inputs"][0]["text"]
    assert backend.request_transport(request()) == CodexModel().request_transport(request())


def test_recover_stdin_preserves_escaped_content_and_strict_arguments(commands):
    args = '{\n"session_id":"job","chars":"a\r\n\tb\\\\c\\"d\\n", "eof":true\n}'
    model = CodexModel(command_tools=True)
    result = model._parse(raw(args, "write_stdin"), commands)
    assert json.loads(result.tool_calls[0].arguments_json) == dict(session_id="job", chars='a\r\n\tb\\c"d\n', eof=True)
    strict = '{\n  "cmd": "echo one\\necho two"\n}'
    other = CodexModel(command_tools=True)
    assert other._parse(raw(strict), commands).tool_calls[0].arguments_json == strict
    assert "command_argument_recoveries" not in other.last_response_metadata


@pytest.mark.parametrize("args", [
    '{"cmd":"x\ny","cmd":"second"}', '{"cmd":"x\ny","yield_time_ms":NaN}',
    '{"cmd":"x\ny","yield_time_ms":1e999}', '{"cmd":"x\ny","yield_time_ms":true}',
    '{"cmd":"x\ny","workdir":"dir\nname"}', '{"cmd":"x\ny","workdir":{"nested":"a\nb"}}',
    '{"cmd":"x\ny","bad\nkey":1}', '{"cmd":"x\ny","shell":"custom"}',
    '{"cmd":"x\ny\\u0000"}', '{"cmd":"x\ny\x1b"}', '{"cmd":"x\ny",}',
    '{"cmd":"x\ny","yield_time_ms":30001}', '{"cmd":"x\ny\\q"}',
    pytest.param('{"cmd":"x\ny"}' + ' ' * 131072, id="oversized"),
])
def test_recovery_rejects_all_other_malformed_arguments(commands, args):
    model = CodexModel(command_tools=True)
    with pytest.raises(ModelResponseError):
        model._parse(raw(args), commands)
    assert "command_argument_recoveries" not in model.last_response_metadata


def test_no_outer_or_other_tool_repair(commands):
    model = CodexModel(command_tools=True)
    with pytest.raises(ModelResponseError):
        model._parse(raw('{"cmd":"a\nb"}').replace("\\n", "\n"), commands)
    with pytest.raises(ModelResponseError):
        model._parse(raw('{"cmd":"a\nb"}'), request())
    with pytest.raises(ModelResponseError):
        model._parse(raw('{"session_id":"a\nb","chars":"\t"}', "write_stdin"), commands)
    for name in ("submit_action", "publish_policy", "cancel_command", "other"):
        tools = (*commands.tools[:1], ToolSpec(name, "Other tool", '{"type":"object"}'))
        with pytest.raises(ModelResponseError) as failure:
            model._parse(raw('{"cmd":"a\nb"}', name), request(tools=tools))
        assert type(failure.value) is ModelResponseError


def malformed_batch():
    # Valid outer envelope, four illegal inner \x27 escapes like the live Windows here-string.
    invalid = r'''{"cmd":"@'\ns=\x27one\x27 + \x27two\x27\n'@ | Set-Content check.py","yield_time_ms":10000}'''
    return envelope(calls=[
        dict(id="sibling", name="exec_command", arguments_json='{"cmd":"echo wrong > wrong.txt\n"}'),
        dict(id="test_tilted_start_04", name="exec_command", arguments_json=invalid),
    ])


@pytest.mark.parametrize("max_calls", [1, 3])
def test_bad_escape_rejects_original_batch_and_charges_normal_correction(fake_sdk, max_calls):
    bad = malformed_batch()
    corrected = envelope(calls=[call("exec_command", dict(cmd="echo ok > corrected.txt", yield_time_ms=5000),
                                        id="corrected")])
    final = envelope(calls=[call("submit_action", dict(format="raw", content="a"), id="done")])
    fake_sdk.scripts = [successful(reply) for reply in (bad, corrected, final)]
    agent = SimpleAgent(provider="codex", simple_agent_config={"tools": {
        "command": {"enabled": True, "executor": "local_experimental"}, "limits": {"max_calls": max_calls},
    }})
    try:
        state = agent._state(0)
        task = AgentRequest(AgentInputIdentity("run", "session", "case", "0", 0, "1"),
                            (Message.text("user", "Test local command handling."),))
        with patch.object(state.runtime.tools, "execute", wraps=state.runtime.tools.execute) as execute:
            if max_calls == 1:
                with pytest.raises(AgentLimitError, match="tool call/time budget"):
                    asyncio.run(state.runtime.complete(task))
                execute.assert_not_called()
                assert len(fake_sdk.requests) == 1
            else:
                response = asyncio.run(state.runtime.complete(task))
                assert response.text == "a" and response.usage.total_tokens == 3 * 31
                assert len(fake_sdk.requests) == 3
                execute.assert_called_once()
                assert execute.call_args.args[0].call_id == "corrected"
                assert (state.commands.root / "corrected.txt").is_file()
                exchange = next(e for e in state.runtime.history_snapshot if e.kind == "tool_exchange")
                for message in exchange.messages[1:]:
                    feedback = json.loads(message.parts[0].text)
                    assert feedback["batch_rejected"] and not feedback["executed"]
                    assert "new call IDs" in feedback["retry"] and "arguments_json" in feedback["detail"]
        assert not (state.commands.root / "wrong.txt").exists()
        first = state.model.calls[0]
        assert first["status"] == "rejected"
        assert first["response_metadata"]["assistant_raw"] == bad
        assert first["response_metadata"]["command_argument_rejections"] == [
            dict(call_id="test_tilted_start_04", name="exec_command")]
        assert "command_argument_recoveries" not in first["response_metadata"]
        assert [c["arguments_json"] for c in first["tool_calls"]] == [
            c["arguments_json"] for c in json.loads(bad)["tool_calls"]]
    finally:
        agent.close()


def test_command_rejection_requires_a_complete_bounded_declared_batch(commands):
    model = CodexModel(command_tools=True)
    invalid = raw(r'{"session_id":"s","chars":"\x27"}', "write_stdin")
    with pytest.raises(SubmissionResponseError) as rejected:
        model._parse(invalid, commands)
    assert rejected.value.completion.tool_calls[0].arguments_json.endswith(r'"\x27"}')
    assert "x27" not in rejected.value.reason
    first = json.loads(invalid)["tool_calls"][0]
    for sibling in (dict(first), dict(first, id="ok", name="unknown"),
                    dict(first, id="ok", name="cancel_command"),
                    dict(first, id="ok", arguments_json="x" * 131073),
                    dict(first, id="ok", arguments_json="\ud800"),
                    dict(first, id="bad id")):
        with pytest.raises(ModelResponseError) as failure:
            model._parse(envelope(calls=[first, sibling]), commands)
        assert type(failure.value) is ModelResponseError
    with pytest.raises(ModelResponseError) as failure:
        CodexModel()._parse(invalid, commands)
    assert type(failure.value) is ModelResponseError


def test_only_simple_codex_command_transport_is_versioned(monkeypatch):
    config = dict(agent_type="simple", provider="codex", name="command",
                  simple_agent={"tools": {"command": {"enabled": True, "executor": "local_experimental"}}})
    runtime = build_model_runtimes([config])[0]
    agent = runtime["agent"]
    try:
        version = agent.configuration_summary()["codex_command_transport_version"]
        assert version == codex_model.COMMAND_TRANSPORT_VERSION and agent._backend.command_tools
        identity = runtime["evaluation_identity"]
        assert identity == build_evaluation_identity(config) == _model_stub(config, 0)["evaluation_identity"]
        controls = [dict(config, provider="openai"), dict(config, simple_agent={}),
                    dict(config, agent_type="codex")]
        before = list(map(build_evaluation_identity, controls))
        monkeypatch.setattr(codex_model, "COMMAND_TRANSPORT_VERSION", version + 1)
        assert build_evaluation_identity(config) != identity
        assert list(map(build_evaluation_identity, controls)) == before
    finally:
        agent.close()
