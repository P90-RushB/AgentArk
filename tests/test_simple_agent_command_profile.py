"""Caller-owned command policy and actual offline command execution."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from agent_ark.agent.simple_agent import (
    AgentReuseError, CommandConfig, CommandProfile, CommandWorkspace, ModelCompletion,
    SimpleAgent, ToolCall, ToolError, ToolRegistry,
)
from test_simple_agent_command import begin, call, config, run


SETTINGS = {"tools": {"command": {"enabled": True, "executor": "local_experimental"}}}
OBS = {0: {"messages": [{"role": "user", "content": "Check your workspace and submit raw ok."}]}}


def test_only_a_python_caller_can_supply_the_profile(tmp_path):
    profile = CommandProfile(workspace=tmp_path, env={"SAMPLE": "value"})
    with pytest.raises(ValueError, match="opt-in"):
        SimpleAgent(command_profile=profile)
    with pytest.raises(ValueError):
        SimpleAgent(command_profile={}, simple_agent_config=SETTINGS)
    for key in ("workspace", "profile", "env", "backend", "allow_network", "package_policy", "shell"):
        with pytest.raises(ValueError):
            CommandConfig.from_mapping({**SETTINGS["tools"]["command"], key: True})
    for kwargs in ({"allow_network": 1}, {"package_policy": "online"}, {"package_policy": "system"},
                   {"env": {"Path": "other"}}, {"env": {"PIP_REQUIRE_VIRTUALENV": "0"}},
                   {"env": {"UV_OFFLINE": "0"}}, {"path_prefix": ("relative",)}, {"shell": "relative"},
                   {"backend": False}, {"backend": Mock(), "shell": "also-present"}):
        with pytest.raises(ValueError):
            CommandProfile(**kwargs)
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError):
        CommandWorkspace(tmp_path / "other", config(), profile=profile)
    with pytest.raises(ValueError):
        CommandWorkspace(tmp_path, config(), profile=profile, backend=Mock())
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(), profile=profile) as commands:
        commands.register(registry)
        session = begin(registry)
        for name in ("workspace", "env", "allow_network", "shell", "profile", "backend", "package_policy"):
            assert not call(session, "exec_command", cmd="echo invalid", **{name: True}).success
        assert not commands._jobs


def test_standalone_caller_shell_supplied_path_and_private_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PARENT_PRIVATE", "never-inherit")
    shell = (Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
             if os.name == "nt" else Path("/bin/bash"))
    extras = {"SAMPLE": "original", "TEST_PYTHON": sys.executable}
    prefix = tmp_path / "tool binaries"
    prefix.mkdir()
    profile = CommandProfile(env=extras, path_prefix=[prefix], shell=shell, package_policy="offline")
    extras["SAMPLE"] = "changed"
    with pytest.raises(TypeError):
        profile.env["SAMPLE"] = "edited"
    (tmp_path / "check.py").write_text("""from pathlib import Path
import os
assert os.environ['SAMPLE'] == 'original'
assert 'PARENT_PRIVATE' not in os.environ
assert Path(os.environ['PATH'].split(os.pathsep)[0]) == Path.cwd() / 'tool binaries'
assert os.environ['PIP_NO_INDEX'] == os.environ['UV_OFFLINE'] == os.environ['PIP_REQUIRE_VIRTUALENV'] == '1'
print('verified')
""")
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(), profile=profile) as commands:
        commands.register(registry)
        cmd = ('& $env:TEST_PYTHON check.py' if os.name == "nt"
               else '[[ -n "$BASH_VERSION" ]] && "$TEST_PYTHON" check.py')
        result = run(begin(registry), cmd=cmd, yield_time_ms=10000)
        assert result["exit_code"] == 0 and result["output"].strip() == "verified", result


class HostToolModel:
    async def complete(self, request):
        if not any(message.role == "tool" for message in request.messages):
            return ModelCompletion("Checking.", tool_calls=(ToolCall("run", "exec_command", json.dumps({
                "cmd": "echo host-check", "yield_time_ms": 5000,
            })),))
        receipt = json.loads(next(m.parts[0].text for m in request.messages if m.role == "tool"))
        assert receipt["status"] == "exited" and receipt["output"].strip() == "host-check"
        return ModelCompletion("Verified.", tool_calls=(
            ToolCall("finish", "submit_action", json.dumps({"format": "raw", "content": "ok"})),))


@pytest.mark.parametrize("injected", [False, True])
def test_agent_without_application_choices_keeps_policy_across_resets(tmp_path, injected):
    backend = None
    if injected:
        backend = Mock()
        backend.return_value.poll.return_value = dict(status="exited", output="host-check", exit_code=0, truncated=False)
    profile = CommandProfile(workspace=tmp_path, backend=backend, env={"APPROVED": "private-setting"},
                             package_policy="online", allow_network=True)
    agent = SimpleAgent(command_profile=profile, simple_agent_config=SETTINGS, model_backend=HostToolModel())
    try:
        with pytest.raises(ValueError, match="cannot override"), agent.application_workspace(tmp_path):
            pytest.fail("Should reject changing command profile")
        with pytest.raises(AgentReuseError, match="single agent"):
            agent.forward({0: OBS[0], 1: OBS[0]})
        for _ in range(2):
            preview = str(agent.build_request_messages(OBS))
            assert "online sources" in preview and "offline" not in preview and "wheelhouse" not in preview
            result, traces = agent.forward_with_trace(OBS)
            assert result[0]["action"] == "ok"
            assert agent._states[0].commands.root == tmp_path
            summary = traces[0]["simple_agent"]["tools"]["command"]
            assert summary["profile"] == "caller" and summary["allow_network"]
            assert summary["backend"] == ("injected" if injected else "local")
            assert tmp_path.name not in str(traces) and "private-setting" not in str(traces)
            agent.reset()
        if injected:
            assert backend.call_count == 2
            env = backend.call_args.kwargs["env"]
            assert env["APPROVED"] == "private-setting" and env["PIP_REQUIRE_VIRTUALENV"] == "1"
            assert "UV_OFFLINE" not in env and "PIP_NO_INDEX" not in env
    finally:
        agent.close()
    assert tmp_path.is_dir()


@pytest.mark.parametrize("failure", [
    RuntimeError("backend detail"), ValueError("backend detail"), ToolError("backend detail"), {},
    dict(status="running", output="backend detail", truncated=0),
    dict(status="private", output="backend detail", truncated=False),
    dict(status="exited", output="backend detail", truncated=False, exit_code=True),
])
def test_bad_initial_poll_cancels_unreachable_job_and_releases_slot(tmp_path, failure):
    bad, good = Mock(), Mock()
    bad.poll.side_effect = [failure]
    good.poll.return_value = dict(status="exited", output="recovered", exit_code=0, truncated=False)
    backend = Mock(side_effect=[bad, good])
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(max_sessions=1), profile=CommandProfile(backend=backend)) as commands:
        commands.register(registry)
        session = begin(registry)
        failed = call(session, "exec_command", cmd="echo failure")
        assert not failed.success and "backend detail" not in failed.parts[0].text
        bad.cancel.assert_called_once_with()
        assert not commands._jobs
        assert run(session, cmd="echo recovery")["output"] == "recovered"


def test_backend_cancel_failure_does_not_skip_remaining_jobs(tmp_path):
    first, second = Mock(), Mock()
    for job in (first, second):
        job.poll.return_value = dict(status="running", output="", truncated=False)
    first.cancel.side_effect = RuntimeError("backend detail")
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(), backend=Mock(side_effect=[first, second])) as commands:
        commands.register(registry)
        session = begin(registry)
        for _ in range(2):
            run(session, cmd="start")
        with pytest.raises(ToolError, match="cancel"):
            commands.cancel_all()
        second.cancel.assert_called_once_with()
        assert not commands._jobs


def test_backend_metadata_and_excess_output_are_private_and_rejected_input_is_recoverable(tmp_path):
    job = Mock()
    raw = dict(status="running", output="a你好", truncated=False, session_id="private", debug="private")
    job.poll.side_effect = [raw, ValueError("private"), dict(raw, status="cancelled", exit_code=-1)]
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(max_output_bytes=5), backend=Mock(return_value=job)) as commands:
        commands.register(registry)
        session = begin(registry)
        result = run(session, cmd="echo")
        key = result.pop("session_id")
        assert key != "private" and raw["session_id"] == "private"
        assert result == dict(status="running", output="a你", truncated=True)
        assert not call(session, "write_stdin", session_id=key, chars="test").success
        assert run(session, "cancel_command", session_id=key) == dict(
            status="cancelled", output="a你", exit_code=-1, truncated=True)


def test_backend_failure_cannot_fall_back_to_local_execution(tmp_path):
    backend = Mock(side_effect=ToolError("backend detail"))
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(), profile=CommandProfile(backend=backend)) as commands:
        commands.register(registry)
        result = call(begin(registry), "exec_command", cmd="echo unexpected > local.txt")
        assert not result.success and "backend detail" not in str(result)
        assert not (tmp_path / "local.txt").exists() and not commands._jobs


def test_close_cleans_all_agents_owned_model_and_loop_despite_cancel_error(monkeypatch):
    first, second = Mock(), Mock()
    for job in first, second:
        job.poll.return_value = dict(status="running", output="", truncated=False)
    first.cancel.side_effect = RuntimeError("backend detail")
    model = HostToolModel()
    model.close = AsyncMock()
    monkeypatch.setattr(SimpleAgent, "_new_backend", lambda self: model)
    backend = Mock(side_effect=[first, second])
    agent = SimpleAgent(command_profile=CommandProfile(backend=backend), simple_agent_config=SETTINGS)
    try:
        # Establish two independent runtimes with pending commands.
        async def complete(request):
            if any(m.role == "tool" for m in request.messages):
                return ModelCompletion("Ready.", tool_calls=(
                    ToolCall("finish", "submit_action", json.dumps({"format": "raw", "content": "ok"})),))
            return ModelCompletion("Starting.", tool_calls=(ToolCall("run", "exec_command", '{"cmd":"run"}'),))

        model.complete = complete
        agent.forward({0: OBS[0], 1: OBS[0]})
        roots = [state.commands.root for state in agent._states.values()]
        assert len(set(roots)) == 2
        with pytest.raises(ToolError, match="cancel"):
            agent.close()
        second.cancel.assert_called_once_with()
        model.close.assert_awaited_once()
        assert agent._closed and agent._loop is None and not agent._states
        assert not any(root.exists() for root in roots)
    finally:
        agent.close()
