"""Trusted model command profiles, without remote APIs or package downloads."""
from copy import deepcopy
import os
from pathlib import Path
import sys

import pytest

from agent_ark.agent.simple_agent import (
    AgentReuseError, CommandConfig, CommandProfile, CommandWorkspace, SimpleAgent, ToolRegistry,
)
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity
from agent_ark.ark_eval.fast_policy import build_application_choices
from agent_ark.ark_eval.run_api_agent import build_model_runtimes, load_eval_config
from agent_ark.ark_eval.run_parallel_api_eval import _model_stub
from test_simple_agent_command import begin, run
from test_simple_agent_command_profile import HostToolModel, OBS


COMMAND = dict(enabled=True, executor="local_experimental")


def model_config(**command):
    return dict(agent_type="simple", provider="openai", model="test",
                simple_agent={"tools": {"command": dict(COMMAND, **command)}})


@pytest.mark.parametrize("provider", ["openai", "codex"])
def test_eval_yaml_loads_without_mutating_inputs_or_logging_private_fields(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("WORK_PARENT", str(tmp_path))
    monkeypatch.setenv("COMMAND_PY", sys.executable)
    path = tmp_path / "operator.yaml"
    path.write_text("""
env_cfg:
  runtime_sandbox: {enabled: true}
models:
  - agent_type: simple
    model: test
    simple_agent:
      tools:
        command:
          enabled: true
          executor: local_experimental
          profile:
            workspace_parent: ${WORK_PARENT}
            python_executable: $COMMAND_PY
            env: {LITERAL: "$WORK_PARENT", MODE: "caller-only-value"}
            path_prefix: [$WORK_PARENT]
            allow_network: true
            package_policy: online
""", encoding="utf-8")
    config = load_eval_config(str(path))["models"][0]
    config["provider"] = provider
    original = deepcopy(config)
    runtime = build_model_runtimes([config])[0]
    agent = runtime["agent"]
    try:
        identity = runtime["evaluation_identity"]
        assert identity == build_evaluation_identity(config) == _model_stub(config, 0)["evaluation_identity"]
        assert config == original and not agent.tools_enabled
        assert agent.command_workspace_parent == tmp_path
        assert agent.command_python_executable == Path(sys.executable)
        profile = agent.command_config.profile
        assert profile.env["LITERAL"] == "$WORK_PARENT" and profile.path_prefix == (tmp_path,)
        preview = str(agent.build_request_messages(OBS))
        assert "AGENTARK_PYTHON" in preview and "online sources" in preview and "wheelhouse" not in preview
        summary = agent.configuration_summary()["tools"]["command"]
        assert summary["python_executable"] == "configured" and len(summary["profile_sha256"]) == 64
        records = preview + str(summary) + str(identity) + repr(profile)
        assert all(item not in records for item in (tmp_path.name, "caller-only-value", "$WORK_PARENT", sys.executable))
    finally:
        agent.close()


def test_legacy_command_identity_and_normalized_profile_fingerprints(tmp_path, monkeypatch):
    original = build_evaluation_identity(model_config())["config_sha256"]
    assert original == ("30a2d3893627144b1463280d889c9f3a0b273a24796c4dd3b5948939f9ec1544" if os.name == "nt" else
                        "cbc94cb32ce513d8a763295ebeeed76a8cab78bca64d42b8e9aa5da9697021c2")
    monkeypatch.setenv("WORK_ROOT", str(tmp_path))

    def digest(**settings):
        return build_evaluation_identity(model_config(profile=settings))["config_sha256"]

    assert digest() == digest(allow_network=False, package_policy="installed", path_prefix=[], env={})
    assert digest(workspace="$WORK_ROOT") == digest(workspace=str(tmp_path))
    assert digest(env={"A": "one", "B": "two"}) == digest(env={"B": "two", "A": "one"})
    assert len({
        original, digest(), digest(workspace=str(tmp_path)), digest(workspace_parent=str(tmp_path)),
        digest(env={"MODE": "A"}), digest(env={"MODE": "B"}), digest(path_prefix=[str(tmp_path)]),
        digest(python_executable=sys.executable), digest(allow_network=True),
        digest(allow_network=True, package_policy="online"), digest(package_policy="offline"),
    }) == 11


def test_profile_validation_precedes_construction_and_parallel_resume(tmp_path):
    for profile in (
        None, True, "module.factory", {"backend": None}, {"backend": "module.factory"}, {"unknown": 42},
        {"workspace": ""}, {"workspace": "."}, {"workspace": str(tmp_path / "missing")},
        {"workspace": str(tmp_path), "workspace_parent": str(tmp_path)},
        {"workspace_parent": ["dir"]}, {"shell": False}, {"path_prefix": str(tmp_path)},
        {"path_prefix": ["relative"]}, {"path_prefix": [None]}, {"env": {"MODE": 1}},
        {"env": {"PATH": "override"}}, {"env": {"pip_require_virtualenv": "0"}},
        {"env": {"agentark_python": "override"}, "python_executable": sys.executable},
        {"python_executable": str(tmp_path)}, {"python_executable": "python"},
        {"allow_network": "false"}, {"package_policy": "online"}, {"package_policy": "global"},
    ):
        cfg = model_config(profile=profile)
        with pytest.raises(ValueError):
            build_evaluation_identity(cfg)
        with pytest.raises(ValueError):
            SimpleAgent(simple_agent_config=cfg["simple_agent"])
    with pytest.raises(ValueError, match="agent_type"):
        build_evaluation_identity(dict(model_config(profile={}), agent_type="api"))
    for command in ({"profile": {}}, {"enabled": True, "profile": {}}, dict(COMMAND, enabled=False, profile={})):
        with pytest.raises(ValueError):
            CommandConfig.from_mapping(command)
    with pytest.raises(ValueError, match="either"):
        SimpleAgent(command_profile=CommandProfile(), simple_agent_config=model_config(profile={})["simple_agent"])


@pytest.mark.parametrize("policy,network", [("installed", True), ("offline", False), ("online", True)])
def test_actual_selected_python_and_installer_defaults(tmp_path, monkeypatch, policy, network):
    executable = sys.executable
    monkeypatch.setenv("PRIVATE_TEST_SETTING", "host-only")
    monkeypatch.setenv("AGENTARK_PYTHON", "ignored")
    # The supervisor stays on the host. The shell should use only the selected interpreter.
    monkeypatch.setattr(sys, "executable", str(tmp_path / "wrong" / "python"))
    shell = (Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
             if os.name == "nt" else Path("/bin/sh"))
    profile = dict(workspace=str(tmp_path), python_executable=executable, shell=str(shell),
                   allow_network=network, package_policy=policy, env={"LABEL": "expected"})
    config = CommandConfig.from_mapping(dict(COMMAND, profile=profile))
    (tmp_path / "verify.py").write_text(f"""import os, sys
from pathlib import Path
env = os.environ
assert env["AGENTARK_PYTHON"] == {executable!r} and Path(sys.executable) == Path(env["AGENTARK_PYTHON"])
assert Path(env["PATH"].split(os.pathsep)[0]) == Path(sys.executable).parent
assert env["LABEL"] == "expected" and "PRIVATE_TEST_SETTING" not in env
assert env["PIP_REQUIRE_VIRTUALENV"] == "1"
assert env.get("PIP_NO_INDEX") == env.get("UV_OFFLINE") == {None if policy == "online" else "1"!r}
print("verified")
""", encoding="utf-8")
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config) as commands:
        commands.register(registry)
        invoke = "& $env:AGENTARK_PYTHON" if os.name == "nt" else '"$AGENTARK_PYTHON"'
        receipt = run(begin(registry), cmd=invoke + " verify.py", yield_time_ms=10000)
        assert receipt["exit_code"] == 0 and receipt["output"].strip() == "verified", receipt
    assert os.environ["AGENTARK_PYTHON"] == "ignored"


def test_workspace_lifetime_and_seat_isolation(tmp_path):
    for key in ("workspace", "workspace_parent"):
        cfg = model_config(profile={key: str(tmp_path)})["simple_agent"]
        agent = SimpleAgent(simple_agent_config=cfg, model_backend=HostToolModel())
        two = {0: OBS[0], 1: OBS[0]}
        try:
            if key == "workspace":
                marker = tmp_path / "owned"
                marker.touch()
                with pytest.raises(AgentReuseError, match="single agent"):
                    agent.forward(two)
                agent.forward(OBS)
                assert agent._states[0].commands.root == tmp_path
                agent.reset()
                assert marker.is_file()
            else:
                agent.forward(two)
                roots = {state.commands.root for state in agent._states.values()}
                assert len(roots) == 2 and all(root.parent == tmp_path for root in roots)
                agent.reset()
                assert not any(root.exists() for root in roots)
                agent.forward(OBS)
                assert agent._states[0].commands.root not in roots
        finally:
            agent.close()
        assert tmp_path.is_dir() and not list(tmp_path.glob("simple-command-*"))


@pytest.mark.parametrize("policy", ["installed", "offline", "online"])
def test_application_workspace_uses_private_case_and_preserves_trusted_environment(tmp_path, policy):
    case = tmp_path / "case"
    case.mkdir()
    choices = build_application_choices(dict(version=1, fields={}, cameras=[0]), None)
    environments = [{"MODE": "verify"}]
    if policy == "offline":
        environments.extend([{"pip_find_links": "override"}, {"AGENTARK_PYTHON_1": "override"}])
    for env in environments:
        cfg = model_config(profile=dict(workspace_parent=str(tmp_path), python_executable=sys.executable,
                                        package_policy=policy, allow_network=policy == "online", env=env))["simple_agent"]
        agent = SimpleAgent(simple_agent_config=cfg, model_backend=HostToolModel())
        try:
            agent.enable_application_choices(choices)
            workspace = agent.application_workspace(case, base_executables=(sys.executable,))
            if "MODE" not in env or policy == "online":
                match = "package_policy" if policy == "online" else "cannot override"
                with pytest.raises(ValueError, match=match), workspace:
                    pytest.fail("Should reject conflicting application variables")
                assert agent._application_root is None
                continue
            summary = agent.configuration_summary()
            with workspace:
                preview = str(agent.build_request_messages(OBS))
                agent.forward(OBS)
                commands = agent._states[0].commands
                description = next(t.description for t in commands._registry.specs if t.name == "exec_command")
                for text in (preview, description):
                    assert "AGENTARK_PYTHON_1" in text and "wheelhouse/" in text
                    assert "Use installed dependencies only." not in text and sys.executable not in text
                    assert tmp_path.name not in text and "online sources" not in text
                assert commands.root == case and commands._env["MODE"] == "verify"
                assert commands._env["AGENTARK_PYTHON"] == commands._env["AGENTARK_PYTHON_1"] == sys.executable
                assert commands._env["PIP_REQUIRE_VIRTUALENV"] == "1"
                assert commands._env["PIP_FIND_LINKS"] == (case / "wheelhouse").as_uri()
                assert summary == agent.configuration_summary()
            assert case.is_dir() and not agent._states
            assert agent.command_config.profile.env == env
        finally:
            agent.close()
