"""Codex preflight tests, including opt-in account-free CLI integration."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent_ark.ark_eval import preflight_codex as probe


@pytest.mark.parametrize("changes", [
    {"agent_type": "simple"}, {"sandbox": "full_access"}, {"sandbox": "workspace_write"},
    {"codex_context_mode": "auto"}, {"cwd": "private"}, {"codex_windows_sandbox": "disabled"},
])
def test_reject_incompatible_or_unresolved_profiles(changes):
    with pytest.raises(probe.CodexProbeError):
        probe.probe_codex({"provider": "codex", **changes}, require_shell=False)


@pytest.mark.parametrize("imports", ["numpy", ["numpy;echo"], ["cv2'"], ["$(pwd)"], [None]])
def test_reject_non_module_arguments_before_startup(imports):
    with pytest.raises(probe.CodexProbeError, match="module names"):
        probe.probe_codex({"provider": "codex"}, require_shell=False, required_imports=imports)


def test_cli_override_env_and_bundle(monkeypatch, tmp_path):
    client = pytest.importorskip("openai_codex.client")
    env = probe._environment(tmp_path)
    files = {}
    for name in ("codex_bin", "AGENTARK_CODEX_BIN", "sdk"):
        files[name] = path = tmp_path / name
        path.write_bytes(name.encode())
    monkeypatch.setattr(client, "_installed_codex_path", lambda: files["sdk"])
    monkeypatch.setenv("AGENTARK_CODEX_BIN", str(files["AGENTARK_CODEX_BIN"]))
    version = "codex-cli 0.180.0-alpha.5.1"

    def run(args, **kwargs):
        assert args[1:] == ["--version"] and kwargs["env"] is env
        return SimpleNamespace(stdout=version)

    monkeypatch.setattr(subprocess, "run", run)
    for name, path in files.items():
        if name == "sdk":
            monkeypatch.delenv("AGENTARK_CODEX_BIN")
        info = probe._cli_info({"codex_bin": str(path)} if name == "codex_bin" else {}, env)
        assert info["cli_source"] == name
        assert info["cli_path"] == str(path)
        assert info["cli_sha256"] == hashlib.sha256(name.encode()).hexdigest()
        assert info["cli_version"] == version
    monkeypatch.setenv("AGENTARK_CODEX_BIN", str(tmp_path / "missing"))
    with pytest.raises(probe.CodexProbeError, match="AGENTARK_CODEX_BIN"):
        probe._cli_info({}, env)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTARK_CODEX_BIN", "AGENTARK_CODEX_BIN")
    for config in ({"codex_bin": "codex_bin"}, {}):
        with pytest.raises(probe.CodexProbeError, match="absolute"):
            probe._cli_info(config, env)


def test_isolated_worker_environment_and_cleanup(monkeypatch, tmp_path):
    private = "private-sentinel"
    for key in ("OPENAI_API_KEY", "HTTP_PROXY", "CODEX_HOME", "AGENTARK_ENV_PATH", "OPENAI_BASE_URL"):
        monkeypatch.setenv(key, private)
    monkeypatch.setattr(probe, "_cli_info", lambda *_: {"cli_source": "sdk"})

    def run(args, *, env, cwd, input, **kwargs):
        assert private not in input + repr(env)
        assert env["AGENTARK_AUTO_LOAD_DOTENV"] == "0"
        assert Path(env["CODEX_HOME"]).parent == cwd.parent and cwd.parent.parent == tmp_path
        assert list(cwd.iterdir()) == []
        options = json.loads(input)
        assert options["model"]["codex_bin"] is None
        assert options["model"]["codex_model_provider"] == probe._PROVIDER
        assert options["model"]["model"] == probe._MODEL
        raise subprocess.TimeoutExpired(args, timeout=1, output=private)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(probe.CodexProbeError) as caught:
        probe.probe_codex({"provider": "codex", "codex_model_provider": private, "model": private,
                           "api_key": private, "base_url": private}, require_shell=False, work_root=tmp_path)
    assert caught.value.stage == "timeout"
    assert private not in str(caught.value) + repr(caught.value.details)
    assert list(tmp_path.iterdir()) == [] and os.environ["CODEX_HOME"] == private


def test_reject_effective_sandbox_or_provider_mismatch(tmp_path):
    policy = {"type": "workspaceWrite", "networkAccess": False, "writableRoots": [],
              "excludeSlashTmp": True, "excludeTmpdirEnvVar": True}
    response = {"model": probe._MODEL, "modelProvider": probe._PROVIDER, "approvalPolicy": "never",
                "cwd": str(tmp_path), "sandbox": policy}
    assert probe._policy(response, tmp_path)["network_access"] is False
    for change in ({"networkAccess": True}, {"excludeTmpdirEnvVar": False}, {"excludeSlashTmp": False},
                   {"writableRoots": [str(tmp_path.parent)]}, {"type": "dangerFullAccess"}):
        with pytest.raises(probe.CodexProbeError):
            probe._policy(dict(response, sandbox={**policy, **change}), tmp_path)
    for change in ({"modelProvider": "other"}, {"cwd": str(tmp_path.parent)}, {"approvalPolicy": "on-request"}):
        with pytest.raises(probe.CodexProbeError):
            probe._policy({**response, **change}, tmp_path)


def test_lean_script_requires_observation_ids_and_no_shell():
    steps = probe._script({"model": {"codex_action_transport": "native", "codex_context_mode": "lean",
                                     "codex_interaction_mode": "continuous"},
                           "shell": False}, None)
    request = {"input": [{"text": "Current observation_id: 56"}],
               "tools": [{"type": "function", "name": "submit_action"}]}
    assert steps[0](request, 1)[1]["observation_id"] == 56
    with pytest.raises(probe.CodexProbeError, match="observation ID"):
        steps[0](dict(request, input=[]), 1)
    request["tools"].append({"type": "namespace", "name": "tools", "tools": [
        {"type": "function", "name": "exec_command"}]})
    with pytest.raises(probe.CodexProbeError, match="exposed"):
        steps[0](request, 1)


@pytest.mark.parametrize("transport, mode, shell, count", [
    ("native", "continuous", False, 3), ("native", "single_step", False, 2),
    ("legacy", "single_step", False, 0), ("native", "continuous", True, 5),
    ("native", "single_step", True, 4), ("legacy", "single_step", True, 3),
])
def test_real_loopback_probe(tmp_path, transport, mode, shell, count):
    if os.environ.get("AGENTARK_TEST_CODEX_NATIVE") != "1":
        pytest.skip("Set AGENTARK_TEST_CODEX_NATIVE=1 to run the isolated local Codex CLI")
    pytest.importorskip("openai_codex")
    cli = os.environ.get("AGENTARK_CODEX_BIN") or shutil.which("codex")
    if not cli:
        pytest.skip("Supply a compatible AGENTARK_CODEX_BIN")
    model = {"provider": "codex", "codex_bin": cli, "codex_action_transport": transport,
             "codex_interaction_mode": mode}
    if shell:
        model.update(codex_context_mode="default", sandbox="workspace_write")
        if os.name == "nt":
            model.update(codex_windows_sandbox="mxc")
    result = probe.probe_codex(model, require_shell=shell, required_imports=("numpy",) if shell else (),
                               work_root=tmp_path)
    assert result["loopback_requests"] == count and result["real_model_requests"] == 0
    assert result["check"] == ("synthetic_turn" if count else "app_server_startup")
    assert (result["native"] is not None) == (transport == "native")
    if shell:
        assert result["shell"]["exit_codes"] == [0, 0]
        assert result["shell"]["read"] and result["shell"]["write"]
        assert Path(result["shell"]["python"]).parent == Path(sys.executable).parent
        assert result["shell"]["imports"]["numpy"]
    else:
        assert result["shell"] is None
    assert not list(tmp_path.iterdir())
