"""Standalone, opt-in command tools. These tests do not need a model or game."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from agent_ark.agent.simple_agent import (
    AgentInputIdentity, AgentLimitError, AgentRequest, CommandConfig, CommandWorkspace,
    FileWorkspace, ImagePart, Message, ToolCall, ToolLimits, ToolRegistry, encode_png,
)


def config(**options):
    return CommandConfig.from_mapping(dict(enabled=True, executor="local_experimental", **options))


def begin(registry, episode="one", number=1):
    key = AgentInputIdentity("run", "session", episode, "user", 1, str(number))
    request = AgentRequest(key, (Message.text("user", "Use a private workspace."),))
    registry.accept_input(request)
    return registry.begin(request)


def call(session, name, **args):
    return session._owner.execute(ToolCall(str(session.calls), name, json.dumps(args)), session)


def run(session, name="exec_command", **args):
    result = call(session, name, **args)
    assert result.success, result.parts
    return json.loads(result.parts[0].text)


def test_opt_in_and_portable_config(tmp_path):
    assert not ToolRegistry().specs
    assert CommandConfig.from_mapping(None).summary() == {"enabled": False}
    assert config().summary() == config(timeout_seconds=300, max_output_bytes=8192, max_sessions=4).summary()
    assert str(tmp_path) not in json.dumps(config().summary())
    for invalid in (True, {"enabled": 1}, {"enabled": True}, {"executor": "sandbox"}, {"network": True},
                    {"timeout_seconds": float("nan")}, {"timeout_seconds": True}, {"max_sessions": 0},
                    {"max_output_bytes": False}, {"max_output_bytes": 65537}):
        with pytest.raises(ValueError):
            CommandConfig.from_mapping(invalid)
    with pytest.raises(ValueError):
        CommandWorkspace(tmp_path, CommandConfig())
    with pytest.raises(ValueError):
        CommandWorkspace(tmp_path, config(), env={"PATH": "untrusted"})


def test_native_clean_environment_and_workspace_venv(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-secret")
    monkeypatch.setenv("PYTHONPATH", "unexpected")
    monkeypatch.setenv("HTTPS_PROXY", "private")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "verify.py").write_text("""import os, sys
from pathlib import Path
assert not {"OPENAI_API_KEY", "PYTHONPATH", "HTTPS_PROXY"}.intersection(os.environ)
assert os.environ["PIP_NO_INDEX"] == os.environ["UV_OFFLINE"] == "1"
assert Path(sys.prefix) == Path.cwd() / ".venv"
print("local-venv-ok")
""")
    registry = FileWorkspace(tmp_path / "files")
    with CommandWorkspace(tmp_path, config(), env={"APPROVED_PYTHON": sys._base_executable}) as commands:
        commands.register(registry)
        assert {"view_image", "view_workspace_image", "exec_command", "write_stdin", "cancel_command"} <= {
            spec.name for spec in registry.specs}
        session = begin(registry)
        cmd = ("& $env:APPROVED_PYTHON -m venv --without-pip .venv; ./.venv/Scripts/python.exe verify.py"
               if os.name == "nt" else
               '"$APPROVED_PYTHON" -m venv --without-pip .venv && ./.venv/bin/python verify.py')
        result = run(session, cmd=cmd, workdir="dir", yield_time_ms=10000)
        assert result["status"] == "exited" and result["exit_code"] == 0, result
        assert "local-venv-ok" in result["output"]
    assert (tmp_path / "dir" / ".venv").is_dir()
    assert not call(session, "exec_command", cmd="echo closed").success


def test_interactive_across_turns_and_stale_ids(tmp_path):
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(max_sessions=1)) as commands:
        commands.register(registry)
        first = begin(registry)
        cmd = 'python -u -c "import sys; print(sys.stdin.read())"'
        key = run(first, cmd=cmd, yield_time_ms=0)["session_id"]
        assert not call(first, "exec_command", cmd="echo extra").success
        assert not call(first, "write_stdin", session_id=key, chars="x"*8193).success
        second = begin(registry, number=2)
        receipt = run(second, "write_stdin", session_id=key, chars="from second turn", eof=True, yield_time_ms=5000)
        assert receipt["status"] == "exited" and receipt["output"].strip() == "from second turn"
        assert not call(second, "write_stdin", session_id=key).success
        key = run(second, cmd=cmd, yield_time_ms=0)["session_id"]
        fresh = begin(registry, episode="two")
        assert not call(fresh, "cancel_command", session_id=key).success and not commands._jobs


def test_multiline_native_script_survives_quotes_and_unicode(tmp_path):
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config()) as commands:
        commands.register(registry)
        body = """print('你好')
print('mixed "quotes" in a program')
"""
        if os.name == "nt":
            cmd = "@'\n" + body + "'@ | Set-Content -Encoding UTF8 example.py\npython example.py"
        else:
            cmd = "cat > example.py <<'EOF'\n" + body + "EOF\npython example.py"
        result = run(begin(registry), cmd=cmd, yield_time_ms=5000)
        assert result["output"].splitlines() == ['你好', 'mixed "quotes" in a program'], result


def test_tiny_remaining_budget_rejects_before_side_effect(tmp_path):
    registry = ToolRegistry(limits=ToolLimits(max_text_bytes=90))
    with CommandWorkspace(tmp_path, config()) as commands:
        commands.register(registry)
        result = call(begin(registry), "exec_command", cmd="echo side-effect > proof", yield_time_ms=0)
        assert not result.success and "receipt" in result.parts[0].text
        assert not commands._jobs and not (tmp_path / "proof").exists()


def test_command_arguments_workspace_image_and_links(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    png = encode_png(b"ABC", 1, 1)
    (root / "frame.png").write_bytes(png)
    (root / "wrong.png").write_bytes(png[:12])
    (tmp_path / "outside.png").write_bytes(png)
    os.link(tmp_path / "outside.png", root / "link.png")
    registry = ToolRegistry()
    with CommandWorkspace(root, config()) as commands:
        commands.register(registry)
        session = begin(registry)
        for args in ({"cmd": " "}, {"cmd": "x\0y"}, {"cmd": "echo", "workdir": ".."},
                     {"cmd": "echo", "workdir": str(tmp_path)}, {"cmd": "echo", "env": {}},
                     {"cmd": "echo", "shell": "custom"}, {"cmd": "echo", "yield_time_ms": True}):
            assert not call(session, "exec_command", **args).success
        for name in ("../outside.png", str(root / "frame.png"), "wrong.png", "link.png", "missing"):
            assert not call(session, "view_workspace_image", path=name).success
        result = call(session, "view_workspace_image", path="frame.png")
        assert result.success and result.parts[1] == ImagePart(png, width=1, height=1)
        if os.name != "nt":
            (root / "linked").symlink_to(tmp_path, target_is_directory=True)
            assert not call(session, "exec_command", cmd="echo bad", workdir="linked").success
            assert not call(session, "view_workspace_image", path="linked/outside.png").success


def test_large_binary_stdout_is_bounded_and_drained(tmp_path):
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(max_output_bytes=256)) as commands:
        commands.register(registry)
        result = run(begin(registry), cmd='python -c "import sys; sys.stdout.buffer.write(bytes([255])*1000000)"',
                     yield_time_ms=10000)
        assert result["status"] == "exited" and result["exit_code"] == 0
        assert result["truncated"] and 0 < len(result["output"]) <= 256


def test_background_timeout_reaps_process_without_polling(tmp_path):
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config(timeout_seconds=.2)) as commands:
        commands.register(registry)
        session = begin(registry)
        cmd = 'python -c "import time; time.sleep(20)"'
        key = run(session, cmd=cmd, yield_time_ms=0)["session_id"]
        job = commands._jobs[key][1]
        assert job._done.wait(3) and job._process.poll() is not None
        assert run(session, "write_stdin", session_id=key)["status"] == "timeout"
        assert not commands._jobs


def test_poll_clips_wait_and_cancels_at_tool_deadline(tmp_path, monkeypatch):
    from agent_ark.agent.simple_agent import command, tools

    # Windows Event.wait can return before the next coarse monotonic clock tick.
    # Advance only the tool clock by the actual wait requested from the backend.
    clock = Mock()
    clock.monotonic.return_value = 100.0
    monkeypatch.setattr(command, "time", clock)
    monkeypatch.setattr(tools, "time", clock)

    def poll(seconds, **kwargs):
        clock.monotonic.return_value += seconds
        return dict(status="running", output="", truncated=False)

    backend = Mock()
    backend.return_value.poll.side_effect = poll
    registry = ToolRegistry(limits=ToolLimits(timeout_seconds=.05))
    with CommandWorkspace(tmp_path, config(), backend=backend) as commands:
        commands.register(registry)
        session = begin(registry)
        with pytest.raises(AgentLimitError):
            call(session, "exec_command", cmd="echo test", yield_time_ms=30000)
        assert backend.return_value.poll.call_args.args[0] == pytest.approx(.05)
        backend.return_value.cancel.assert_called_once_with()
        assert not commands._jobs


def test_cancel_owns_process_tree_and_no_stale_session(tmp_path):
    (tmp_path / "launch.py").write_text("""from pathlib import Path
import subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
Path('child.pid').write_text(str(child.pid))
time.sleep(30)
""")
    registry = ToolRegistry()
    with CommandWorkspace(tmp_path, config()) as commands:
        commands.register(registry)
        session = begin(registry)
        key = run(session, cmd="python launch.py", yield_time_ms=0)["session_id"]
        job = commands._jobs[key][1]
        pid_file = tmp_path / "child.pid"
        deadline = time.monotonic() + 5
        while (not pid_file.is_file() or not pid_file.read_text()) and time.monotonic() < deadline:
            time.sleep(.02)
        pid = int(pid_file.read_text())
        if os.name == "nt":
            import ctypes
            from ctypes.wintypes import HANDLE
            kernel = ctypes.WinDLL("kernel32")
            kernel.OpenProcess.restype = HANDLE
            child = HANDLE(kernel.OpenProcess(0x00100000, False, pid))
            assert child and kernel.WaitForSingleObject(child, 0) == 258
        else:
            assert os.getpgid(pid) == job._process.pid
        # A process that ignores input must not make cancellation block.
        for _ in range(6):
            call(session, "write_stdin", session_id=key, chars="a"*8192, yield_time_ms=0)
        assert run(session, "cancel_command", session_id=key)["status"] == "cancelled"
        assert job._process.poll() is not None
        assert not call(session, "write_stdin", session_id=key).success
        if os.name == "nt":
            try:
                assert kernel.WaitForSingleObject(child, 1000) == 0
            finally:
                kernel.CloseHandle(child)
        elif sys.platform.startswith("linux"):
            status = Path(f"/proc/{pid}/stat")
            assert not status.exists() or status.read_text().split()[2] == "Z"


@pytest.mark.skipif(os.name != "nt", reason="Windows Job kill-on-close")
def test_owner_exit_kills_windows_job(tmp_path):
    import ctypes
    from ctypes.wintypes import HANDLE
    from agent_ark.agent.simple_agent import command_process

    # Keep a handle to the actual child while the short-lived supervisor exits
    # without Python cleanup. The kernel must terminate the owned job.
    code = """import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from command_process import CommandProcess, command_environment
job = CommandProcess('python child.py', cwd=Path.cwd(), env=command_environment(Path.cwd()),
                     timeout_seconds=30, max_output_bytes=256)
sys.stdin.readline()
os._exit(0)
"""
    (tmp_path / "child.py").write_text(
        "from pathlib import Path\nimport os, time\nPath('pid').write_text(str(os.getpid()))\ntime.sleep(20)")
    with subprocess.Popen([sys.executable, "-I", "-B", "-c", code, str(Path(command_process.__file__).parent)],
                          cwd=tmp_path, stdin=subprocess.PIPE) as owner:
        pid_file = tmp_path / "pid"
        deadline = time.monotonic() + 6
        while (not pid_file.is_file() or not pid_file.read_text()) and time.monotonic() < deadline:
            time.sleep(.02)
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = HANDLE
        child = HANDLE(kernel.OpenProcess(0x00100000, False, int(pid_file.read_text())))
        try:
            assert child and kernel.WaitForSingleObject(child, 0) == 258
            owner.communicate(input=b"exit\n", timeout=3)
            assert owner.returncode == 0 and kernel.WaitForSingleObject(child, 1500) == 0
        finally:
            kernel.CloseHandle(child)
