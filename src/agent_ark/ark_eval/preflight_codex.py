"""Exercise CodexAgent against a disposable loopback Responses provider.

The SDK inherits os.environ, so the app-server and scripted model run in a
separate Python process. No task prompt, account, or configured provider is
passed into it. The only actions are fixed synthetic decisions and, for
workspace evaluations, two real shell commands in that agent's SDK thread.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping, Sequence

from .evaluation_identity import codex_action_metadata, resolved_agent_name


_PROVIDER = "agentark_preflight"
_MODEL = "agentark-synthetic-model"
_SHELL_TOOLS = ("exec_command", "shell_command", "shell")
_ACTION = '{"name":"Tap","arguments":{"value":%d}}'
_RECEIPT = "AGENTARK_PREFLIGHT "


class CodexProbeError(RuntimeError):
    """A bounded diagnostic with credential-free evidence collected so far."""

    def __init__(self, stage: str, message: str, **details):
        super().__init__(message)
        self.stage = stage
        self.details = details


def _environment(home: Path) -> dict:
    allowed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "LANG", "LC_ALL"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env.update(CODEX_HOME=str(home), HOME=str(home), USERPROFILE=str(home),
               AGENTARK_AUTO_LOAD_DOTENV="0", NO_PROXY="127.0.0.1,localhost",
               AGENTARK_LOCAL_PROVIDER_KEY=secrets.token_hex(24))
    for key in ("TEMP", "TMP", "TMPDIR", "APPDATA", "LOCALAPPDATA"):
        path = home / key.lower()
        path.mkdir()
        env[key] = str(path)
    return env


def _cli_info(config: Mapping, env: dict) -> dict:
    try:
        from openai_codex import CodexConfig, __version__
        from openai_codex.client import _resolve_codex_bin
    except ImportError:
        raise CodexProbeError("sdk", "Install a compatible openai-codex SDK in this Python environment.") from None
    source = ("codex_bin" if config.get("codex_bin") else
              "AGENTARK_CODEX_BIN" if os.environ.get("AGENTARK_CODEX_BIN") else "sdk")
    configured = config.get("codex_bin") or os.environ.get("AGENTARK_CODEX_BIN") or None
    info = {"sdk_version": __version__, "cli_source": source}
    # The live SDK may switch cwd before launching the app-server. A path
    # relative to the caller could refer to a different file in that workspace.
    if configured is not None and (not isinstance(configured, (str, os.PathLike))
                                   or not Path(configured).is_absolute()):
        raise CodexProbeError("cli", f"Set {source} to an absolute Codex executable path for preflight.", **info)
    try:
        path = Path(_resolve_codex_bin(CodexConfig(codex_bin=configured))).absolute()
        info["cli_path"] = str(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        info["cli_sha256"] = digest.hexdigest()
        version = subprocess.run([str(path), "--version"], cwd=env["CODEX_HOME"], env=env,
                                 check=True, timeout=10, capture_output=True, text=True).stdout.strip()
        if not re.fullmatch(r"codex-cli \d+\.\d+\.\d+[a-zA-Z0-9._+-]*", version):
            raise ValueError("unexpected --version")
        info["cli_version"] = version
        return info
    except (OSError, ValueError, subprocess.SubprocessError):
        raise CodexProbeError("cli", f"Cannot verify the Codex executable selected by {source}. "
                              "Set codex_bin or AGENTARK_CODEX_BIN to a working CLI.", **info) from None


def probe_codex(model_cfg: Mapping, *, require_shell: bool, required_imports: Sequence[str] = (),
                expected_python=None, base_executables: Sequence[str] = (), windows_sandbox=None,
                timeout_s: float = 90, work_root=None) -> dict:
    """Probe one resolved CodexAgent configuration, without contacting its model.

    expected_python asserts the identity of bare python. Only an approved
    python_environment's base_executables changes the workspace PATH.
    """
    if resolved_agent_name(model_cfg) != "codex":
        raise CodexProbeError("config", "The Codex probe requires a CodexAgent model.")
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise CodexProbeError("config", "Codex probe timeout_s must be finite and positive.")
    if not isinstance(required_imports, (tuple, list)) or any(
        type(name) is not str or not re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*", name, re.ASCII)
        for name in required_imports
    ):
        raise CodexProbeError("config", "required_imports must contain Python module names.")
    try:
        metadata = codex_action_metadata(model_cfg)
    except ValueError as exc:
        raise CodexProbeError("config", str(exc)) from None
    backend = metadata.get("codex_windows_sandbox")
    if windows_sandbox is not None and backend not in (None, windows_sandbox):
        raise CodexProbeError("config", "Conflicting Windows sandbox selections.")
    backend = backend if windows_sandbox is None else windows_sandbox
    if backend is not None and (os.name != "nt" or backend not in ("mxc", "elevated", "unelevated")):
        raise CodexProbeError("config", "Choose a supported Windows sandbox on Windows only.")
    if require_shell and os.name == "nt" and backend is None:
        raise CodexProbeError("sandbox", "Set codex_windows_sandbox explicitly for Windows shell evaluations "
                              "so the probe and evaluation use the same backend, e.g. mxc.")
    sandbox = str(model_cfg.get("sandbox", model_cfg.get("codex_sandbox")) or "read_only").strip().lower()
    context = str(model_cfg.get("codex_context_mode") or "lean").strip().lower()
    if (sandbox.replace("-", "_") != ("workspace_write" if require_shell else "read_only")
            or context not in ("lean", "default") or (require_shell and context != "default")
            or (require_shell and str(model_cfg.get("thread_mode") or "per_agent").strip().lower() != "per_agent")
            or model_cfg.get("cwd")):
        raise CodexProbeError("sandbox", "Use a resolved workspace_write/default profile for a workspace "
                              "or read_only for a shell-free probe, without an explicit cwd.")
    bases = [os.fspath(path) for path in base_executables]
    info = {"action_transport": metadata.get("codex_action_transport", "legacy"),
            "interaction_mode": metadata.get("codex_interaction_mode", "single_step"),
            "real_model_requests": 0}
    try:
        with TemporaryDirectory(prefix="agentark-codex-probe-", dir=work_root) as directory:
            root = Path(directory).resolve()
            home, workspace = root / "codex", root / "workspace"
            home.mkdir()
            workspace.mkdir()
            (root / ".agentark-preflight-root").touch()
            env = _environment(home)
            info.update(_cli_info(model_cfg, env))
            # Preserve the SDK's bundled launch path, including its runtime PATH additions.
            cli = None if info["cli_source"] == "sdk" else info["cli_path"]
            model = dict(provider="codex", model=_MODEL, codex_model_provider=_PROVIDER,
                         codex_bin=cli, codex_windows_sandbox=backend, sandbox=sandbox,
                         codex_context_mode=context, thread_mode=model_cfg.get("thread_mode"),
                         codex_disabled_mcp_servers=model_cfg.get("codex_disabled_mcp_servers"),
                         codex_action_transport=info["action_transport"],
                         codex_interaction_mode=info["interaction_mode"],
                         reasoning_effort=model_cfg.get("reasoning_effort", model_cfg.get("effort", "medium")),
                         timeout_s=timeout_s * .8)
            options = dict(model=model, shell=require_shell, imports=list(required_imports), bases=bases,
                           expected_python=os.path.abspath(expected_python or (bases[0] if bases else sys.executable)))
            # Support editable installs and an explicitly provisioned SDK overlay.
            env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
            worker = subprocess.run([sys.executable, "-B", "-c",
                                     "from agent_ark.ark_eval.preflight_codex import _run_worker; _run_worker()"],
                                    cwd=workspace, env=env, input=json.dumps(options), capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
            line = worker.stdout.splitlines()[-1] if worker.stdout else ""
            if worker.returncode or not line.startswith(_RECEIPT):
                raise CodexProbeError("worker", "The isolated Codex probe did not return a receipt.")
            result = json.loads(line[len(_RECEIPT):])
            if "error" in result:
                raise CodexProbeError(result["stage"], result["error"], **result["details"])
            return dict(info, status="passed", **result)
    except CodexProbeError as exc:
        exc.details.update(info)
        raise
    except subprocess.TimeoutExpired:
        raise CodexProbeError("timeout", "The isolated Codex app-server probe timed out.", **info) from None
    except (OSError, ValueError):
        raise CodexProbeError("worker", "Cannot prepare or clean up the isolated Codex probe.", **info) from None


def _events(index, call):
    """Emit the streamed Responses items consumed by the CLI."""
    if isinstance(call, str):
        item = {"type": "message", "id": f"msg_{index}", "role": "assistant", "status": "completed",
                "phase": "final_answer", "content": [{"type": "output_text", "text": call, "annotations": []}]}
        initial, delta = {"content": []}, {"type": "response.output_text.delta", "content_index": 0, "delta": call}
    else:
        name, arguments, namespace = call
        item = {"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": name,
                "arguments": json.dumps(arguments), "status": "completed"}
        if namespace:
            item["namespace"] = namespace
        initial = {"arguments": ""}
        delta = {"type": "response.function_call_arguments.delta", "delta": item["arguments"]}
    response = {"id": f"resp_{index}", "object": "response", "model": _MODEL}
    yield {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}}
    yield {"type": "response.output_item.added", "output_index": 0,
           "item": {**item, **initial, "status": "in_progress"}}
    yield {**delta, "output_index": 0, "item_id": item["id"]}
    yield {"type": "response.output_item.done", "output_index": 0, "item": item}
    yield {"type": "response.completed", "response": {**response, "status": "completed", "output": [item]}}


@contextmanager
def _provider(script):
    """Only the selected loopback route may consume the fixed response script."""
    token = os.environ["AGENTARK_LOCAL_PROVIDER_KEY"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/v1/responses" or self.headers.get("Authorization") != "Bearer " + token:
                self.send_error(403)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if request.get("model") != _MODEL or request.get("stream") is not True:
                    raise CodexProbeError("provider", "Expected a synthetic streaming request.")
                self.server.count += 1
                index = self.server.count
                if index > len(script):
                    raise CodexProbeError("provider", "Unexpected extra synthetic request.")
                call = script[index - 1](request, index)
            except Exception as exc:
                if self.server.error is None:
                    self.server.error = exc if isinstance(exc, CodexProbeError) else CodexProbeError(
                        "provider", "Unexpected response shape from the local Codex CLI.")
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for number, event in enumerate(_events(index, call)):
                data = json.dumps(dict(event, sequence_number=number))
                self.wfile.write(f"event: {event['type']}\ndata: {data}\n\n".encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.count, server.error = 0, None
        url = f"http://127.0.0.1:{server.server_port}"
        os.environ.update(HTTP_PROXY=url, HTTPS_PROXY=url, ALL_PROXY=url)
        home = Path(os.environ["CODEX_HOME"])
        with (home / "config.toml").open("x", encoding="utf-8") as stream:
            stream.write(f'''model = "{_MODEL}"
model_provider = "agentark_unused"
openai_base_url = "{url}/denied/v1"
chatgpt_base_url = "{url}/denied"
web_search = "disabled"
cli_auth_credentials_store = "file"
check_for_update_on_startup = false
project_doc_max_bytes = 0
project_root_markers = [".agentark-preflight-root"]
[analytics]
enabled = false
[features]
apps = false
plugins = false
tool_suggest = false
[model_providers.agentark_unused]
name = "Unused default"
base_url = "{url}/denied/v1"
wire_api = "responses"
requires_openai_auth = false
[model_providers.{_PROVIDER}]
name = "AgentArk loopback"
base_url = "{url}/v1"
env_key = "AGENTARK_LOCAL_PROVIDER_KEY"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
''')
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            if server.error is not None:
                raise server.error from None
        if server.count != len(script):
            raise CodexProbeError("provider", "Incomplete loopback tool exchange.")


def _functions(request):
    for entry in request["tools"]:
        if entry["type"] == "namespace":
            for tool in entry["tools"]:
                if tool["type"] == "function":
                    yield entry["name"], tool
        elif entry["type"] == "function":
            yield None, entry


def _output(request, index):
    results = [item["output"] for item in request["input"] if item.get("type") == "function_call_output"
               and item.get("call_id") == f"call_{index - 1}"]
    if len(results) != 1 or not results[0]:
        raise CodexProbeError("provider", "A synthetic tool callback did not return exactly one result.")
    return results[0] if isinstance(results[0], str) else json.dumps(results[0])


def _shell_call(request, command):
    for name in _SHELL_TOOLS:
        for ns, tool in _functions(request):
            if tool["name"] == name:
                props = tool["parameters"]["properties"]
                key = "cmd" if "cmd" in props else "command"
                value = command
                if props[key].get("type") == "array":
                    value = (["powershell.exe", "-NoProfile", "-Command", command] if os.name == "nt"
                             else ["/bin/sh", "-c", command])
                options = {"yield_time_ms": 30000, "timeout_ms": 30000}
                return name, {key: value, **{k: v for k, v in options.items() if k in props}}, ns
    raise CodexProbeError("shell", "The active Codex workspace did not expose a shell tool.")


def _shell_steps(options, receipt):
    nonce = secrets.token_hex(16)
    path = Path(f"agentark_{nonce}.txt")
    imports = options["imports"]
    # Values interpolated into the fixed command are hex or checked module
    # identifiers. No user-supplied path is ever part of the shell program.
    write = ("import sys,json,importlib,pathlib; "
             f"modules={imports!r}; "
             "versions={n:str(getattr(importlib.import_module(n),'__version__','unknown')) for n in modules}; "
             f"p=pathlib.Path('{path}'); p.write_text('{nonce}'); "
             "print('ARK_WRITE',json.dumps([sys.executable,sys.prefix,versions]))")
    read = f"import pathlib; print('ARK_READ',pathlib.Path('{path}').read_text())"

    def first(request, _):
        call = _shell_call(request, f'python -B -c "{write}"')
        receipt["tool"] = call[0]
        return call

    def second(request, index):
        output = _output(request, index)
        match = re.search(r"(?m)^ARK_WRITE (.+)$", output)
        if not match or not path.is_file() or path.read_text() != nonce:
            raise CodexProbeError("shell", "Workspace Python failed its imports or file write. "
                                  f"Check the sandbox, workspace PATH and modules {imports}.")
        python, prefix, versions = json.loads(match[1])
        receipt.update(python=python, prefix=prefix, imports=versions, write=True)
        expected = Path(options["expected_python"])
        # Never resolve the executable symlink: distinct venvs may link to
        # the same base Python. Allow python3 -> python in the same bin dir.
        if (Path(python).parent != expected.parent or not expected.is_file() or not expected.samefile(python)
                or (expected == Path(sys.executable) and Path(prefix) != Path(sys.prefix))):
            raise CodexProbeError("shell", "Workspace python resolved to a different interpreter.",
                                  python=python, expected_python=str(expected))
        return _shell_call(request, f'python -B -c "{read}"')

    def check(request, index):
        if f"ARK_READ {nonce}" not in _output(request, index):
            raise CodexProbeError("shell", "The second workspace Python process could not read the unique file.")
        receipt["read"] = True

    return first, second, check


def _script(options, shell):
    model = options["model"]
    native = model["codex_action_transport"] == "native"
    continuous = model["codex_interaction_mode"] == "continuous"
    steps = []
    if options["shell"]:
        write, read, check = _shell_steps(options, shell)
        steps.extend((write, read))

    def action(request, index, value):
        if value == 1:
            if options["shell"]:
                check(request, index)
            elif (model["codex_context_mode"] == "lean"
                  and any(tool["name"] in _SHELL_TOOLS for _, tool in _functions(request))):
                raise CodexProbeError("sandbox", "The shell-free thread exposed a shell tool.")
        elif "Synthetic observation 2" not in _output(request, index):
            raise CodexProbeError("native", "Missing continuous observation callback.")
        payload = _ACTION % value
        if not native:
            return f"<tool_call>{payload}</tool_call>"
        if not any(tool["name"] == "submit_action" for _, tool in _functions(request)):
            raise CodexProbeError("native", "The CLI did not expose submit_action. Select a dynamic-tools CLI.")
        args = {"format": "tool_call", "content": payload}
        if continuous:
            ids = re.findall(r"Current observation_id: (\d+)", json.dumps(request["input"]))
            if not ids:
                raise CodexProbeError("native", "Missing continuous observation ID.")
            args["observation_id"] = int(ids[-1])
        return "submit_action", args, None

    def finish(request, index):
        expected = "Synthetic terminal" if continuous else "environment has not executed"
        if expected not in _output(request, index):
            raise CodexProbeError("native", "The final action callback did not match the selected interaction mode.")
        return "Submitted."

    steps.append(lambda req, i: action(req, i, 1))
    if continuous:
        steps.append(lambda req, i: action(req, i, 2))
    if native:
        steps.append(finish)
    return steps


def _policy(started, workspace):
    sandbox = started.get("sandbox") or {}
    if started.get("modelProvider") != _PROVIDER or started.get("model") != _MODEL:
        raise CodexProbeError("provider", "Unexpected provider or model returned by thread/start.")
    if (started.get("approvalPolicy") != "never" or sandbox.get("networkAccess") is not False
            or sandbox.get("type") != ("workspaceWrite" if workspace else "readOnly")):
        raise CodexProbeError("sandbox", "thread/start did not confirm the requested restricted sandbox.")
    if workspace and (not started.get("cwd") or Path(started["cwd"]) != workspace
                      or sandbox.get("excludeSlashTmp") is not True
                      or sandbox.get("excludeTmpdirEnvVar") is not True
                      or not isinstance(sandbox.get("writableRoots"), list)
                      or any(Path(root) != workspace for root in sandbox["writableRoots"])):
        raise CodexProbeError("sandbox", "Unexpected writable roots or cwd in the Codex workspace.")
    return {"sandbox": sandbox["type"], "network_access": False, "approval_policy": "never"}


def _exchange(agent, options, receipt, port):
    from pydantic import BaseModel

    class Settings(BaseModel):
        config: dict

    native = agent.config.action_transport == "native"
    continuous = agent.config.interaction_mode == "continuous"
    if continuous:
        agent.enable_continuous_interaction()
    client = agent._ensure_codex()._client
    workspace = Path.cwd() if options["shell"] else None
    backend = options["model"]["codex_windows_sandbox"]
    if not native and not workspace and not backend:
        return  # The labels protocol only requires SDK/app-server startup.
    cwd = agent._resolve_cwd()
    cfg = client.request("config/read", {"includeLayers": False, "cwd": cwd}, response_model=Settings)
    provider = (cfg.config.get("model_providers") or {}).get(_PROVIDER, {})
    if provider.get("base_url") != f"http://127.0.0.1:{port}/v1" or provider.get("requires_openai_auth") is not False:
        raise CodexProbeError("provider", "The active provider must be the private, account-free loopback endpoint.")
    if backend:
        if (cfg.config.get("windows") or {}).get("sandbox") != backend:
            raise CodexProbeError("sandbox", "The app-server did not confirm the configured Windows sandbox.")
        receipt["windows_sandbox"] = backend
    if not native and not workspace:
        return

    # Both SDK adapters discard the policy in the thread/start result. Check
    # it on this private client before the first turn can reach a provider.
    original = client.thread_start
    policy_error = None

    def checked_start(params):
        nonlocal policy_error
        started = original(params)
        try:
            receipt.update(_policy(started.model_dump(mode="json", by_alias=True), workspace))
        except CodexProbeError as exc:
            policy_error = exc
            raise
        return started

    client.thread_start = checked_start
    events = []

    def observation(text):
        return {1: {"messages": [{"role": "user", "content": text}]}}

    try:
        for step in range(1, 3 if continuous else 2):
            actions, trace = agent.forward_with_trace(observation(f"Synthetic observation {step}"))
            if actions[1]["action"] != f"<tool_call>{_ACTION % step}</tool_call>":
                raise CodexProbeError("action", "The synthetic action did not reach the evaluator intact.")
            events.extend(trace[1].get("agent_events", ()))
        if continuous:
            terminal = agent.finish_continuous_interaction(observation("Synthetic terminal"),
                                                           terminal_reason="rollout_complete")
            events.extend(terminal[1]["agent_events"])
    finally:
        client.thread_start = original
        if policy_error:
            raise policy_error from None
    if "sandbox" not in receipt:
        raise CodexProbeError("sandbox", "The SDK did not report its effective thread policy.")
    if workspace:
        commands = [event for event in events if event["kind"] == "codex_command"]
        if len(commands) != 2 or any(e["status"] != "completed" or e["exit_code"] != 0 for e in commands):
            raise CodexProbeError("shell", "The SDK did not confirm two successful shell command exits.")
        receipt["shell"]["exit_codes"] = [0, 0]
    if native:
        accepted = [e for e in events if e["kind"] == "codex_native_submission" and e["status"] == "accepted"]
        if (len(accepted) != (2 if continuous else 1) or len({e["turn_id"] for e in accepted}) != 1
                or len({e["thread_id"] for e in accepted}) != 1 or (continuous and not any(
                    e["kind"] == "codex_continuous_turn" and e["status"] == "completed" for e in events))):
            raise CodexProbeError("native", "Missing native decision or completed-turn evidence.")
        receipt["native"] = {"accepted": len(accepted), "completed_turns": 1}


def _worker(options):
    from .fast_policy import build_application_choices
    from .run_api_agent import build_model_runtimes

    receipt = {"native": None, "shell": {} if options["shell"] else None,
               "context_mode": options["model"]["codex_context_mode"]}
    runtime, = build_model_runtimes([options["model"]])
    agent = runtime["agent"]
    script = _script(options, receipt["shell"]) if options["shell"] or agent.config.action_transport == "native" else []
    receipt["check"] = "synthetic_turn" if script else "app_server_startup"
    context = nullcontext()
    if options["shell"]:
        choices = build_application_choices({"version": 2, "input_mode": "vision_only", "scope_id": "probe",
            "scope_revision": 1, "ready": True, "cameras": [0], "actions": ["Tap"], "fields": {}, "values": {}}, None)
        agent.enable_application_choices(choices)
        context = agent.application_workspace(Path.cwd(), base_executables=options["bases"])
    with _provider(script) as server:
        try:
            with context:
                _exchange(agent, options, receipt, server.server_port)
        except CodexProbeError:
            raise
        except Exception as exc:
            stage = "shell" if options["shell"] and 0 < server.count <= 2 else "app_server"
            raise CodexProbeError(stage, f"Codex {stage} exchange failed ({type(exc).__name__}). "
                                  "Verify CLI/SDK compatibility, reasoning effort and sandbox backend.",
                                  loopback_requests=server.count) from None
        finally:
            agent.close()
        receipt["loopback_requests"] = server.count
    return receipt


def _run_worker():
    """Private subprocess entry point. Never use a developer's Codex home."""
    workspace = Path.cwd()
    if (workspace.name != "workspace" or not workspace.parent.name.startswith("agentark-codex-probe-")
            or Path(os.environ["CODEX_HOME"]) != workspace.parent / "codex"
            or os.environ.get("AGENTARK_AUTO_LOAD_DOTENV") != "0"):
        raise RuntimeError("Expected an isolated preflight workspace.")
    try:
        result = _worker(json.load(sys.stdin))
    except CodexProbeError as error:
        result = {"stage": error.stage, "error": str(error), "details": error.details}
    except Exception as error:
        result = {"stage": "worker", "error": f"Codex probe setup failed ({type(error).__name__}).", "details": {}}
    print(_RECEIPT + json.dumps(result))
