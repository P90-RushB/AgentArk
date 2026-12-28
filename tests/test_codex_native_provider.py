"""Opt-in real Codex CLI integration using only a synthetic, local model.

Set AGENTARK_TEST_CODEX_NATIVE=1 and, if necessary, AGENTARK_CODEX_BIN. No
account session, real API key, network model, or model inference is involved.
"""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


TOKEN = "agentark-synthetic-test-token"
PROVIDER = "agentark_mock"
MODEL = "agentark-synthetic-model"
SUBMIT_ARGS = {"format": "tool_call", "content": '{"name":"Tap","arguments":{"value":2}}'}
RULE = {"action": {"name": "Tap", "arguments": {"value": 3}},
        "source": "def on_sample(sample, state):\n    return 'trigger'", "camera_ids": [0]}


def _response_items(sequence, call=None):
    if call is None:
        return [{"type": "message", "id": f"msg_{sequence}", "role": "assistant",
                 "status": "completed", "phase": "final_answer", "content": [
                     {"type": "output_text", "text": "Submitted.", "annotations": []}]}]
    name, arguments = call
    return [{"type": "function_call", "id": f"fc_{sequence}", "call_id": f"call_{sequence}",
             "name": name, "arguments": json.dumps(arguments), "status": "completed"}]


def _response_events(sequence, call):
    items = _response_items(sequence, call)
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
             "input_tokens_details": {"cached_tokens": 0},
             "output_tokens_details": {"reasoning_tokens": 0}}
    response = {"id": f"resp_{sequence}", "object": "response", "model": MODEL,
                "status": "completed", "output": items, "usage": usage}
    events = [{"type": "response.created", "response": {
        **response, "status": "in_progress", "output": [], "usage": None}}]
    for index, item in enumerate(items):
        started = {**item, "status": "in_progress"}
        if item["type"] == "function_call":
            started["arguments"] = ""
        else:
            started["content"] = []
        events.append({"type": "response.output_item.added", "output_index": index, "item": started})
        if item["type"] == "function_call":
            events.append({"type": "response.function_call_arguments.delta", "output_index": index,
                           "item_id": item["id"], "delta": item["arguments"]})
            events.append({"type": "response.function_call_arguments.done", "output_index": index,
                           "item_id": item["id"], "arguments": item["arguments"]})
        else:
            events.append({"type": "response.output_text.delta", "output_index": index,
                           "content_index": 0, "item_id": item["id"], "delta": "Submitted."})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": "response.completed", "response": response})
    return [{**item, "sequence_number": index} for index, item in enumerate(events)]


class MockResponsesProvider:
    """In-process SSE server. Its synthetic calls are the entire model script."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.errors = []
        self.lock = threading.Lock()
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_error(404)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fixture.lock:
                    fixture.requests.append((self.path, request))
                    sequence = len(fixture.requests)
                    if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                        fixture.errors.append("Unexpected authentication")
                    if self.path != "/selected/v1/responses":
                        fixture.errors.append("Unexpected Responses endpoint")
                    if sequence > len(fixture.script):
                        fixture.errors.append("Unexpected extra model request")
                    failed = bool(fixture.errors)
                if failed:
                    self.send_error(400, "Synthetic provider contract mismatch")
                    return
                call = fixture.script[sequence - 1]
                if callable(call):
                    try:
                        call = call(request)
                    except Exception as exc:
                        with fixture.lock:
                            fixture.errors.append(f"Synthetic call could not resolve observation: {type(exc).__name__}")
                        self.send_error(400, "Synthetic provider script failed")
                        return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for event in _response_events(sequence, call):
                    data = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    self.wfile.write(data.encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def check(self):
        assert not self.errors
        assert len(self.requests) == len(self.script)
        assert all(request["model"] == MODEL for _, request in self.requests)
        assert all(request["stream"] for _, request in self.requests)


@pytest.fixture
def native_cli():
    if os.environ.get("AGENTARK_TEST_CODEX_NATIVE") != "1":
        pytest.skip("Set AGENTARK_TEST_CODEX_NATIVE=1 to exercise the real local CLI")
    cli = os.environ.get("AGENTARK_CODEX_BIN") or shutil.which("codex")
    if not cli or not os.path.isfile(cli):
        pytest.skip("Codex executable unavailable")
    version = subprocess.run([cli, "--version"], check=True, capture_output=True,
                             text=True, timeout=15).stdout.strip()
    parsed = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
    if not parsed or tuple(map(int, parsed.groups())) < (0, 179, 0):
        pytest.skip("This integration requires a Codex CLI supporting dynamic tools")
    return cli, version


def _config(home, provider):
    home.mkdir()
    # Both the default and requested providers are loopback. An incorrect
    # provider selection is detected without ever routing to a paid service.
    (home / "config.toml").write_text(f'''model_provider = "agentark_default_mock"
model = "{MODEL}"
model_reasoning_effort = "medium"
openai_base_url = "{provider.url}/openai-fallback/v1"
chatgpt_base_url = "{provider.url}/chatgpt-fallback"
web_search = "disabled"
cli_auth_credentials_store = "file"
[analytics]
enabled = false
[features]
apps = false
plugins = false
tool_suggest = false
shell_tool = false
unified_exec = false
[model_providers.agentark_default_mock]
name = "Synthetic default provider"
base_url = "{provider.url}/default/v1"
env_key = "AGENTARK_TEST_PROVIDER_KEY"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
[model_providers.{PROVIDER}]
name = "Synthetic selected provider"
base_url = "{provider.url}/selected/v1"
env_key = "AGENTARK_TEST_PROVIDER_KEY"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
''', encoding="utf-8")


def _test_env(home):
    # Allow only OS/runtime startup variables. All account/API credentials are
    # excluded from the child process environment, including inherited proxies.
    needed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
              "SYSTEMDRIVE", "PROGRAMFILES", "PROGRAMFILES(X86)", "LANG", "LC_ALL", "PROGRAMDATA"}
    env = {key: os.environ[key] for key in os.environ if key.upper() in needed}
    env.update(CODEX_HOME=str(home), HOME=str(home), USERPROFILE=str(home),
               AGENTARK_TEST_PROVIDER_KEY=TOKEN, NO_PROXY="127.0.0.1,localhost")
    if os.name == "nt":
        for name in ("APPDATA", "LOCALAPPDATA"):
            location = home / name.lower()
            location.mkdir(exist_ok=True)
            env[name] = str(location)
    return env


@contextlib.contextmanager
def _raw_cli(cli, home, cwd):
    with subprocess.Popen([cli, "app-server", "--listen", "stdio://"], cwd=cwd,
                          env=_test_env(home), text=True, encoding="utf-8", bufsize=1,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        messages = queue.Queue()

        def receive():
            for line in process.stdout:
                messages.put(json.loads(line))
            messages.put(None)

        threading.Thread(target=receive, daemon=True).start()

        def send(message):
            process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            process.stdin.flush()

        def next_message():
            try:
                message = messages.get(timeout=30)
            except queue.Empty:
                pytest.fail("Synthetic CLI did not send a protocol message")
            assert message is not None, "Synthetic CLI closed its stdout"
            return message

        try:
            yield send, next_message
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def _rpc(send, receive, request_id, method, params):
    send({"id": request_id, "method": method, "params": params})
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        message = receive()
        if message.get("id") == request_id and "method" not in message:
            assert "error" not in message, message.get("error")
            return message["result"]
    pytest.fail(f"No {method} response")


def _function_output(request, call_id):
    return next(item for item in request["input"]
                if item.get("type") == "function_call_output" and item["call_id"] == call_id)


def test_real_cli_custom_provider_native_function_roundtrip(native_cli, tmp_path):
    cli, version = native_cli
    with MockResponsesProvider([("submit_action", SUBMIT_ARGS), None]) as provider:
        home, cwd = tmp_path / "codex", tmp_path / "cwd"
        cwd.mkdir()
        _config(home, provider)
        with _raw_cli(cli, home, cwd) as (send, receive):
            _rpc(send, receive, 1, "initialize", {
                "clientInfo": {"name": "agentark_mock_test", "version": "1"},
                "capabilities": {"experimentalApi": True}})
            send({"method": "initialized"})
            started = _rpc(send, receive, 2, "thread/start", {
                "model": MODEL, "modelProvider": PROVIDER, "cwd": str(cwd),
                "approvalPolicy": "never", "sandbox": "read-only", "ephemeral": True,
                "dynamicTools": [{"type": "function", "name": "submit_action",
                                  "description": "Return a synthetic action", "inputSchema": {
                                      "type": "object", "properties": {
                                          "format": {"type": "string"}, "content": {"type": "string"}},
                                      "required": ["format", "content"]}}]})
            thread_id = started["thread"]["id"]
            _rpc(send, receive, 3, "turn/start", {"threadId": thread_id, "input": [
                {"type": "text", "text": "Synthetic observation", "text_elements": []}]})
            calls = []
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                event = receive()
                if event.get("method") == "item/tool/call":
                    params = event["params"]
                    calls.append(params["tool"])
                    assert params["threadId"] == thread_id
                    assert params["arguments"] == SUBMIT_ARGS
                    send({"id": event["id"], "result": {"success": True, "contentItems": [
                        {"type": "inputText", "text": "Synthetic callback receipt"}]}})
                elif event.get("method") == "turn/completed":
                    assert event["params"]["turn"]["status"] == "completed"
                    break
            else:
                pytest.fail("Synthetic tool turn did not complete")
            assert calls == ["submit_action"]

        provider.check()
        first, second = [request for _, request in provider.requests]
        tool = next(tool for tool in first["tools"] if tool.get("name") == "submit_action")
        assert tool["type"] == "function" and "content" in tool["parameters"]["properties"]
        assert "Synthetic callback receipt" in json.dumps(_function_output(second, "call_1"))
        print(f"{version}: custom provider, 2 SSE requests, 1 function callback and output")


def _agent_worker(cli):
    """Exercise the actual evaluation adapter in an account-free subprocess."""
    from agent_ark.agent.simple_agent.encoding import encode_png
    from agent_ark.ark_eval.fast_policy import build_application_choices
    from agent_ark.ark_eval.run_api_agent import build_model_runtimes

    runtime, = build_model_runtimes([{
        "name": "synthetic-model", "model": MODEL, "provider": "codex", "codex_bin": cli,
        "codex_model_provider": PROVIDER,
        "codex_interaction_mode": "single_step",
        "thread_mode": "per_agent", "sandbox": "read_only", "timeout_s": 30,
        "reasoning_effort": "medium"}])
    agent = runtime["agent"]
    assert agent.config.action_transport == "native"
    manifest = {"version": 2, "input_mode": "vision_only", "scope_id": "synthetic", "scope_revision": 1,
                "ready": True, "cameras": [0], "fields": {}, "actions": ["Tap"], "values": {}}
    agent.enable_application_choices(build_application_choices(manifest, None))
    png = encode_png(b"\x01\x02\x03" * 4, 2, 2)
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    obs = {1: {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Synthetic first visual observation"},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
        "decision_context": "Current synthetic visual capability"}}
    try:
        first, first_trace = agent.forward_with_trace(obs)
        assert first[1]["action"] == '<tool_call>{"name":"Tap","arguments":{"value":2}}</tool_call>'
        next_obs = {1: {"messages": [{"role": "user", "content": "Synthetic second observation"}],
                        "decision_context": "Current synthetic visual capability"}}
        second, second_trace = agent.forward_with_trace(next_obs)
        action = second[1]["action"]
        assert action.startswith("<tool_call>") and action.endswith("</tool_call>")
        assert json.loads(action.removeprefix("<tool_call>").removesuffix("</tool_call>")) == RULE["action"]
        selected = second[1]["action_selection"]
        assert selected["name"] == "run_fast_policy"
        assert all(selected["arguments"][key] == value for key, value in RULE.items())
        events = [event for trace in (first_trace, second_trace) for event in trace[1]["agent_events"]
                  if event["kind"] == "codex_native_submission"]
        assert [event["status"] for event in events] == ["rejected", "accepted", "accepted"]
        assert len({event["thread_id"] for event in events}) == 1
        assert len({event["turn_id"] for event in events}) == 3
        assert all(request["request_transport"]["model_provider"] == PROVIDER
                   for trace in (first_trace, second_trace) for request in trace[1]["model_requests"])
        assert TOKEN not in json.dumps([first_trace, second_trace])
    finally:
        agent.close()


def test_agentark_native_tools_custom_provider_same_thread(native_cli, tmp_path):
    cli, version = native_cli
    if importlib.util.find_spec("openai_codex") is None:
        pytest.skip("Optional openai-codex SDK unavailable")
    from openai_codex import __version__ as sdk_version

    parsed = re.match(r"(\d+)\.(\d+)\.(\d+)", sdk_version)
    if not parsed or tuple(map(int, parsed.groups())) < (0, 163, 0):
        pytest.skip("This integration requires openai-codex 0.163.0 or later")
    script = [("submit_action", {**SUBMIT_ARGS, "content": "not JSON"}), None,
              ("submit_action", SUBMIT_ARGS), None, ("run_fast_policy", RULE), None]
    with MockResponsesProvider(script) as provider:
        home, cwd = tmp_path / "codex", tmp_path / "cwd"
        cwd.mkdir()
        _config(home, provider)
        env = _test_env(home)
        # Include the current SDK/package search paths explicitly so the opted-in
        # test works for editable AgentArk and an externally provided SDK overlay.
        env["PYTHONPATH"] = os.pathsep.join(path or os.getcwd() for path in sys.path)
        child = subprocess.run([sys.executable, __file__, cli], env=env,
                               cwd=cwd, capture_output=True, text=True, timeout=90)
        assert child.returncode == 0, child.stderr
        provider.check()
        requests = [request for _, request in provider.requests]
        first_tools = {tool["name"]: tool for tool in requests[0]["tools"] if tool.get("type") == "function"}
        assert {"submit_action", "run_fast_policy"} <= first_tools.keys()
        assert set(first_tools["submit_action"]["parameters"]["properties"]) == {"format", "content"}
        assert {"action", "source", "camera_ids"} <= first_tools["run_fast_policy"]["parameters"]["properties"].keys()
        assert any(part.get("type") == "input_image" and part.get("image_url", "").startswith("data:image/")
                   for message in requests[0]["input"] for part in message.get("content", [])
                   if isinstance(part, dict))
        rejected = _function_output(requests[1], "call_1")
        accepted = _function_output(requests[3], "call_3")
        assert rejected["output"] != accepted["output"]
        assert "environment has not executed" in json.dumps(accepted)
        assert "environment has not executed" not in json.dumps(rejected)
        assert _function_output(requests[4], "call_1") == rejected
        assert _function_output(requests[4], "call_3") == accepted
        assert _function_output(requests[5], "call_5")["output"]
        print(f"{version}: 6 SSE requests, 3 native callbacks, correction, image, 2 decisions")


def _current_observation_id(request):
    observed = re.findall(r"Current observation_id: (\d+)", json.dumps(request["input"]))
    assert observed, "The current step must announce its exact observation identity"
    return int(observed[-1])


def _continuous_worker(cli):
    from agent_ark.agent.simple_agent.encoding import encode_png
    from agent_ark.ark_eval.fast_policy import build_application_choices
    from agent_ark.ark_eval.run_api_agent import build_model_runtimes

    runtime, = build_model_runtimes([{
        "name": "synthetic-model", "model": MODEL, "provider": "codex", "codex_bin": cli,
        "codex_model_provider": PROVIDER, "thread_mode": "per_agent", "sandbox": "read_only",
        "timeout_s": 30, "reasoning_effort": "medium"}])
    agent = runtime["agent"]
    assert runtime["codex_action_transport_version"] == 2
    assert agent.config.interaction_mode == "continuous"
    manifest = {"version": 2, "input_mode": "vision_only", "scope_id": "synthetic", "scope_revision": 1,
                "ready": True, "cameras": [0], "fields": {}, "actions": ["Tap"], "values": {}}
    agent.enable_application_choices(build_application_choices(manifest, None))
    agent.enable_continuous_interaction()
    png = encode_png(b"\x01\x02\x03" * 4, 2, 2)
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    obs = {1: {"messages": [{"role": "user", "content": "Synthetic first observation"}],
               "decision_context": "Current synthetic visual capability"}}
    next_obs = {1: {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Synthetic second observation"},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
        "decision_context": "Current synthetic visual capability"}}
    terminal_obs = {1: {"messages": [{"role": "user", "content": "Synthetic terminal observation"}]}}
    try:
        first, first_trace = agent.forward_with_trace(obs)
        assert first[1]["action"] == '<tool_call>{"name":"Tap","arguments":{"value":2}}</tool_call>'
        second, second_trace = agent.forward_with_trace(next_obs)
        assert second[1]["action_selection"]["name"] == "run_fast_policy"
        assert second[1]["action_selection"]["arguments"]["action"] == RULE["action"]
        terminal_trace = agent.finish_continuous_interaction(terminal_obs, terminal_reason="rollout_complete", reward=1)
        for trace in first_trace, second_trace, terminal_trace:
            assert trace[1]["model_requests"][0]["request_transport"]["codex_action_transport_version"] == 2
        decisions = [event for trace in (first_trace, second_trace) for event in trace[1]["agent_events"]
                     if event.get("kind") == "codex_native_submission"]
        assert [event["status"] for event in decisions] == ["accepted", "accepted"]
        assert len({event["turn_id"] for event in decisions}) == 1
        assert len({event["thread_id"] for event in decisions}) == 1
        assert len({event["observation_id"] for event in decisions}) == 2
        events = terminal_trace[1]["agent_events"]
        assert any(event.get("kind") == "codex_continuous_turn" and event.get("status") == "completed"
                   for event in events)
        assert TOKEN not in json.dumps([first_trace, second_trace, terminal_trace])
    finally:
        agent.close()


def test_continuous_agent_custom_provider_delivers_observations_within_one_turn(native_cli, tmp_path):
    cli, version = native_cli
    if importlib.util.find_spec("openai_codex") is None:
        pytest.skip("Optional openai-codex SDK unavailable")

    def first(request):
        return "submit_action", {**SUBMIT_ARGS, "observation_id": _current_observation_id(request)}

    def second(request):
        return "run_fast_policy", {**RULE, "observation_id": _current_observation_id(request)}

    # Only one provider request per decision, plus the final turn completion.
    with MockResponsesProvider([first, second, None]) as provider:
        home, cwd = tmp_path / "codex", tmp_path / "cwd"
        cwd.mkdir()
        _config(home, provider)
        env = _test_env(home)
        env["PYTHONPATH"] = os.pathsep.join(path or os.getcwd() for path in sys.path)
        child = subprocess.run([sys.executable, __file__, cli, "continuous"], env=env,
                               cwd=cwd, capture_output=True, text=True, timeout=90)
        assert child.returncode == 0, f"{child.stderr}\nSynthetic provider errors: {provider.errors}"
        provider.check()
        first_req, second_req, terminal_req = [request for _, request in provider.requests]
        tools = {tool["name"]: tool for tool in first_req["tools"] if tool.get("type") == "function"}
        assert "observation_id" in tools["submit_action"]["parameters"]["required"]
        assert "observation_id" in tools["run_fast_policy"]["parameters"]["required"]
        assert _current_observation_id(first_req) != _current_observation_id(second_req)
        second_output = _function_output(second_req, "call_1")
        assert "Synthetic second observation" in json.dumps(second_output)
        assert any(part.get("type") == "input_image" and part.get("image_url", "").startswith("data:image/")
                   for part in second_output["output"])
        terminal_output = _function_output(terminal_req, "call_2")
        assert "Synthetic terminal observation" in json.dumps(terminal_output)
        assert "Environment rollout ended" in json.dumps(terminal_output)
        print(f"{version}: 3 SSE requests, 2 continuous native callbacks, 1 completed turn")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "continuous":
        _continuous_worker(sys.argv[1])
    else:
        _agent_worker(*sys.argv[1:])
