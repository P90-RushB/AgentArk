"""Native Responses HTTP and WebSocket tests. All network traffic is loopback only."""
from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from agent_ark.agent.simple_agent import Message, ModelCompletion, ModelRequest, ModelResponseError, SimpleAgent, TextPart, ToolSpec
from agent_ark.agent.simple_agent.cache import compact_json
from agent_ark.agent.simple_agent.encoding import image_from_pixels
from agent_ark.agent.simple_agent.responses_model import ResponsesModel


API = "responses_websocket"
MODEL = "gpt-6.3-astra"
IMAGE = image_from_pixels(b"\x01\x02\x03", 1, 1)
URL = "data:image/png;base64," + base64.b64encode(IMAGE.data).decode()
OPAQUE = "opaque-state+/="
KEY = "synthetic-loopback-key"


def agent(api=API, *, options=None, **kwargs):
    return SimpleAgent(**{"provider": "openai", "model": MODEL, "temperature": None, "api_key": KEY,
                          "reasoning_effort": "max", "max_completion_tokens": 128, "timeout_s": 10,
                          **kwargs}, simple_agent_config={"api": api, **(options or {})})


def obs(text="state", *, seat=0, context="", image=False):
    parts = [{"type": "text", "text": text}]
    if image:
        parts.append({"type": "image_url", "image_url": {"url": URL}})
    return {seat: {"messages": [{"role": "user", "content": parts}], "decision_context": context}}


def function(n, name="submit_action"):
    args = {"format": "raw", "content": "go"} if name == "submit_action" else {}
    return {"type": "function_call", "name": name, "id": f"f{n}", "call_id": f"opaque-call-{n}+/=",
            "arguments": json.dumps(args), "status": "completed"}


def reply(n, *calls, text="go", status="completed"):
    return {"id": f"resp_{n}", "object": "response", "model": MODEL, "created_at": 1, "store": False,
            "status": status, "output": [
                {"type": "reasoning", "id": f"r{n}", "summary": [], "encrypted_content": OPAQUE + str(n)},
                {"type": "message", "id": f"m{n}", "role": "assistant", "status": "completed",
                 "phase": "commentary" if calls else "final_answer",
                 "content": [{"type": "output_text", "text": text, "annotations": []}]},
                *calls],
            "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25,
                      "input_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 3}}}


def terminal(response):
    return {"type": "response." + response["status"], "response": response}


def tool_setup(executed):
    def setup(registry):
        def inspect(args, session):
            executed.append(args)
            return TextPart("visible result"), IMAGE
        registry.register(ToolSpec("inspect", "Inspect pixels.",
                                   '{"type":"object","properties":{},"additionalProperties":false}'), inspect)
    return setup


class Socket:
    def __init__(self, events):
        self.events = iter(events)
        self.sent = []
        self.closed = False

    async def send_raw(self, data):
        assert not self.closed and isinstance(data, str)
        self.sent.append(json.loads(data))

    async def recv_bytes(self):
        item = next(self.events)
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, bytes) else compact_json(item)

    async def close(self):
        self.closed = True


def connect(monkeypatch, *sockets):
    connections = iter(sockets)

    async def open_socket(self):
        return next(connections)
    monkeypatch.setattr(ResponsesModel, "_connect", open_socket)


@pytest.mark.parametrize("api", ["responses", API])
def test_real_sdk_loopback_full_and_incremental_with_tools_images_and_stale_id(monkeypatch, api):
    """Reconstruct all logical messages from the actual native SDK wire requests."""
    web = pytest.importorskip("aiohttp.web")
    openai = pytest.importorskip("openai")
    if api == API:
        pytest.importorskip("websockets.asyncio.client")
        if not hasattr(openai.resources.responses.AsyncResponses, "connect"):
            pytest.skip("requires agent-ark[responses]")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "project-synthetic")
    monkeypatch.setenv("OPENAI_ORG_ID", "organization-synthetic")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    packets, headers, executed, open_timeouts = [], [], [], []
    if api == API:
        from websockets.asyncio import client
        original_connect = client.connect

        def measured_connect(*args, **kwargs):
            open_timeouts.append(kwargs["open_timeout"])
            return original_connect(*args, **kwargs)

        monkeypatch.setattr(client, "connect", measured_connect)
    replies = [reply(1, function(1, "inspect")), reply(2, function(2)), reply(3, function(3)), reply(3, function(3))]

    async def handler(request):
        headers.append(request.headers)
        if request.method == "POST":
            packets.append(await request.json())
            return web.json_response(replies[len(packets)-1])
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for frame in ws:
            packets.append(frame.json())
            payload = replies[len(packets)-1]
            if len(packets) < 4:
                await ws.send_json({"type": "response.created", "response": {"id": payload["id"]}})
                await ws.send_json({"type": "response.output_text.delta", "delta": "do not dispatch"})
            await ws.send_json(terminal(payload))
        return ws

    async def run():
        app = web.Application()
        app.router.add_route("*", "/v1/responses", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
        player = agent(api, base_url=url, tool_setup=tool_setup(executed), timeout_s=27)
        try:
            actions, trace = await asyncio.to_thread(player.forward_with_trace, obs(image=True))
            assert actions[0]["action"] == "go" and executed == [{}]
            _, trace2 = await asyncio.to_thread(player.forward_with_trace, obs("next"))
            records = trace[0]["model_requests"] + trace2[0]["model_requests"]
            assert len(packets) == len(records) == 3
            assert len(headers) == (1 if api == API else 3)
            for h in headers:
                assert h["Authorization"] == f"Bearer {KEY}"
                assert h["OpenAI-Project"] == "project-synthetic"
                assert h["OpenAI-Organization"] == "organization-synthetic"
            full = []
            for n, (packet, record) in enumerate(zip(packets, records)):
                assert packet["store"] is False and packet["include"] == ["reasoning.encrypted_content"]
                assert packet["model"] == MODEL and packet["reasoning"] == {"effort": "max"}
                assert packet["max_output_tokens"] == 128 and "temperature" not in packet
                assert all(t["strict"] is False for t in packet["tools"])
                assert packet["tool_choice"] == "required"
                if api == API:
                    assert packet["type"] == "response.create" and "stream" not in packet
                    sent, = record["request_transport"]["attempts"]
                    assert sent["mode"] == ("full" if not n else "delta")
                    assert sent["event_bytes"] == len(compact_json(packet))
                    assert sent["input_bytes"] == len(compact_json(packet["input"]))
                    if n:
                        assert packet["previous_response_id"] == replies[n-1]["id"]
                        assert sent["input_bytes"] < record["request_transport"]["logical_input_bytes"]
                        assert OPAQUE not in json.dumps(packet)
                if not n or api == "responses":
                    assert "previous_response_id" not in packet
                    assert packet["input"][:len(full)] == full
                    full = packet["input"]
                else:
                    full.extend(packet["input"])
                assert full == record["request_messages"]
                full = full + replies[n]["output"]
            assert trace[0]["agent_usage"]["cache"]["action"]["cached_tokens"] == 16
            assert trace[0]["agent_usage"]["cache"]["action"]["cache_write_tokens"] == 6
            assert KEY not in json.dumps(records)
            assert URL in json.dumps(packets[1]) and "Synthetic adapter acknowledgement" in json.dumps(packets[2])
            if api == API:
                assert open_timeouts == [27]
                cursor = player._states[0].model.backend._cursor
                assert all(len(digest) == 32 and type(size) is int for digest, size in cursor.prefix)
                assert URL not in repr(cursor)
                with pytest.raises(ModelResponseError, match="Repeated"):
                    await asyncio.to_thread(player.forward, obs("stale previous terminal"))
                assert len(packets) == 4 and executed == [{}]
                assert player._states[0].model.backend._cursor is None
        finally:
            await asyncio.to_thread(player.close)
            await runner.cleanup()
    asyncio.run(run())


def test_cancellation_after_send_clears_socket_and_no_duplicate_attempt(monkeypatch):
    ws = Socket([terminal(reply(1))])
    entered = asyncio.Event()

    async def block():
        entered.set()
        await asyncio.Future()

    async def run():
        owner = agent(max_retries=2)
        model = ResponsesModel(owner, websocket=True)
        connect(monkeypatch, ws)
        request = ModelRequest((Message.text("user", "state"),))
        try:
            await model.complete(request)
            assert model._cursor is not None
            ws.recv_bytes = block
            task = asyncio.create_task(model.complete(request))
            await asyncio.wait_for(entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert ws.closed and len(ws.sent) == 2 and model._cursor is None and model._socket is None
        finally:
            await model.close()
            owner.close()
    asyncio.run(run())


def test_injected_backend_is_neither_replaced_nor_closed():
    async def complete(request):
        return ModelCompletion("go")

    async def close():
        pytest.fail("caller owns backend")

    injected = SimpleNamespace(complete=complete, close=close)
    player = agent(model_backend=injected)
    try:
        assert player.forward(obs()) == {0: "go"}
        assert player._states[0].model.backend is injected
        player.reset()
        assert player.forward(obs()) == {0: "go"}
    finally:
        player.close()


def test_closed_while_idle_sends_full_on_new_socket_and_second_rejection_aborts(monkeypatch):
    old = Socket([terminal(reply(1))])
    rejection = {"type": "error", "error": {"code": "websocket_connection_limit_reached"}}
    fresh = Socket([terminal(reply(2)), rejection])
    final = Socket([rejection])
    connect(monkeypatch, old, fresh, final)
    player = agent()
    try:
        player.forward(obs())
        old._connection = SimpleNamespace(close_code=1000)
        _, trace = player.forward_with_trace(obs("reopened"))
        assert old.closed and "previous_response_id" not in fresh.sent[0]
        assert fresh.sent[0]["input"] == trace[0]["model_requests"][0]["request_messages"]
        assert trace[0]["model_requests"][0]["request_transport"]["attempts"][0]["reason"] == "closed"
        with pytest.raises(ModelResponseError, match="restart failed"):
            player.forward(obs("fail on reconnect"))
        assert fresh.closed and final.closed
        assert len(fresh.sent) == 2 and len(final.sent) == 1 and "previous_response_id" not in final.sent[0]
    finally:
        player.close()


def test_program_rejection_and_connection_miss_never_repeat_host_work(monkeypatch):
    executed = []
    old = Socket([terminal(reply(1, function(1, "inspect"), function(2))),
                  terminal(reply(2, function(3, "inspect"))),
                  {"type": "error", "error": {"code": "previous_response_not_found"}}])
    fresh = Socket([terminal(reply(3, function(4)))])
    connect(monkeypatch, old, fresh)
    player = agent(tool_setup=tool_setup(executed))
    try:
        actions, trace = player.forward_with_trace(obs())
        assert actions[0]["action"] == "go" and executed == [{}]
        rejected, host, final = trace[0]["model_requests"]
        assert rejected["status"] == "rejected" and host["status"] == "completed"
        assert all(json.loads(item["output"])["executed"] is False for item in old.sent[1]["input"][:2])
        assert old.sent[2]["input"][0]["type"] == "function_call_output" and old.closed
        assert "previous_response_id" not in fresh.sent[0] and fresh.sent[0]["input"] == final["request_messages"]
        assert [a["mode"] for a in final["request_transport"]["attempts"]] == ["delta", "full"]
        assert trace[0]["usage"]["total_tokens"] == 75
    finally:
        player.close()
    assert fresh.closed


@pytest.mark.parametrize("event", [
    {"type": "error", "code": "previous_response_not_found"},
    {"type": "error", "error": {"code": "websocket_connection_limit_reached"}},
    {"type": "response.in_progress", "response": {"id": "another"}},
    terminal(reply(3)),
    terminal(dict(reply(2), previous_response_id="wrong")),
    terminal(dict(reply(2), store=True)),
    terminal(dict(reply(2), output=[{"type": "function_call", "name": "bad"}])),
    terminal(dict(reply(2), status="failed")),
    terminal(dict(reply(2), status="incomplete")),
    b'{"type":"response.completed","type":"error"}',
    OSError("ambiguous connection loss"),
])
def test_ambiguous_or_malformed_turn_drops_connection_without_resending(monkeypatch, event):
    ws = Socket([terminal(reply(1)), {"type": "response.created", "response": {"id": "resp_2"}}, event])
    connect(monkeypatch, ws)
    player = agent(max_retries=2)
    try:
        player.forward(obs())
        with pytest.raises((ModelResponseError, OSError)):
            player.forward(obs("second"))
        assert len(ws.sent) == 2 and ws.closed
        assert player._states[0].model.backend._cursor is None
        trace = player.last_trace_by_agent[0]
        assert trace["action_extracted"] is None
        if isinstance(event, dict) and event["type"] in ("response.failed", "response.incomplete"):
            assert trace["agent_usage"]["cache"]["action"]["cached_tokens"] == 8
    finally:
        player.close()


def test_independent_cursors_and_parameter_or_prefix_changes(monkeypatch):
    a = Socket([terminal(reply(i)) for i in range(1, 5)])
    b = Socket([terminal(reply(11)), terminal(reply(12))])
    c = Socket([terminal(reply(21))])
    connect(monkeypatch, a, b, c)
    player = agent()
    try:
        for i in range(2):
            player.forward({**obs(), **obs(seat=1)})
        assert a.sent[1]["previous_response_id"] == "resp_1" and b.sent[1]["previous_response_id"] == "resp_11"
        assert len(a.sent[1]["input"]) == 1 and "state" in str(a.sent[1]["input"])
        _, trace = player.forward_with_trace(obs(context="decision capability"))
        assert trace[0]["model_requests"][0]["request_transport"]["attempts"][0]["reason"] == "prefix_changed"
        player.temperature = 0.7
        _, trace = player.forward_with_trace(obs(context="decision capability"))
        assert trace[0]["model_requests"][0]["request_transport"]["attempts"][0]["reason"] == "parameters_changed"
        assert all("previous_response_id" not in p for p in (a.sent[0], b.sent[0], *a.sent[2:]))
        player.reset()
        assert a.closed and b.closed
        player.forward(obs())
        assert "previous_response_id" not in c.sent[0] and OPAQUE not in json.dumps(c.sent)
    finally:
        player.close()
    assert c.closed


def test_appended_snapshots_keep_exact_prefix_across_changes_clear_and_reset(monkeypatch):
    a = Socket([terminal(reply(i)) for i in range(1, 5)])
    b = Socket([terminal(reply(11)), terminal(reply(12))])
    fresh = Socket([terminal(reply(21))])
    connect(monkeypatch, a, b, fresh)
    player = agent(options={"context": {"decision_context_policy": "append_v1"}})
    try:
        before, after = '{"ready":true}', '{"ready":false}'
        player.forward({**obs(context=before, image=True), **obs(seat=1)})
        changed = {**obs("next", context=after), **obs(seat=1)}
        preview = player.build_request_messages(changed)
        assert before in str(preview[0]) and after in str(preview[0]) and "ready" not in str(preview[1])
        _, trace = player.forward_with_trace(changed)
        current, = trace[0]["model_requests"]
        assert current["request_messages"] == a.sent[0]["input"] + reply(1)["output"] + a.sent[1]["input"]
        assert current["cache"]["matched_items"] == len(a.sent[0]["input"])
        assert [item["role"] for item in a.sent[1]["input"]] == ["user", "developer"]
        assert a.sent[1]["input"][-1]["content"][0]["text"].endswith(after)
        assert a.sent[1]["previous_response_id"] == "resp_1" and b.sent[1]["previous_response_id"] == "resp_11"
        assert len(b.sent[1]["input"]) == 1 and "ready" not in str(b.sent)
        clear = obs("Auto-reset started attempt 2.")
        assert "expired" in str(player.build_request_messages(clear)[0][-1])
        assert "expired" in str(player.build_request_messages(clear)[0][-1])
        player.forward(clear)
        assert a.sent[2]["previous_response_id"] == "resp_2" and "expired" in str(a.sent[2]["input"][-1])
        player.forward(obs("no change"))
        assert a.sent[3]["previous_response_id"] == "resp_3" and "expired" in str(a.sent[3]["input"][-1])
        player.reset()
        player.forward(obs())
        assert "previous_response_id" not in fresh.sent[0] and "decision context" not in str(fresh.sent)
    finally:
        player.close()


def test_appended_context_survives_tool_continuation_and_full_retry(monkeypatch):
    executed = []
    old = Socket([terminal(reply(1, function(1))), terminal(reply(2, function(2, "inspect"))),
                  {"type": "error", "error": {"code": "previous_response_not_found"}}])
    fresh = Socket([terminal(reply(3, function(3)))])
    connect(monkeypatch, old, fresh)
    player = agent(options={"context": {"decision_context_policy": "append_v1"}}, tool_setup=tool_setup(executed))
    try:
        player.forward(obs(context="scope-old"))
        actions, trace = player.forward_with_trace(obs("next", context="scope-new"))
        assert actions[0]["action"] == "go" and executed == [{}]
        assert old.sent[1]["previous_response_id"] == "resp_1"
        assert [item.get("role", item["type"]) for item in old.sent[1]["input"]] == [
            "function_call_output", "user", "developer", "user"]
        assert "scope-new" in str(old.sent[1]["input"][2]) and "round_budget" in str(old.sent[1]["input"][3])
        assert old.sent[2]["previous_response_id"] == "resp_2" and "scope-new" not in str(old.sent[2]["input"])
        full = fresh.sent[0]["input"]
        assert "previous_response_id" not in fresh.sent[0] and full == trace[0]["model_requests"][-1]["request_messages"]
        assert str(full).count("scope-old") == str(full).count("scope-new") == 1
    finally:
        player.close()


def test_http_summary_preserves_live_cursor_and_compaction_restarts_full(monkeypatch):
    ws = Socket([terminal(reply(i)) for i in range(8)])
    connect(monkeypatch, ws)
    summaries = []

    async def create(**kwargs):
        summaries.append(kwargs)
        return reply(100 + len(summaries), text="useful memory")

    async def close():
        pass

    player = agent(options={"context": {"max_context_characters": 2600, "max_context_tokens": 10000,
                                        "output_reserve_tokens": 256, "recent_turns": 1, "summary_output_tokens": 512}})
    try:
        player.forward(obs("x" * 400))
        model = player._states[0].model.backend
        model.client = SimpleNamespace(responses=SimpleNamespace(create=create), close=close)
        cursor = model._cursor
        player._loop.run(model.complete(ModelRequest((Message.text("user", "summarize"),), purpose="summary")))
        assert model._cursor is cursor
        for _ in range(6):
            _, trace = player.forward_with_trace(obs("y" * 400))
            if trace[0]["agent_usage"]["summary_calls"]:
                break
        assert len(summaries) > 1 and "previous_response_id" not in ws.sent[-1]
        assert "useful memory" in json.dumps(ws.sent[-1])
        assert all("tools" not in p and "previous_response_id" not in p and not p["store"] for p in summaries)
        assert OPAQUE not in json.dumps(summaries)
        assert summaries[-1]["max_output_tokens"] == 512
        assert trace[0]["agent_usage"]["cache"]["summary"]["hit_rate"] == 0.4
        assert trace[0]["model_requests"][0]["request_transport"]["transport"] == "http"
    finally:
        player.close()
