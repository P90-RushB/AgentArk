"""Native CodexAgent selection and correction without an environment dispatch."""
from types import SimpleNamespace
from threading import Event

import pytest

from agent_ark.agent.codex_agent import CodexAgent
from agent_ark.agent.codex_native_tools import NativeToolTransport


OBS = {1: {"messages": [{"role": "user", "content": "Choose a visible action."}]}}
ACTION = {"format": "tool_call", "content": '{"name":"Tap","arguments":{}}'}


def fake_agent(turns, *, timeout_s=None, black_box_playtest=False):
    agent = CodexAgent(timeout_s=timeout_s, black_box_playtest=black_box_playtest)
    assert agent.config.action_transport == "native"
    transport = NativeToolTransport(())
    prompts = []

    def run(prompt, **kwargs):
        prompts.append(prompt)
        index = len(prompts)
        return turns(index, transport)

    thread = SimpleNamespace(id="thread-1", run=run)
    agent._codex = transport
    agent._get_thread = lambda idx: thread
    agent._threads[1] = thread
    return agent, prompts


def submit(index, transport, arguments=ACTION, *, prose="", count=1, status="completed", extra=()):
    turn_id = f"turn-{index}"
    items = []
    for number in range(count):
        result = transport.handle_request("item/tool/call", {
            "threadId": "thread-1", "turnId": turn_id, "callId": f"call-{index}-{number}",
            "tool": "submit_action", "arguments": arguments,
        })
        items.append(SimpleNamespace(type="dynamicToolCall", id=f"item-{number}", tool="submit_action",
                                     status="completed", success=result["success"], arguments=arguments))
    return SimpleNamespace(id=turn_id, status=status, final_response=prose, items=items + list(extra), usage=None)


def test_native_accepts_no_text_and_reports_same_canonical_action():
    agent, prompts = fake_agent(lambda i, t: submit(i, t))
    response, traces = agent.forward_with_trace(OBS)
    action = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
    assert response[1] == {"action": action, "assistant": action}
    assert traces[1]["assistant_raw"] == ""
    assert traces[1]["model_requests"][0]["submission_status"] == "accepted"
    assert len(prompts) == 1


@pytest.mark.parametrize("format_name,content,action", [
    ("code", "public sealed class AgentAction : CodeAction {}", "public sealed class AgentAction : CodeAction {}"),
    ("params", "left, 0.25", "<params>left, 0.25</params>"),
    ("raw", "wait", "wait"),
])
def test_default_native_agent_preserves_non_func_action_abi(format_name, content, action):
    agent, prompts = fake_agent(lambda i, t: submit(i, t, {"format": format_name, "content": content}))
    response, trace = agent.forward_with_trace(OBS)
    assert response[1]["action"] == action
    assert response[1]["assistant"] == action
    assert trace[1]["model_requests"][0]["submission_status"] == "accepted"
    assert len(prompts) == 1


def test_default_native_player_collects_feedback_without_an_active_selection_slot():
    report = ('<player_feedback>{"summary":"Solved",'
              '"information_reveal_assessment":{"classification":"complete_initially",'
              '"evidence":"Controls visible","attempts_considered":[1]},'
              '"task_defects":[],"non_defect_observations":[],"uncertainties":[]}</player_feedback>')

    def run(index, transport):
        if index == 1:
            return submit(index, transport)
        # The feedback turn is a report, not a selectable environment action.
        late = transport.handle_request("item/tool/call", {
            "threadId": "thread-1", "turnId": "turn-2", "callId": "unexpected",
            "tool": "submit_action", "arguments": ACTION,
        })
        assert late["success"] is False
        return SimpleNamespace(final_response=report, status="completed", items=[], usage=None)

    agent, prompts = fake_agent(run, black_box_playtest=True)
    assert agent.forward_with_trace(OBS)[0][1]["action"].startswith("<tool_call>")
    feedback = agent.collect_player_feedback(OBS[1], agent_idx=1)
    assert feedback["status"] == "ok" and feedback["report"]["summary"] == "Solved"
    assert len(prompts) == 2 and "Do not output another action" in prompts[-1]


@pytest.mark.parametrize("first", [
    lambda i, t: submit(i, t, count=0),
    lambda i, t: submit(i, t, count=2),
    lambda i, t: submit(i, t, prose="<tool_call>{}</tool_call>"),
    lambda i, t: submit(i, t, extra=(SimpleNamespace(type="agentMessage", text="<params>left</params>"),)),
])
def test_native_rejects_first_turn_and_resubmits_once_on_same_thread(first):
    agent, prompts = fake_agent(lambda i, t: first(i, t) if i == 1 else submit(i, t))
    response, traces = agent.forward_with_trace(OBS)
    assert response[1]["action"].startswith("<tool_call>")
    assert len(prompts) == 2
    assert "No environment action was dispatched" in prompts[1]
    assert [request["submission_status"] for request in traces[1]["model_requests"]] == ["rejected", "accepted"]


def test_native_rejects_correction_that_performs_other_tool_work():
    agent, prompts = fake_agent(lambda i, t: submit(i, t, count=0) if i == 1 else submit(
        i, t, extra=(SimpleNamespace(type="commandExecution", command="echo example"),)))
    with pytest.raises(ValueError, match="correction cannot perform"):
        agent.forward_with_trace(OBS)
    assert len(prompts) == 2


def test_native_incomplete_turn_never_returns_action_or_resubmits():
    agent, prompts = fake_agent(lambda i, t: submit(i, t, status="failed"))
    with pytest.raises(ValueError, match="completed"):
        agent.forward_with_trace(OBS)
    assert len(prompts) == 1


def test_native_sdk_exception_does_not_leak_provider_details():
    def run(index, transport):
        raise ValueError("provider-secret")

    agent, _ = fake_agent(run)
    with pytest.raises(RuntimeError, match="Native Codex SDK turn failed") as exc:
        agent.forward_with_trace(OBS)
    assert "provider-secret" not in str(exc.value)
    assert agent.last_trace_by_agent[1]["agent_events"][0]["status"] == "cancelled"


def test_native_timeout_cancels_and_blocks_late_selection():
    release, entered = Event(), Event()
    late = []

    def run(index, transport):
        entered.set()
        release.wait(3)
        late.append(transport.handle_request("item/tool/call", {
            "threadId": "thread-1", "turnId": "turn-1", "callId": "late",
            "tool": "submit_action", "arguments": ACTION,
        }))
        return SimpleNamespace(id="turn-1", status="completed", items=[])

    agent, _ = fake_agent(run, timeout_s=0.2)
    try:
        with pytest.raises(TimeoutError):
            agent.forward_with_trace(OBS)
        assert entered.is_set()
        with pytest.raises(RuntimeError, match="reset"):
            agent.forward_with_trace(OBS)
    finally:
        release.set()
        agent._native_worker.join(timeout=3)
    assert late and late[0]["success"] is False
