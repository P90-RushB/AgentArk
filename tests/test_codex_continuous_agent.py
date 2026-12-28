"""Continuous Codex interaction using deterministic fake SDK turns only."""
import base64
import io
import re
from types import SimpleNamespace

import pytest
from PIL import Image

from agent_ark.agent.codex_agent import CodexAgent
from agent_ark.agent.codex_native_tools import NativeToolTransport


ACTION = {"format": "tool_call", "content": '{"name":"Tap","arguments":{}}'}
CANONICAL = '<tool_call>{"name":"Tap","arguments":{}}</tool_call>'
ID_PATTERN = re.compile(r"Current observation_id: (\d+)")


def observation(text, *, image=False):
    content = [{"type": "text", "text": text}]
    if image:
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), "blue").save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {1: {"messages": [{"role": "user", "content": content}]}}


def prompt_text(prompt):
    return prompt if isinstance(prompt, str) else "\n".join(
        item.text for item in prompt if hasattr(item, "text"))


def tool_text(result):
    return "\n".join(item["text"] for item in result["contentItems"] if item["type"] == "inputText")


def current_id(text):
    return int(ID_PATTERN.search(text).group(1))


def callback(transport, turn_id, index, obs_id, *, arguments=None):
    call_args = {**(arguments or ACTION), "observation_id": obs_id}
    result = transport.handle_request("item/tool/call", {
        "threadId": "thread-1", "turnId": turn_id, "callId": f"{turn_id}-call-{index}",
        "tool": "submit_action", "arguments": call_args,
    })
    item = SimpleNamespace(type="dynamicToolCall", id=f"{turn_id}-item-{index}", tool="submit_action",
                           status="completed", success=result["success"], arguments=call_args)
    return result, item


def completed(turn_id, items=(), text=""):
    return SimpleNamespace(id=turn_id, status="completed", final_response=text, items=list(items), usage=None)


def continuous_agent(run, *, timeout=3, black_box_playtest=False):
    agent = CodexAgent(timeout_s=timeout, black_box_playtest=black_box_playtest)
    agent.enable_continuous_interaction()
    transport = NativeToolTransport((), continuous=True)
    agent._codex = agent._codex_cm = transport
    agent._text_input_cls = SimpleNamespace
    agent._image_input_cls = SimpleNamespace
    prompts = []

    def run_turn(prompt, **kwargs):
        prompts.append(prompt_text(prompt))
        return run(len(prompts), transport, prompt_text(prompt))

    thread = SimpleNamespace(id="thread-1", run=run_turn)

    def get_thread(idx):
        agent._threads[idx] = thread
        return thread

    agent._get_thread = get_thread
    return agent, prompts


def test_direct_constructor_modes_keep_stateless_and_legacy_compatibility():
    assert CodexAgent().config.interaction_mode == "continuous"
    assert CodexAgent(action_transport="legacy").config.interaction_mode == "single_step"
    assert CodexAgent(thread_mode="per_turn").config.interaction_mode == "single_step"
    with pytest.raises(ValueError, match="requires native transport"):
        CodexAgent(action_transport="legacy", interaction_mode="continuous")


def test_continuous_delivers_real_step_results_and_terminal_observation():
    results = []

    def run(index, transport, prompt):
        assert index == 1
        first_id = current_id(prompt)
        first, item1 = callback(transport, "turn-1", 1, first_id)
        results.append(first)
        next_id = current_id(tool_text(first))
        assert first_id != next_id
        stale, stale_item = callback(transport, "turn-1", 2, first_id)
        assert not stale["success"]
        second, item2 = callback(transport, "turn-1", 3, next_id)
        results.append(second)
        assert "No further environment action" in tool_text(second)
        late, late_item = callback(transport, "turn-1", 4, next_id)
        assert not late["success"]
        return completed("turn-1", [item1, stale_item, item2, late_item])

    agent, prompts = continuous_agent(run)
    try:
        initial = observation("Initial observation", image=True)
        first, first_trace = agent.forward_with_trace(initial)
        assert first[1]["action"] == CANONICAL
        assert not results  # A pending action waits for the owner's actual step result.
        first_request = first_trace[1]["model_requests"][0]
        assert first_request["request_transport"]["boundary"] == "sdk_turn_input"
        assert first_request["request_transport"]["model_requests_exposed"] is False
        skipped, _ = agent.forward_with_trace({1: {"skip_infer": True}})
        assert skipped[1]["action"] is None and not results

        second_obs = observation("Actual response to first action", image=True)
        second_obs[1]["continuous_step_result"] = {"reward": 0.25}
        second, second_trace = agent.forward_with_trace(second_obs)
        assert second[1]["action"] == CANONICAL
        assert "Actual response to first action" in tool_text(results[0])
        assert '"reward":0.25' in tool_text(results[0])
        assert any(item["type"] == "inputImage" for item in results[0]["contentItems"])
        second_request = second_trace[1]["model_requests"][0]
        assert second_request["request_transport"]["boundary"] == "sdk_tool_result"
        assert second_request["request_messages"][0]["role"] == "tool"
        assert second_request["request_images"][0]["role"] == "tool"
        terminal_obs = observation("Actual final state", image=True)
        terminal_obs[1]["continuous_step_result"] = {"reward": 0.75, "done": True}
        final = agent.finish_continuous_interaction(terminal_obs,
                                                    terminal_reason="success", reward={1: 1})
        assert len(prompts) == 1  # Both environment actions ran inside one SDK turn.
        assert "Actual final state" in tool_text(results[1])
        assert '"reward":0.75' in tool_text(results[1])
        assert any(item["type"] == "inputImage" for item in results[1]["contentItems"])
        event = final[1]["agent_events"][-1]
        assert event["kind"] == "codex_continuous_turn" and event["status"] == "completed"
        assert event["audit"]["call_count"] == 4
        assert sum(call.get("delivery_status") == "delivered" for call in event["audit"]["calls"]) == 2
        assert agent._native_worker is None
        with pytest.raises(RuntimeError, match="finished"):
            agent.forward_with_trace(initial)
    finally:
        agent.close()


def test_continuous_restarts_natural_turn_without_resending_observation():
    def run(index, transport, prompt):
        if index == 1:
            return completed("turn-1", text="Ended prematurely")
        outcome, item = callback(transport, "turn-2", 1, current_id(prompt))
        assert outcome["success"]
        return completed("turn-2", [item])

    agent, prompts = continuous_agent(run)
    try:
        response, trace = agent.forward_with_trace(observation("Current observation only"))
        assert response[1]["action"] == CANONICAL
        requests = trace[1]["model_requests"]
        assert [req["submission_status"] for req in requests] == ["no_action", "accepted"]
        assert [current_id(prompt) for prompt in prompts] == [current_id(prompts[0])] * 2
        assert "Current observation only" in prompts[0]
        assert "Current observation only" not in prompts[1]
        agent.finish_continuous_interaction(observation("Done"), terminal_reason="limit")
    finally:
        agent.close()


def test_continuous_terminal_completed_item_mismatch_is_integrity_error():
    def run(index, transport, prompt):
        outcome, _ = callback(transport, "turn-1", 1, current_id(prompt))
        assert outcome["success"]
        # A successful environment callback with a missing SDK item must not
        # be reported as an ordinary final-acknowledgement timeout.
        return completed("turn-1", [])

    agent, _ = continuous_agent(run)
    try:
        agent.forward_with_trace(observation("Act"))
        final = agent.finish_continuous_interaction(observation("Done"), terminal_reason="success")
        event = final[1]["agent_events"][-1]
        assert event["kind"] == "codex_continuous_terminal_integrity"
        assert event["status"] == "error"
    finally:
        agent.close()


def test_continuous_caps_consecutive_turns_without_actions():
    agent, prompts = continuous_agent(lambda index, *_: completed(f"turn-{index}"))
    try:
        with pytest.raises(ValueError, match="consecutive continuous turns"):
            agent.forward_with_trace(observation("Select an action"))
        assert len(prompts) == 2
        assert all(request["submission_status"] == "no_action"
                   for request in agent.last_trace_by_agent[1]["model_requests"])
    finally:
        agent.close()


def test_continuous_abort_unblocks_callback_without_dispatching_another_action():
    results = []

    def run(index, transport, prompt):
        outcome, item = callback(transport, "turn-1", 1, current_id(prompt))
        results.append(outcome)
        return completed("turn-1", [item])

    agent, _ = continuous_agent(run)
    try:
        response, _ = agent.forward_with_trace(observation("Will fail in env.step"))
        assert response[1]["action"] == CANONICAL and not results
        agent.abort_continuous_interaction()
        assert len(results) == 1 and not results[0]["success"]
        assert agent._native_worker is None
        agent.abort_continuous_interaction()
    finally:
        agent.close()


@pytest.mark.parametrize("timeout", [60, None])
def test_continuous_feedback_does_not_reinject_delivered_terminal_observation(timeout):
    report = ('<player_feedback>{"summary":"Solved",'
              '"information_reveal_assessment":{"classification":"complete_initially",'
              '"evidence":"Controls visible","attempts_considered":[1]},'
              '"task_defects":[],"non_defect_observations":[],"uncertainties":[]}</player_feedback>')

    def run(index, transport, prompt):
        if index == 1:
            outcome, item = callback(transport, "turn-1", 1, current_id(prompt))
            assert "Unique terminal image/text" in tool_text(outcome)
            return completed("turn-1", [item])
        return completed("turn-2", text=report)

    agent, prompts = continuous_agent(run, timeout=timeout, black_box_playtest=True)
    try:
        agent.forward_with_trace(observation("Act"))
        terminal = observation("Unique terminal image/text", image=True)
        waits = []
        session = agent._continuous_session
        next_selection = session.next_selection

        def record_wait(grace):
            waits.append(grace)
            return next_selection(grace)

        session.next_selection = record_wait
        agent.finish_continuous_interaction(terminal, terminal_reason="success")
        assert waits == [timeout]  # Feedback keeps the configured SDK timeout, even if unlimited.
        feedback = agent.collect_player_feedback(terminal[1], agent_idx=1)
        assert feedback["report"]["summary"] == "Solved"
        assert "Unique terminal image/text" not in prompts[-1]
    finally:
        agent.close()


def test_continuous_provider_error_is_sanitized_after_a_settled_action():
    def run(index, transport, prompt):
        outcome, _ = callback(transport, "turn-1", 1, current_id(prompt))
        assert outcome["success"]
        raise RuntimeError("provider secret")

    agent, _ = continuous_agent(run)
    try:
        agent.forward_with_trace(observation("Act"))
        with pytest.raises(RuntimeError, match="Native Codex SDK turn failed") as exc:
            agent.forward_with_trace(observation("Actual response"))
        assert "provider secret" not in str(exc.value)
        assert agent.last_trace_by_agent[1]["model_requests"][0]["status"] == "failed"
        assert agent._native_worker is None
    finally:
        agent.close()
