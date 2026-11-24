import base64
from io import BytesIO
import json

import pytest
from PIL import Image, PngImagePlugin

from agent_ark.agent.simple_agent.agent import SimpleAgent
from agent_ark.agent.simple_agent.encoding import encode_png
from agent_ark.agent.simple_agent.types import ImagePart, ModelCompletion, TextPart, ToolCall


def png(red):
    return encode_png(bytes([red, 0, 0]), 1, 1)


def padded_png(text_bytes):
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("fixture", "a" * text_bytes)
    output = BytesIO()
    Image.new("RGB", (1, 1)).save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


def observation(text, *, image=None, agent=0):
    parts = [{"type": "text", "text": text}]
    if image is not None:
        parts.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}})
    return {agent: {"messages": [{"role": "user", "content": parts}]}}


def clip(attempt, step, cameras):
    return {"attempt": attempt, "step": step, "cameras": cameras}


def tool(call_id, name, **arguments):
    return ToolCall(call_id, name, json.dumps(arguments))


class ModelStub:
    def __init__(self):
        self.requests = []
        self.rounds = []

    async def complete(self, request):
        self.requests.append(request)
        if self.rounds:
            return ModelCompletion("", tool_calls=self.rounds.pop(0))
        if request.tools:
            return ModelCompletion("", tool_calls=(tool(f"act-{len(self.requests)}", "submit_action",
                format="tool_call", content='{"name":"act","arguments":{}}'),))
        return ModelCompletion('<tool_call>{"name":"act","arguments":{}}</tool_call>')


def make_agent(backend, workspace, *, limits=None, enabled=True):
    return SimpleAgent(provider="openai", model_backend=backend, simple_agent_config={
        "tools": {"enabled": enabled, "workspace_parent": str(workspace), "limits": limits or {}}})


def text(request):
    return "\n".join(part.text for message in request.messages for part in message.parts if isinstance(part, TextPart))


def image_data(request, *, role=None):
    return [part.data for message in request.messages if role is None or message.role == role
            for part in message.parts if isinstance(part, ImagePart)]


def result_parts(request, call_id):
    return next(message.parts for message in request.messages if message.role == "tool" and message.tool_call_id == call_id)


def test_realtime_windows_use_the_same_records_with_selected_simulation_times(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path)
    first, second = (png(red) for red in range(1, 3))
    samples = (
        {"observation_seq": 8, "simulation_time_seconds": 1.2, "simulation_tick": 60},
        {"observation_seq": 9, "simulation_time_seconds": 1.46, "simulation_tick": 73},
    )
    record_id = "transition-a000001-s000001"
    try:
        agent.enable_transition_tools(realtime=True)
        agent.forward(observation("Initial."))
        realtime_tool = next(spec for spec in backend.requests[-1].tools if spec.name == "view_transition")
        assert "simulation keeps running" in realtime_tool.description
        agent.publish_transition_frames({0: {
            **clip(1, 1, {0: (first, second)}),
            "kind": "realtime_window",
            "timeline": {0: samples},
            "history_truncated": True,
        }})
        agent.forward(observation("Observation after first action."))
        assert "Realtime observation window reported at attempt 1, step 1" in text(backend.requests[-1])
        assert "The window contains a limited sample" in text(backend.requests[-1])
        assert not image_data(backend.requests[-1])
        backend.rounds.append((tool("older-window", "view_transition", record_id=record_id,
                                    indices=[2], format="frames"),))
        agent.forward(observation("Next observation."))
        meta, image = result_parts(backend.requests[-1], "older-window")
        metadata = json.loads(meta.text)
        assert metadata["kind"] == "realtime_window" and metadata["history_truncated"] is True
        assert metadata["selected"] == [{
            "camera_id": 0, "frame": 2, "path": f"records/{record_id}/camera-0000/0002.png", **samples[1],
        }]
        assert image.data == second
    finally:
        agent.close()


def test_native_workspace_retrieves_current_and_earlier_transitions_across_auto_reset(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path)
    first_root = "records/transition-a000004-s000017"
    current_root = "records/transition-a000005-s000001"
    earlier, earlier_next, other_camera, current, reset_image = (png(red) for red in range(1, 6))
    try:
        backend.rounds.append((tool("note", "write_note", path="notes/plan.md", content="Existing model note."),))
        agent.forward(observation("Initial observation of a resumed run."))
        agent.forward(observation("Another agent's initial observation.", agent=9))
        workspace = agent._states[0].workspace
        original = workspace._records["turn-000001"][0]

        agent.queue_transition_frames({0: clip(4, 17, {2: (other_camera,), 0: (earlier, earlier_next)}),
                                       9: clip(4, 18, {0: (png(6),)})})
        reset = observation("Auto-reset started attempt 5.", image=reset_image)
        assert "transition-a000004" not in str(agent.build_request_messages(reset))
        assert "transition-a000004" not in str(agent.build_request_messages(reset))
        assert tuple(workspace._records) == ("turn-000001",)

        backend.rounds.extend([
            (tool("list-first", "list_files", path=first_root, offset=0, limit=10),),
            (tool("view-first", "view_image", path=first_root + "/camera-0000/0002.png"),),
        ])
        before = len(backend.requests)
        agent.forward(reset)
        request = backend.requests[before]
        assert "Action transition frames from attempt 4, step 17" in text(request)
        assert first_root in text(request) and "0=2, 2=1" in text(request)
        assert image_data(request) == [reset_image]
        assert [row["path"] for row in json.loads(result_parts(backend.requests[before + 1], "list-first")[0].text)["files"]] == [
            first_root + "/camera-0000/0001.png", first_root + "/camera-0000/0002.png", first_root + "/camera-0002/0001.png"]
        assert result_parts(backend.requests[before + 2], "view-first")[1].data == earlier_next
        agent.forward(observation("Another agent's result.", agent=9))
        assert "transition-a000004-s000018" in text(backend.requests[-1])
        assert first_root not in text(backend.requests[-1])
        assert not agent._pending_transitions

        agent.queue_transition_frames({0: clip(5, 1, {1: (current,)})})
        backend.rounds.extend([
            (tool("list-current", "list_files", path=current_root, offset=0, limit=10),),
            (tool("view-current", "view_image", path=current_root + "/camera-0001/0001.png"),
             tool("view-older", "view_image", path=first_root + "/camera-0000/0001.png"),
             tool("view-foreign", "view_image", path="records/transition-a000004-s000018/camera-0000/0001.png"),
             tool("read-note", "read_file", path="notes/plan.md", start_line=1, max_lines=1),
             tool("read-original", "read_file", path="records/turn-000001/action.txt", start_line=1, max_lines=1)),
        ])
        before = len(backend.requests)
        agent.forward(observation("Current result."))
        assert current_root in text(backend.requests[before])
        assert current not in image_data(backend.requests[before])
        assert result_parts(backend.requests[before + 2], "view-current")[1].data == current
        assert result_parts(backend.requests[before + 2], "view-older")[1].data == earlier
        assert "not available" in result_parts(backend.requests[before + 2], "view-foreign")[0].text
        assert json.loads(result_parts(backend.requests[before + 2], "read-note")[0].text)["text"] == "Existing model note."
        assert '<tool_call>' in json.loads(result_parts(backend.requests[before + 2], "read-original")[0].text)["text"]
        assert workspace._records["turn-000001"][0] is original

        agent.queue_transition_frames({0: clip(5, 2, {0: (png(7),)})})
        agent.reset()
        assert agent._pending_transitions == {}
        agent.forward(observation("A separate case."))
        assert not agent._states[0].workspace._supplemental
        assert "transition-a000005" not in text(backend.requests[-1])
    finally:
        agent.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_omitted_optional_clips_leave_legacy_model_requests_unchanged(tmp_path, enabled):
    control_model, experiment_model = ModelStub(), ModelStub()
    control = make_agent(control_model, tmp_path / "control", enabled=enabled, limits={"max_image_bytes": 128})
    experiment = make_agent(experiment_model, tmp_path / "experiment", enabled=enabled, limits={"max_image_bytes": 128})
    try:
        experiment.queue_transition_frames({0: clip(1, 1, {0: (png(1),)})})
        for agent in (control, experiment):
            agent.forward(observation("Initial."))
        # The first fixture has zero frames. The second cannot fit in view_image.
        experiment.queue_transition_frames({0: clip(1, 1, {1: ()})})
        for agent in (control, experiment):
            agent.forward(observation("Next."))
        too_large = png(2) + b"\0" * 128 if enabled else png(2)
        experiment.queue_transition_frames({0: clip(1, 2, {0: (too_large,)})})
        for agent in (control, experiment):
            agent.forward(observation("Final."))
        assert control_model.requests == experiment_model.requests
        assert control.configuration_summary() == experiment.configuration_summary()
        if enabled:
            assert {name: item[0] for name, item in control._states[0].workspace._records.items()} == {
                name: item[0] for name, item in experiment._states[0].workspace._records.items()}
    finally:
        control.close()
        experiment.close()


def test_supplemental_count_retains_recent_clips_without_using_turn_quota(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path, limits={"max_records": 19})
    try:
        agent.forward(observation("Initial."))
        workspace = agent._states[0].workspace
        for step in range(1, 11):
            agent.queue_transition_frames({0: clip(1, step, {0: (png(step),)})})
            agent.forward(observation(f"Result {step}."))
        assert set(workspace._records) == {
            *(f"turn-{turn:06d}" for turn in range(1, 12)),
            *(f"transition-a000001-s{step:06d}" for step in range(3, 11)),
        }
        assert not agent._pending_transitions
    finally:
        agent.close()


def test_supplemental_byte_quota_drops_oversized_clip_and_evictions_leave_turns_intact(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path, limits={"max_published_bytes": 6000})
    frame = padded_png(3500)
    try:
        agent.forward(observation("Initial."))
        workspace = agent._states[0].workspace
        for step in (1, 2):
            agent.queue_transition_frames({0: clip(1, step, {0: (frame,)})})
            agent.forward(observation(f"Result {step}."))
        remaining = workspace.limits.max_published_bytes - workspace._published_bytes
        oversized = padded_png(remaining - len(padded_png(0)) + 1)
        assert len(oversized) == remaining + 1
        agent.queue_transition_frames({0: clip(1, 3, {0: (oversized,)})})
        assert 0 in agent._pending_transitions
        agent.forward(observation("Result 3."))
        assert tuple(workspace._supplemental) == ("transition-a000001-s000002",)
        assert workspace._supplemental_bytes == len(frame)
        assert "transition-a000001-s000003" not in text(backend.requests[-1])
        assert all(f"turn-{turn:06d}" in workspace._records for turn in range(1, 5))
    finally:
        agent.close()


def test_ordinary_turns_can_reclaim_all_shared_record_capacity(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path, limits={"max_records": 3})
    try:
        agent.forward(observation("Initial."))
        workspace = agent._states[0].workspace
        agent.queue_transition_frames({0: clip(1, 1, {0: (png(1),)})})
        agent.forward(observation("First result."))
        assert tuple(workspace._supplemental) == ("transition-a000001-s000001",)
        agent.queue_transition_frames({0: clip(1, 2, {0: (png(2),)})})
        agent.forward(observation("Second result."))
        assert "transition-a000001-s000002" in text(backend.requests[-1])
        assert set(workspace._records) == {"turn-000001", "turn-000002", "turn-000003"}
    finally:
        agent.close()


def test_batch_sampling_is_opt_in_and_keeps_native_order_and_quota(tmp_path):
    backend = ModelStub()
    agent = make_agent(backend, tmp_path)
    record = "transition-a000001-s000001"
    first = tuple(png(red) for red in range(1, 5))
    second = tuple(png(red) for red in range(5, 9))
    try:
        agent.enable_transition_tools()
        agent.forward(observation("Initial."))
        assert "view_transition" in {spec.name for spec in backend.requests[-1].tools}
        agent.publish_transition_frames({0: clip(1, 1, {0: first, 1: second})})
        assert record in agent._states[0].workspace._records
        backend.rounds.extend([
            (tool("native", "view_transition", record_id=record, camera_ids=[1, 0],
                  indices=[4, 1], format="frames"),),
            (tool("exhausted", "view_transition", record_id=record),),
        ])
        agent.forward(observation("First result."))
        request = backend.requests[-1]
        parts = result_parts(request, "native")
        assert [part.data for part in parts if isinstance(part, ImagePart)] == [
            second[0], first[0], second[3], first[3]]
        assert not any(isinstance(part, ImagePart) for part in result_parts(request, "exhausted"))
        assert "exhausted" in result_parts(request, "exhausted")[0].text

        backend.rounds.append((tool("sheet", "view_transition", record_id=record, samples=3),))
        agent.forward(observation("Another result."))
        parts = result_parts(backend.requests[-1], "sheet")
        assert [row["frame"] for row in json.loads(parts[0].text)["selected"]] == [1, 1, 2, 2, 4, 4]
        with Image.open(BytesIO(parts[1].data)) as sheet:
            assert sheet.width == 960 and sheet.height == 1134

        agent.reset()
        agent.forward(observation("A different, legacy task."))
        assert "view_transition" not in {spec.name for spec in backend.requests[-1].tools}
    finally:
        agent.close()


@pytest.mark.parametrize("suppressed_decision", [False, True])
def test_terminal_clip_survives_full_regular_quota_and_is_reviewable(tmp_path, suppressed_decision):
    record = "transition-a000001-s000001"
    final_frame = png(10)
    feedback = {
        "summary": "The final image was available.",
        "information_reveal_assessment": {"classification": "complete_initially",
                                          "evidence": "Saw the image.", "attempts_considered": [1]},
        "task_defects": [], "non_defect_observations": [], "uncertainties": [],
    }

    class ReviewStub(ModelStub):
        async def complete(self, request):
            if any(spec.name == "submit_action" for spec in request.tools):
                return await super().complete(request)
            self.requests.append(request)
            assert "submit_action" not in {spec.name for spec in request.tools}
            if not image_data(request, role="tool"):
                assert record in text(request)
                return ModelCompletion("", tool_calls=(tool(
                    "read-final", "view_transition", record_id=record, format="frames"),))
            return ModelCompletion("<player_feedback>" + json.dumps(feedback) + "</player_feedback>")

    backend = ReviewStub()
    agent = make_agent(backend, tmp_path, limits={"max_records": 1})
    try:
        agent.enable_transition_tools()
        agent.forward(observation("Initial."))
        state = agent._states[0]
        agent.publish_transition_frames({0: clip(1, 1, {0: (final_frame,)})}, terminal=True)
        assert set(state.workspace._records) == {"turn-000001", record}
        assert not agent._pending_transitions
        before = state.runtime.working_snapshot
        terminal = ({"skip_infer": True, "step_msg": "The final action failed.",
                     "vis": [[Image.new("RGB", (1, 1), (11, 0, 0))]]}
                    if suppressed_decision else observation("Final.", image=png(11))[0])
        value = agent.collect_transition_feedback(terminal, agent_idx=0)
        assert value["status"] == "ok" and value["terminal_record_id"] == record
        assert value["record_reads"][0]["success"]
        assert image_data(backend.requests[-1], role="tool") == [final_frame]
        assert len(image_data(backend.requests[-1], role="user")) == 1
        assert state.turn == 1
        assert state.runtime.working_snapshot == before
    finally:
        agent.close()
