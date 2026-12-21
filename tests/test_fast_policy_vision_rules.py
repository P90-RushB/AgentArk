"""Camera-only rules run with the same bounded interpreter as scalar rules."""

import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_ark.ark_env import fast_policy_rules as rules


FRAME = rules.FastPolicyRgbFrame(1, 1, b"\0\0\0")
TIMING = {"seq": 5, "time_s": 0.5, "skipped": 0}
WAIT = "def on_sample(sample, state):\n    return 'wait'"


def vision_worker(source):
    return rules.FastPolicyWorker(
        textwrap.dedent(source), rules.VISION_METADATA, allow_rgb=True, vision_only=True
    )


def test_vision_worker_uses_minimal_environment_and_skips_user_site(monkeypatch):
    launch = rules.subprocess.Popen
    calls = []

    def observe(args, **kwargs):
        calls.append((args, kwargs.get("env")))
        return launch(args, **kwargs)

    monkeypatch.setenv("OPENAI_API_KEY", "test-marker")
    monkeypatch.setenv("PYTHONPATH", "test-marker")
    monkeypatch.setenv("PATH", "test-marker")
    monkeypatch.setattr(rules.subprocess, "Popen", observe)
    with vision_worker(
        "def on_sample(sample, state):\n    a = rgb_blob('area',0,0,1,1,0,0,0,255,255,255)\n    return 'wait'"
    ) as worker:
        assert worker.evaluate(TIMING, rgb=FRAME) == "wait"
    with rules.FastPolicyWorker(WAIT) as worker:
        assert worker.evaluate({}) == "wait"
    (command, env), (_, legacy) = calls
    assert command[1:3] == ["-I", "-S"]
    assert "test-marker" not in env.values()
    assert env.keys() <= {
        "PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR",
    }
    assert legacy is None


def test_camera_rule_tracks_one_color_from_real_frame_bytes_across_skipped_samples():
    source = """
        def on_sample(sample, state):
            area = rgb_blob('area', 2, 1, 7, 6, 220, 10, 15, 255, 30, 20)
            x = rgb_blob('cx', 2, 1, 7, 6, 220, 10, 15, 255, 30, 20)
            y = rgb_blob('cy', 2, 1, 7, 6, 220, 10, 15, 255, 30, 20)
            total = rgb_blob('count', 2, 1, 7, 6, 220, 10, 15, 255, 30, 20)
            if area == 0 and total == 0 and x is None and y is None:
                return 'wait'
            if area != 3 or y != 2 or total != 4:
                return 'finish'
            if state['x'] is not None and state['x'] == 3 and x == 6:
                if sample['seq'] == 9 and sample['skipped'] == 2 and sample['time_s'] > 0.75:
                    return 'trigger'
            state['x'] = x
            return 'wait'
    """

    def frame(offset):
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        image[:, 0] = (240, 20, 18)  # outside ROI, larger than our target
        if offset is not None:
            image[1, offset - 1] = (220, 10, 15)
            image[2, offset] = (240, 20, 18)
            image[3, offset + 1] = (255, 30, 20)
            image[6, 8] = (230, 20, 17)
        return rules.FastPolicyRgbFrame(10, 8, image.tobytes())

    with vision_worker(source) as worker:
        assert worker.evaluate(TIMING, rgb=frame(None)) == "wait"
        assert worker.evaluate(dict(TIMING, seq=6, time_s=0.6), rgb=frame(3)) == "wait"
        assert worker.evaluate({"seq": 9, "time_s": 0.9, "skipped": 2}, rgb=frame(6)) == "trigger"
    assert worker._process.poll() is not None


@pytest.mark.parametrize("allow, fields", [
    (False, rules.VISION_METADATA), (True, ()), (True, ("seq", "time_s", "orbit_deg")),
    (True, (*rules.VISION_METADATA, "orbit_deg")),
])
def test_vision_only_requires_exact_timing_profile(allow, fields):
    with pytest.raises(rules.FastPolicyError, match="require RGB"):
        rules.FastPolicyWorker(WAIT, fields, allow_rgb=allow, vision_only=True)


def test_vision_worker_rejects_missing_rgb_and_malformed_or_extra_metadata():
    with vision_worker(WAIT) as worker:
        with pytest.raises(rules.FastPolicyError, match="RGB"):
            worker.evaluate(TIMING)
        for sample in ({}, dict(TIMING, seq=True), dict(TIMING, skipped=-1), dict(TIMING, time_s=None),
                       dict(TIMING, time_s=float("nan")), dict(TIMING, gate_deg=175)):
            with pytest.raises(rules.FastPolicyError) as error:
                worker.evaluate(sample, rgb=FRAME)
            assert error.value.code == "invalid_sample"
        assert worker.evaluate(TIMING, rgb=FRAME) == "wait"


@pytest.mark.parametrize("statement", [
    "import cv2", "value = sample['orbit_deg']", "value = cv2.imread('sample.png')",
    "rgb_blob = 42", "value = rgb_blob('area', 1)", "value = rgb_blob.__call__()",
    "value = open('sample.png')", "sample['skipped'] = 4",
])
def test_vision_rules_keep_the_existing_language_boundary(statement):
    with pytest.raises(rules.FastPolicyError) as error:
        vision_worker(f"def on_sample(sample, state):\n    {statement}\n    return 'wait'")
    assert error.value.code == "invalid_rule"


def test_legacy_camera_rules_cannot_call_the_detector_but_can_reuse_its_name():
    with pytest.raises(rules.FastPolicyError) as error:
        rules.FastPolicyWorker(
            "def on_sample(sample, state):\n    a = rgb_blob('cx',0,0,1,1,0,0,0,255,255,255)\n    return 'wait'",
            allow_rgb=True,
        )
    assert error.value.code == "invalid_rule"
    with rules.FastPolicyWorker("def on_sample(sample, state):\n    rgb_blob = 1\n    return 'wait'") as worker:
        assert worker.evaluate({}) == "wait"


def test_equal_area_tie_uses_first_pixel_and_does_not_wrap_rows():
    detector = rules._BlobDetector()
    frame = rules.FastPolicyRgbFrame(4, 2, b"\0\0\0" * 3 + b"\xff\0\0" * 2 + b"\0\0\0" * 3)
    for backend in (detector.cv, None):
        detector.cv = backend
        assert detector.measure(frame, 0, 0, 4, 2, (255, 0, 0, 255, 0, 0)) == {
            "count": 2, "area": 1, "cx": 3.0, "cy": 0.0,
        }


def test_detection_bounds_fragmentation_and_cache_are_per_frame(monkeypatch):
    detector = rules._BlobDetector()
    frame = rules.FastPolicyRgbFrame(3, 1, b"\xff\0\0\0\0\0\xff\0\0")
    arguments = (0, 0, 3, 1, 255, 0, 0, 255, 0, 0)
    monkeypatch.setattr(rules, "_MAX_DETECTION_PIXELS", 3)
    evaluation = rules._RuleEvaluation(TIMING, {}, frame, detector)
    for bad in [("label", *arguments), ("area", -1, *arguments[1:]), ("area", True, *arguments[1:]),
                ("area", 1, *arguments[1:]), ("area", *arguments[:-1], 256),
                ("area", *arguments[:-3], 199, 0, 0)]:
        with pytest.raises(rules.FastPolicyError, match="Invalid rgb_blob"):
            evaluation.rgb_blob(*bad)
    assert evaluation.rgb_blob("count", *arguments) == 2
    assert evaluation.rgb_blob("area", *arguments) == 1
    assert evaluation.rgb_blob("cx", *arguments) == 0
    with pytest.raises(rules.FastPolicyError, match="pixel budget"):
        evaluation.rgb_blob("area", 0, 0, 1, *arguments[3:])
    monkeypatch.setattr(rules, "_MAX_DETECTION_RUNS", 1)
    with pytest.raises(rules.FastPolicyError, match="color runs"):
        rules._RuleEvaluation(TIMING, {}, frame, detector).rgb_blob("count", *arguments)
