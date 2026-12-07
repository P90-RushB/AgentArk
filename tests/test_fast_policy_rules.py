import math
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_ark.ark_env import fast_policy_rules as rules


def policy(source):
    return textwrap.dedent(source).strip()


def test_worker_keeps_state_and_crosses_angle_wrap():
    source = policy("""
        def on_sample(sample, state):
            angle = sample['orbit_deg']
            previous = state['angle']
            if angle is None:
                return 'wait'
            state['angle'] = angle
            if previous is not None and 0 < (1 - previous) % 360 <= (angle - previous) % 360:
                return 'trigger'
            if angle > 20 and angle < 30:
                return 'finish'
            return 'wait'
    """)
    with rules.FastPolicyWorker(source, ["orbit_deg"]) as worker:
        assert worker.evaluate({}) == "wait"
        assert worker.evaluate({"orbit_deg": 357}) == "wait"
        assert worker.evaluate({"orbit_deg": 359}) == "wait"
        assert worker.evaluate({"orbit_deg": 2}) == "trigger"
        assert worker.evaluate({"orbit_deg": 25}) == "finish"
    assert worker._process.poll() is not None


def test_worker_reads_only_rgb_with_top_left_coordinates_and_roi_average():
    frame = rules.FastPolicyRgbFrame(2, 2, bytes([
        1, 2, 3, 200, 20, 100,
        4, 5, 6, 100, 30, 200,
    ]))
    source = policy("""
        def on_sample(sample, state):
            if rgb_width == 0 and pixel(0, 0, 0) is None:
                return 'wait'
            if pixel(rgb_width - 1, 0, 2) == 100 and roi_mean(1, 0, 1, rgb_height, 0) == 150:
                return 'trigger'
            return 'finish'
    """)
    with rules.FastPolicyWorker(source, allow_rgb=True) as worker:
        assert worker.evaluate({}) == "wait"
        assert worker.evaluate({}, rgb=frame) == "trigger"


def test_scalar_and_rgb_subscriptions_can_be_combined():
    source = policy("""
        def on_sample(sample, state):
            if sample['open'] is True and abs(pixel(0, 0, 1) - 52) <= 1:
                return 'trigger'
            return 'wait'
    """)
    frame = rules.FastPolicyRgbFrame(1, 1, bytes([0, 53, 100]))
    with rules.FastPolicyWorker(source, sensor_names=("open",), allow_rgb=True) as worker:
        assert worker.evaluate({"open": False}) == "wait"
        assert worker.evaluate({"open": True}, rgb=frame) == "trigger"


@pytest.mark.parametrize("statement", [
    "import os",
    "value = sample.__class__",
    "value = state",
    "value = globals()",
    "value = (lambda: 1)()",
    "value = [1 for cell in sample]",
    "value = f'{state}'",
    "value = 2 ** 40",
    "value = 2 << 6",
    "value = {'a': 2}",
    "value = sample['private']",
    "value = state[key]",
    "sample['field'] = 1",
    "pixel = 1",
    "value = pixel(0, 0, 0)",
    "value = rgb_width",
    "value = 1000000000000000000",
    "value = 1e999",
    "value = b'raw'",
    "while True:\n        return 'wait'",
    "return 'unexpected'",
])
def test_rule_rejects_non_subset_syntax(statement):
    source = f"def on_sample(sample, state):\n    {statement}\n    return 'wait'"
    with pytest.raises(rules.FastPolicyError) as error:
        rules._parse_rule(source, frozenset({"field"}), False)
    assert error.value.code == "invalid_rule"


@pytest.mark.parametrize("source", [
    "def on_sample(sample, state=1):\n    return 'wait'",
    "def on_sample(sample, state, /):\n    return 'wait'",
    "def on_sample(sample: int, state):\n    return 'wait'",
    "def on_sample(sample, state):\n    if sample['field']:\n        return 'wait'",
    "def on_sample(sample, state):\n    return 'wait'\nprint('outside')",
])
def test_rule_requires_the_fixed_function_and_return_on_every_path(source):
    with pytest.raises(rules.FastPolicyError) as error:
        rules._parse_rule(source, frozenset({"field"}), False)
    assert error.value.code == "invalid_rule"


@pytest.mark.parametrize("source", [
    "#" + "é" * 2050,
    "def on_sample(sample, state):\n    value = " + "-" * 40 + "1\n    return 'wait'",
    "def on_sample(sample, state):\n" + "    value = 1\n" * 100 + "    return 'wait'",
    "def on_sample(sample, state):\n"
    + "".join(f"    state['key{i}'] = 1\n" for i in range(17))
    + "    return 'wait'",
    "def on_sample(sample, state):\n"
    + "".join(f"    value{i} = 1\n" for i in range(33))
    + "    return 'wait'",
])
def test_source_nesting_size_and_storage_are_bounded(source):
    with pytest.raises(rules.FastPolicyError) as error:
        rules._parse_rule(source, frozenset(), False)
    assert error.value.code == "invalid_rule"


def test_rule_reaches_the_per_sample_operation_budget_before_a_decision():
    operand = " or ".join(["False"] * 193)
    source = f"def on_sample(sample, state):\n    result = {operand}\n    return 'wait'"
    with rules.FastPolicyWorker(source) as worker:
        with pytest.raises(rules.FastPolicyError, match="operation budget") as error:
            worker.evaluate({})
        assert error.value.code == "rule_error"


@pytest.mark.parametrize("expression", [
    "32 * 9007199254740991",
    "1 / 0",
    "sample['field'] + 1",
    "sample['field'] > 1",
])
def test_arithmetic_errors_are_bounded_diagnostics_and_stop_the_worker(expression):
    source = f"def on_sample(sample, state):\n    value = {expression}\n    return 'wait'"
    with rules.FastPolicyWorker(source, ["field"]) as worker:
        with pytest.raises(rules.FastPolicyError) as error:
            worker.evaluate({})
        assert error.value.code == "rule_error"
        assert len(str(error.value)) < 128
        with pytest.raises(rules.FastPolicyError, match="closed"):
            worker.evaluate({})


@pytest.mark.parametrize("sample", [
    {"private": 1},
    {"field": [1]},
    {"field": {"data": 1}},
    {"field": math.inf},
    {"field": math.nan},
    {"field": 1 << 10000},
    {"field": "x" * 129},
])
def test_samples_reject_unsubscribed_and_non_scalar_data(sample):
    with rules.FastPolicyWorker("def on_sample(sample, state):\n    return 'wait'", ["field"]) as worker:
        with pytest.raises(rules.FastPolicyError) as error:
            worker.evaluate(sample)
        assert error.value.code == "invalid_sample"


def test_max_wire_size_supports_all_valid_unicode_scalar_fields():
    names = ["🙂" * 62 + f"{i:02}" for i in range(32)]
    sample = {name: "🙂" * 128 for name in names}
    with rules.FastPolicyWorker("def on_sample(sample, state):\n    return 'wait'", names) as worker:
        assert worker.evaluate(sample, timeout_s=1.0) == "wait"


def test_rgb_bounds_and_pixel_budget():
    with pytest.raises(rules.FastPolicyError) as error:
        rules.FastPolicyRgbFrame(2049, 1, b"")
    assert error.value.code == "invalid_sample"
    frame = rules.FastPolicyRgbFrame(65, 65, bytes(65 * 65 * 3))
    for expression, message in [
        ("roi_mean(0, 0, 65, 65, 0)", "pixel budget"),
        ("pixel(65, 0, 1)", "outside the frame"),
        ("pixel(0, 0, 3)", "channel"),
    ]:
        source = f"def on_sample(sample, state):\n    value = {expression}\n    return 'wait'"
        with rules.FastPolicyWorker(source, allow_rgb=True) as worker:
            with pytest.raises(rules.FastPolicyError, match=message) as error:
                worker.evaluate({}, rgb=frame)
            assert error.value.code == "rule_error"


def test_worker_cannot_receive_unsubscribed_rgb():
    frame = rules.FastPolicyRgbFrame(1, 1, bytes(3))
    with rules.FastPolicyWorker("def on_sample(sample, state):\n    return 'wait'") as worker:
        with pytest.raises(rules.FastPolicyError) as error:
            worker.evaluate({}, rgb=frame)
        assert error.value.code == "invalid_sample"
        assert worker.evaluate({}) == "wait"


def test_worker_watchdog_kills_a_process_blocking_large_request_writes(monkeypatch):
    spawn = subprocess.Popen

    def start_stuck_worker(args, **kwargs):
        return spawn([
            args[0], "-I", "-S", "-c",
            "import sys, time; sys.stdin.readline(); print('{\"ready\": true}', flush=True); time.sleep(10)",
        ], **kwargs)

    monkeypatch.setattr(rules.subprocess, "Popen", start_stuck_worker)
    frame = rules.FastPolicyRgbFrame(1024, 1024, bytes(1024 * 1024 * 3))
    with rules.FastPolicyWorker("def on_sample(sample, state):\n    return 'wait'", allow_rgb=True) as worker:
        started = time.monotonic()
        with pytest.raises(rules.FastPolicyError) as error:
            worker.evaluate({}, rgb=frame, timeout_s=0.05)
        assert error.value.code == "worker_timeout"
        assert time.monotonic() - started < 2
    assert worker._process.poll() is not None
