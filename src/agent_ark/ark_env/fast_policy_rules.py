"""Interpret one bounded, Python-shaped fast policy in a supervised worker."""

import ast
import json
import math
import operator
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


FastPolicyDecision = Literal["wait", "trigger", "finish"]
FastPolicyScalar = int | float | bool | str | None
VISION_METADATA = ("seq", "time_s", "skipped")

_DECISIONS = frozenset(("wait", "trigger", "finish"))
_RGB_NAMES = frozenset(("rgb_width", "rgb_height"))
_BUILTINS = {"abs": 1, "pixel": 3, "roi_mean": 5}
_RESERVED_NAMES = {"sample", "state", *_BUILTINS, *_RGB_NAMES}
_ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
}

_MAX_SOURCE_BYTES = 4096
_MAX_AST_NODES = 384
_MAX_AST_DEPTH = 32
_MAX_OPERATIONS = 192
_MAX_LOCAL_NAMES = 32
_MAX_STATE_KEYS = 16
_MAX_SENSOR_NAMES = 32
_MAX_NAME_LENGTH = 64
_MAX_STRING_LENGTH = 128
_MAX_NUMBER = (1 << 53) - 1
_MAX_RGB_SIDE = 2048
_MAX_RGB_PIXELS_READ = 4096
_MAX_DETECTION_PIXELS = 2_097_152
_MAX_DETECTION_RUNS = 16_384
_MAX_REQUEST_BYTES = 98304
_MAX_RESPONSE_BYTES = 1024


class FastPolicyError(ValueError):
    """A stable, bounded diagnostic suitable for a fast-policy receipt."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class FastPolicyRgbFrame:
    """One packed RGB image with row-major bytes and origin at the top left."""

    width: int
    height: int
    data: bytes

    def __post_init__(self):
        if (
            type(self.width) is not int or not 1 <= self.width <= _MAX_RGB_SIDE
            or type(self.height) is not int or not 1 <= self.height <= _MAX_RGB_SIDE
            or type(self.data) is not bytes or len(self.data) != self.width * self.height * 3
        ):
            raise FastPolicyError("invalid_sample", "RGB must be packed bytes, with each dimension from 1 to 2048.")


def _source_size_is_valid(source):
    if type(source) is not str or len(source) > _MAX_SOURCE_BYTES:
        return False
    try:
        return len(source.encode("utf-8")) <= _MAX_SOURCE_BYTES
    except UnicodeEncodeError:
        return False


def _valid_scalar(value):
    if type(value) is int:
        return -_MAX_NUMBER <= value <= _MAX_NUMBER
    if type(value) is float:
        return math.isfinite(value) and -_MAX_NUMBER <= value <= _MAX_NUMBER
    if type(value) is str:
        return len(value) <= _MAX_STRING_LENGTH
    return value is None or type(value) is bool


def _valid_key(name):
    return type(name) is str and 0 < len(name) <= _MAX_NAME_LENGTH and name.isprintable()


def _valid_local(name):
    return _valid_key(name) and name not in _RESERVED_NAMES


def _rule_error(message):
    return FastPolicyError("invalid_rule", message)


def _parse_rule(source, sensor_names, allow_rgb, *, vision_only=False):
    if not _source_size_is_valid(source):
        raise _rule_error("Rule source must be valid UTF-8 and fit within 4096 bytes.")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        raise _rule_error("Rule syntax is invalid.") from None

    pending = [(tree, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > _MAX_AST_NODES or depth > _MAX_AST_DEPTH:
            raise _rule_error("Rule syntax exceeds the size or nesting limit.")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise _rule_error("Provide exactly one def on_sample(sample, state).")
    function = tree.body[0]
    signature = function.args
    if (
        function.name != "on_sample" or function.decorator_list or function.returns
        or signature.posonlyargs or signature.vararg or signature.kwarg
        or signature.kwonlyargs or signature.defaults
        or [arg.arg for arg in signature.args] != ["sample", "state"]
        or any(arg.annotation for arg in signature.args)
    ):
        raise _rule_error("Provide exactly one def on_sample(sample, state).")

    validator = _RuleValidator(sensor_names, allow_rgb, vision_only)
    if not validator.block(function.body):
        raise _rule_error("Every path must return 'wait', 'trigger', or 'finish'.")
    if validator.read_locals - validator.local_names:
        raise _rule_error("Rules can read only declared local variables.")
    if len(validator.local_names) > _MAX_LOCAL_NAMES or len(validator.state_keys) > _MAX_STATE_KEYS:
        raise _rule_error("Rule exceeds the limit of 32 local variables or 16 state keys.")
    return function.body


class _RuleValidator:
    def __init__(self, sensor_names, allow_rgb, vision_only):
        self.sensor_names = sensor_names
        self.allow_rgb = allow_rgb
        self.vision_only = vision_only
        self.local_names = set()
        self.read_locals = set()
        self.state_keys = set()

    def block(self, statements):
        always_returns = False
        for node in statements:
            if isinstance(node, ast.Return):
                if (
                    not isinstance(node.value, ast.Constant)
                    or type(node.value.value) is not str or node.value.value not in _DECISIONS
                ):
                    raise _rule_error("Return one of 'wait', 'trigger', or 'finish' as a literal.")
                always_returns = True
            elif isinstance(node, ast.If):
                self.expression(node.test)
                then_returns = self.block(node.body)
                else_returns = self.block(node.orelse)
                always_returns = always_returns or (then_returns and else_returns)
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if (isinstance(target, ast.Name) and _valid_local(target.id)
                        and not (self.vision_only and target.id == "rgb_blob")):
                    self.local_names.add(target.id)
                elif isinstance(target, ast.Subscript):
                    self.subscription(target, write=True)
                else:
                    raise _rule_error("Assign to one local variable or one state key.")
                self.expression(node.value)
            else:
                raise _rule_error("Only assignment, if and return statements are allowed.")
        return always_returns

    def subscription(self, node, *, write=False):
        if (
            not isinstance(node.value, ast.Name) or node.value.id not in ("sample", "state")
            or not isinstance(node.slice, ast.Constant) or not _valid_key(node.slice.value)
        ):
            raise _rule_error("Use a literal string to read sample or access state.")
        key = node.slice.value
        if node.value.id == "state":
            self.state_keys.add(key)
        elif write or key not in self.sensor_names:
            raise _rule_error("Sample fields are read-only and must be subscribed.")

    def expression(self, node):
        if isinstance(node, ast.Constant) and _valid_scalar(node.value):
            return
        if isinstance(node, ast.Name):
            if node.id in _RGB_NAMES and self.allow_rgb:
                return
            if _valid_local(node.id):
                self.read_locals.add(node.id)
                return
        if isinstance(node, ast.Subscript):
            self.subscription(node)
            return
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            self.expression(node.left)
            self.expression(node.right)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
            self.expression(node.operand)
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for value in node.values:
                self.expression(value)
            return
        if isinstance(node, ast.Compare):
            self.expression(node.left)
            left = node.left
            for operation, right in zip(node.ops, node.comparators):
                if type(operation) not in _COMPARISONS:
                    raise _rule_error("This comparison operator is unavailable.")
                if isinstance(operation, (ast.Is, ast.IsNot)) and not (
                    _identity_literal(left) or _identity_literal(right)
                ):
                    raise _rule_error("'is' comparisons require a literal None, True, or False.")
                self.expression(right)
                left = right
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            arity = 11 if self.vision_only and name == "rgb_blob" else _BUILTINS.get(name)
            if arity and (name == "abs" or self.allow_rgb):
                if node.keywords or len(node.args) != arity:
                    raise _rule_error("Use the required positional arguments for policy functions.")
                for arg in node.args:
                    self.expression(arg)
                return
        raise _rule_error("An expression, constant, or function is outside the policy subset.")


def _identity_literal(node):
    return isinstance(node, ast.Constant) and (node.value is None or type(node.value) is bool)


def _numeric(value):
    if type(value) not in (int, float):
        raise FastPolicyError("rule_error", "Arithmetic requires numeric values.")
    return value


class _RuleEvaluation:
    def __init__(self, sample, state, rgb, detector=None):
        self.sample = sample
        self.state = state
        self.rgb = rgb
        self.locals = {
            "rgb_width": rgb.width if rgb else 0,
            "rgb_height": rgb.height if rgb else 0,
        }
        self.operations = _MAX_OPERATIONS
        self.remaining_pixels = _MAX_RGB_PIXELS_READ
        self.detector = detector
        self.blobs = {}
        self.detection_pixels = _MAX_DETECTION_PIXELS

    def charge(self):
        self.operations -= 1
        if self.operations < 0:
            raise FastPolicyError("rule_error", "The rule exceeded its operation budget.")

    def block(self, statements):
        for node in statements:
            self.charge()
            if isinstance(node, ast.Return):
                return node.value.value
            if isinstance(node, ast.If):
                result = self.block(node.body if self.expression(node.test) else node.orelse)
                if result is not None:
                    return result
            else:
                target = node.targets[0]
                value = self.expression(node.value)
                if isinstance(target, ast.Name):
                    self.locals[target.id] = value
                else:
                    self.state[target.slice.value] = value
        return None

    def expression(self, node):
        self.charge()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.locals:
                raise FastPolicyError("rule_error", "A local variable was read before assignment.")
            return self.locals[node.id]
        if isinstance(node, ast.Subscript):
            values = self.sample if node.value.id == "sample" else self.state
            return values.get(node.slice.value)
        if isinstance(node, ast.BinOp):
            left = _numeric(self.expression(node.left))
            right = _numeric(self.expression(node.right))
            result = _ARITHMETIC[type(node.op)](left, right)
            if not _valid_scalar(result):
                raise FastPolicyError("rule_error", "An arithmetic result exceeded the numeric range.")
            return result
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            return -_numeric(value) if isinstance(node.op, ast.USub) else _numeric(value)
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            for operand in node.values:
                value = self.expression(operand)
                if bool(value) != is_and:
                    break
            return value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left)
            for operation, operand in zip(node.ops, node.comparators):
                right = self.expression(operand)
                if not _COMPARISONS[type(operation)](left, right):
                    return False
                left = right
            return True
        args = [self.expression(arg) for arg in node.args]
        if node.func.id == "abs":
            return abs(_numeric(args[0]))
        if node.func.id == "pixel":
            x, y, channel = args
            return self.rgb_mean(x, y, 1, 1, channel)
        if node.func.id == "rgb_blob":
            return self.rgb_blob(*args)
        return self.rgb_mean(*args)

    def rgb_blob(self, metric, x, y, width, height, *bounds):
        if (self.rgb is None or self.detector is None or metric not in ("area", "cx", "cy", "count")
                or any(type(v) is not int for v in (x, y, width, height, *bounds))
                or min(x, y) < 0 or min(width, height) < 1
                or x + width > self.rgb.width or y + height > self.rgb.height
                or any(not 0 <= low <= high <= 255 for low, high in zip(bounds[:3], bounds[3:]))):
            raise FastPolicyError("rule_error", "Invalid rgb_blob metric, rectangle or RGB range.")
        key = (x, y, width, height, bounds)
        if key not in self.blobs:
            self.detection_pixels -= width * height
            if self.detection_pixels < 0:
                raise FastPolicyError("rule_error", "The rule exceeded its detection pixel budget.")
            self.blobs[key] = self.detector.measure(self.rgb, x, y, width, height, bounds)
        return self.blobs[key][metric]

    def rgb_mean(self, x, y, width, height, channel):
        if (
            any(type(value) is not int for value in (x, y, width, height, channel))
            or min(x, y) < 0 or min(width, height) < 1 or not 0 <= channel <= 2
        ):
            raise FastPolicyError("rule_error", "RGB reads require integer coordinates, sizes, and channel 0, 1, or 2.")
        if self.rgb is None:
            return None
        if x + width > self.rgb.width or y + height > self.rgb.height:
            raise FastPolicyError("rule_error", "RGB read falls outside the frame.")
        area = width * height
        self.remaining_pixels -= area
        if self.remaining_pixels < 0:
            raise FastPolicyError("rule_error", "The rule exceeded its RGB pixel budget.")
        stride = self.rgb.width * 3
        start = y * stride + x * 3 + channel
        if area == 1:
            return self.rgb.data[start]
        total = sum(
            sum(self.rgb.data[row:row + width * 3:3])
            for row in range(start, start + height * stride, stride)
        )
        return total / area


def _largest_run_component(np, edges):
    """Label horizontal runs by first pixel. Diagonal neighbours also touch."""
    stride = edges.shape[1]
    indexes = np.flatnonzero(edges)
    starts, stops = indexes[::2], indexes[1::2]
    parents = list(range(len(starts)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # One extra column between rows prevents wrap-around at the frame edges.
    # Stops are exclusive. Sweep the preceding row once in raster order.
    left, right = starts.tolist(), stops.tolist()
    previous = 0
    for i in range(len(parents)):
        while right[previous] < left[i] - stride:
            previous += 1
        j = previous
        while left[j] <= right[i] - stride:
            a, b = root(i), root(j)
            parents[max(a, b)] = min(a, b)
            j += 1

    labels = np.array([root(i) for i in range(len(parents))])
    lengths = stops - starts
    label = np.bincount(labels, weights=lengths).argmax()
    selected = labels == label
    sizes = lengths[selected]
    rows, columns = np.divmod(starts[selected], stride)
    area = int(sizes.sum())
    cx = float(((columns + (sizes - 1) / 2) * sizes).sum() / area)
    cy = float((rows * sizes).sum() / area)
    return area, cx, cy


class _BlobDetector:
    """Trusted image operators only. No array or module enters the rule language."""

    def __init__(self):
        import numpy as np

        try:
            import cv2
        except (ImportError, OSError):
            cv2 = None
        self.np = np
        self.cv = cv2 if (hasattr(cv2, "connectedComponentsWithStatsWithAlgorithm")
                          and hasattr(cv2, "CCL_SAUF")) else None

    def measure(self, frame, x, y, width, height, bounds):
        np, cv = self.np, self.cv
        image = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        roi = image[y:y + height, x:x + width]
        if cv is not None:
            mask = cv.inRange(roi, bounds[:3], bounds[3:])
        else:
            mask = np.ones((height, width), dtype=bool)
            for channel in range(3):
                mask &= roi[:, :, channel] >= bounds[channel]
                mask &= roi[:, :, channel] <= bounds[channel + 3]
        count = int(np.count_nonzero(mask))
        if not count:
            return {"count": 0, "area": 0, "cx": None, "cy": None}

        # Bound component storage and work on noisy masks before labelling.
        edges = np.empty((height, width + 1), dtype=bool)
        edges[:, 0], edges[:, -1] = mask[:, 0], mask[:, -1]
        np.not_equal(mask[:, :-1], mask[:, 1:], out=edges[:, 1:-1])
        if np.count_nonzero(edges) > 2 * _MAX_DETECTION_RUNS:
            raise FastPolicyError("rule_error", "Too many color runs. Use a smaller rectangle or narrower RGB range.")
        if cv is None:
            area, cx, cy = _largest_run_component(np, edges)
        else:
            # SAUF numbers labels in row-major order, including when areas tie.
            _, _, stats, centers = cv.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv.CV_32S, cv.CCL_SAUF)
            label = 1 + stats[1:, cv.CC_STAT_AREA].argmax()
            area = int(stats[label, cv.CC_STAT_AREA])
            cx, cy = map(float, centers[label])
        return {"count": count, "area": area, "cx": x + cx, "cy": y + cy}


def _read_message(stream, limit):
    line = stream.readline(limit + 1)
    if not line or len(line) > limit or not line.endswith(b"\n"):
        raise EOFError("Policy pipe message is missing or oversized.")
    return json.loads(line)


def _write_message(stream, message):
    stream.write(json.dumps(message, ensure_ascii=True, allow_nan=False).encode("ascii") + b"\n")


def _worker_main():
    source = sys.stdin.buffer
    sink = sys.stdout.buffer
    state = {}
    try:
        rule, sensor_names, allow_rgb, vision_paths = _read_message(source, _MAX_REQUEST_BYTES)
        statements = _parse_rule(rule, frozenset(sensor_names), allow_rgb, vision_only=vision_paths is not None)
        detector = None
        if vision_paths is not None and any(
            isinstance(node, ast.Call) and node.func.id == "rgb_blob"
            for statement in statements for node in ast.walk(statement)
        ):
            # -I -S skips site hooks, editable installs, user site and PYTHONPATH.
            # Only use the host interpreter's install roots, never a model path.
            sys.path.extend(vision_paths)
            detector = _BlobDetector()
            if detector.cv is not None:
                detector.cv.setNumThreads(1)
        _write_message(sink, {"ready": True})
        sink.flush()
        while True:
            sample, width, height = _read_message(source, _MAX_REQUEST_BYTES)
            rgb = None
            if width or height:
                if not allow_rgb or not (1 <= width <= _MAX_RGB_SIDE and 1 <= height <= _MAX_RGB_SIDE):
                    raise FastPolicyError("invalid_sample", "RGB is unavailable or oversized.")
                rgb = FastPolicyRgbFrame(width, height, source.read(width * height * 3))
            decision = _RuleEvaluation(sample, state, rgb, detector).block(statements)
            _write_message(sink, {"decision": decision})
            sink.flush()
    except EOFError:
        return
    except FastPolicyError as error:
        response = {"code": error.code, "message": str(error)}
    except (ArithmeticError, TypeError):
        response = {"code": "rule_error", "message": "Rule arithmetic or comparison failed on this sample."}
    except Exception:
        response = {"code": "worker_error", "message": "The policy worker could not process the request."}
    _write_message(sink, response)
    sink.flush()


def _vision_worker_env():
    """Don't pass model credentials or user-defined Python/native search paths."""
    env = {
        "PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    for name in ("TEMP", "TMP", "TMPDIR"):
        if name in os.environ:
            env[name] = os.environ[name]
    if os.name == "nt":
        system = os.environ["SystemRoot"]
        prefix = Path(sys.prefix)
        env.update(SystemRoot=system, WINDIR=system)
        env["PATH"] = os.pathsep.join(map(str, (
            prefix, prefix / "DLLs", prefix / "Library" / "bin", Path(system) / "System32", system,
        )))
    return env


class FastPolicyWorker:
    """Keep a policy and its scalar state in a dedicated interpreter process.

    The rule can see only subscribed scalar values and optional RGB samples.
    Vision-only rules require one packed image plus seq, time_s and skipped.
    The child sends a decision or a fixed diagnostic over a bounded pipe.
    """

    def __init__(self, source, sensor_names=(), *, allow_rgb=False, vision_only=False, startup_timeout_s=5.0):
        if not _source_size_is_valid(source):
            raise _rule_error("Rule source must be valid UTF-8 and fit within 4096 bytes.")
        if not isinstance(sensor_names, (tuple, list, set, frozenset)) or len(sensor_names) > _MAX_SENSOR_NAMES:
            raise _rule_error("Subscribe to at most 32 named sensor fields.")
        if any(not _valid_key(name) for name in sensor_names) or len(set(sensor_names)) != len(sensor_names):
            raise _rule_error("Sensor names must be unique, printable strings of at most 64 characters.")
        if type(allow_rgb) is not bool:
            raise _rule_error("Select RGB access with a boolean.")
        self._sensor_names = frozenset(sensor_names)
        self._allow_rgb = allow_rgb
        if type(vision_only) is not bool or (vision_only and (
                not allow_rgb or self._sensor_names != frozenset(VISION_METADATA))):
            raise _rule_error("Vision-only rules require RGB and exactly seq, time_s and skipped.")
        self._vision_only = vision_only
        vision_paths = None
        if vision_only:
            import sysconfig

            paths = sysconfig.get_paths()
            vision_paths = sorted({paths["purelib"], paths["platlib"]})
        self._start(
            [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--worker"],
            (source, sorted(self._sensor_names), allow_rgb, vision_paths), startup_timeout_s,
            env=_vision_worker_env() if vision_only else None,
        )

    def _start(self, command, setup, startup_timeout_s, *, on_started=None, **options):
        """One outstanding binary sample and a bounded JSON reply, also used by vision programs."""
        self._requests = queue.SimpleQueue()
        self._request_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        deadline = self._deadline(startup_timeout_s)
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                **options,
            )
        except OSError:
            raise FastPolicyError("worker_error", "Could not start the policy worker.") from None
        self._io_thread = threading.Thread(target=self._exchange, name="AgentArk fast-policy pipe", daemon=True)
        try:
            self._before_setup()
            self._io_thread.start()
            if on_started is not None:
                on_started(self)
            response = self._request(setup, b"", deadline)
            if response != {"ready": True}:
                raise FastPolicyError("worker_error", "The policy worker did not acknowledge setup.")
        except BaseException:
            self._stop()
            if self._io_thread.ident is None:
                self._process.stdin.close()
                self._process.stdout.close()
                self._process.wait()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    @staticmethod
    def _deadline(timeout_s):
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= 60:
            raise FastPolicyError("worker_error", "Supply a finite positive worker timeout of at most 60 seconds.")
        return time.monotonic() + timeout_s

    def evaluate(
        self,
        values: Mapping[str, FastPolicyScalar],
        *,
        rgb: FastPolicyRgbFrame | None = None,
        timeout_s: float = 0.1,
    ) -> FastPolicyDecision:
        deadline = self._deadline(timeout_s)
        if not isinstance(values, Mapping) or len(values) > len(self._sensor_names):
            raise FastPolicyError("invalid_sample", "Sample must contain only subscribed scalar fields.")
        sample = {}
        for key, value in values.items():
            if type(key) is not str or key not in self._sensor_names or not _valid_scalar(value):
                raise FastPolicyError("invalid_sample", "Sample must contain only subscribed scalar fields.")
            sample[key] = value
        if self._vision_only and (
            rgb is None or type(sample.get("seq")) is not int or sample["seq"] < 0
            or type(sample.get("time_s")) not in (int, float) or sample["time_s"] < 0
            or type(sample.get("skipped")) is not int or sample["skipped"] < 0
        ):
            raise FastPolicyError("invalid_sample", "A vision-only sample requires an RGB frame and valid timing.")
        if rgb is not None:
            if not self._allow_rgb or type(rgb) is not FastPolicyRgbFrame:
                raise FastPolicyError("invalid_sample", "RGB requires a subscribed packed frame.")
            request = (sample, rgb.width, rgb.height)
            data = rgb.data
        else:
            request = (sample, 0, 0)
            data = b""
        return self._decision(self._request(request, data, deadline))

    def _decision(self, response):
        decision = response.get("decision")
        if type(decision) is str and decision in _DECISIONS and len(response) == 1:
            return decision
        self._stop()
        raise FastPolicyError("worker_error", "The policy worker returned an invalid decision.")

    def _request(self, request, data, deadline):
        if not self._request_lock.acquire(blocking=False):
            raise FastPolicyError("worker_error", "The policy worker already has a request in progress.")
        try:
            result = queue.SimpleQueue()
            with self._close_lock:
                if self._closed:
                    raise FastPolicyError("worker_error", "The policy worker is closed.")
                self._requests.put((request, data, result))
            try:
                response = result.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                response = None
            if time.monotonic() >= deadline or response is None:
                self._stop()
                raise FastPolicyError("worker_timeout", "The policy worker exceeded its wall-clock deadline.")
            if "code" in response:
                self._stop()
                raise FastPolicyError(response["code"], response["message"])
            return response
        finally:
            self._request_lock.release()

    def _before_setup(self):
        pass

    def _read_response(self):
        return _read_message(self._process.stdout, _MAX_RESPONSE_BYTES)

    def _exchange(self):
        try:
            while True:
                exchange = self._requests.get()
                if exchange is None:
                    return
                request, data, result = exchange
                try:
                    _write_message(self._process.stdin, request)
                    if data:
                        self._process.stdin.write(data)
                    self._process.stdin.flush()
                    response = self._read_response()
                    if type(response) is not dict:
                        raise ValueError("Invalid worker reply.")
                except (OSError, EOFError, ValueError, RecursionError):
                    response = {"code": "worker_error", "message": "The policy worker connection closed."}
                result.put(response)
        finally:
            try:
                self._process.stdin.close()
            except OSError:
                pass
            finally:
                self._process.stdout.close()
                self._process.wait()

    def _kill(self):
        self._process.kill()

    def _stop(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._requests.put(None)
            try:
                self._kill()
            except ProcessLookupError:
                pass

    def close(self):
        self._stop()
        self._io_thread.join(timeout=0.25)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker_main()
