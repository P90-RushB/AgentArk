"""Host-side contract for one bounded, opt-in realtime Func delegation."""

from dataclasses import dataclass
from threading import Event
from typing import Callable
import math
import time

from agent_ark.ark_env.fast_policy_rules import FastPolicyError, FastPolicyRgbFrame, FastPolicyWorker, VISION_METADATA
from agent_ark.utils.parse_utils import render_tool_call_to_csharp, _tool_call_payload


FAST_POLICY_VERSION = 1
MAX_WAIT_SECONDS = 30.0
MAX_TAIL_SECONDS = 15.0
MAX_DELEGATIONS = 256
STALL_SECONDS = 5.0
RULE_SAMPLE_SECONDS = 0.12


@dataclass
class FastPolicyLease:
    generation: int
    epoch: str
    start_meta: dict
    start_extension: dict
    interval: float
    remaining: int
    command: dict | None = None
    sent: bool = False
    send_deadline: float = 0.0
    scope_revision: int | None = None
    subscription_id: int | None = None
    vision_only: bool = False
    program_camera: int | None = None
    on_interrupt: Callable[[], None] | None = None
    stop_requested: Event | None = None

    @property
    def version(self):
        return 2 if self.scope_revision is not None else FAST_POLICY_VERSION


class FastPolicyInterrupted(RuntimeError):
    """A concurrent reset/close invalidated the delegation without draining it."""

    def __init__(self, lease):
        super().__init__('fast policy delegation was interrupted by reset or close')
        self.receipt = {
            'version': lease.version, 'episode_epoch': lease.epoch,
            'status': 'interrupted', 'sent_to_unity': lease.sent,
            'command_seq': lease.command['command_seq'] if lease.command else None,
            'action_status': 'unknown' if lease.sent else 'not_sent',
        }


def _duration(value, minimum, maximum, *, inclusive=True):
    if type(value) not in (int, float) or not minimum <= value <= maximum or (not inclusive and value == minimum):
        raise ValueError(f'fast policy duration must be in {"[" if inclusive else "("}{minimum}, {maximum}]')
    return float(value)


def validate_policy_request(manifest, fields, camera_ids, wait_seconds, tail_seconds, *,
                            max_wait_seconds=MAX_WAIT_SECONDS):
    if not isinstance(fields, (list, tuple)) or len(fields) > len(manifest['fields']):
        raise ValueError('fast policy fields must be a list of advertised sensor names')
    if any(type(field) is not str or field not in manifest['fields'] for field in fields) or len(set(fields)) != len(fields):
        raise ValueError('fast policy fields contain an unknown or duplicate sensor name')
    if (not isinstance(camera_ids, (list, tuple)) or len(camera_ids) > 1
            or any(type(camera) is not int or camera not in manifest['cameras'] for camera in camera_ids)):
        raise ValueError('fast policy accepts at most one advertised camera')
    if manifest.get('input_mode') == 'vision_only' and (fields or len(camera_ids) != 1):
        raise ValueError('vision_only requires exactly one camera and no fields')
    return (
        tuple(fields), camera_ids[0] if camera_ids else None,
        _duration(wait_seconds, 0, max_wait_seconds, inclusive=False),
        _duration(tail_seconds, 0, MAX_TAIL_SECONDS),
    )


def validate_policy_action(action, manifest):
    if not isinstance(action, str) or len(action) > 8192 or not isinstance(manifest, dict):
        raise ValueError('fast policy requires one ordinary advertised Func action')
    name, arguments, payload = _tool_call_payload(action)
    if set(payload) - {'name', 'arguments'}:
        raise ValueError('fast policy Func action accepts only name and arguments')
    tool = next((item for item in manifest.get('tools', ()) if item.get('name') == name), None)
    if tool is None:
        raise ValueError('fast policy action was not advertised by the task')
    for spec in tool.get('arguments', ()):
        key = spec['name']
        if key not in arguments:
            continue
        value = arguments[key]
        kind = str(spec.get('type', '')).lower()
        if kind in ('boolean', 'bool'):
            correct = type(value) is bool
        elif kind in ('integer', 'int', 'int32', 'long', 'int64'):
            correct = type(value) is int and -(2**63) <= value < 2**63
        elif kind in ('number', 'float', 'float32', 'single', 'double'):
            correct = type(value) in (float, int) and -3.402e38 <= value <= 3.402e38
        elif kind in ('string', 'str', 'enum'):
            correct = type(value) is str and len(value) <= 4096
        else:
            correct = False
        if not correct:
            raise ValueError(f'fast policy action argument {key} does not match its advertised scalar type')
    render_tool_call_to_csharp(action, manifest)
    return name


def pack_rgb(observations, index):
    if index is None:
        return None
    cameras = next(iter(observations.values()), {}).get('vis') or []
    if index >= len(cameras) or not cameras[index]:
        return None
    original = cameras[index][-1]
    if not 1 <= original.width <= 2048 or not 1 <= original.height <= 2048:
        return None
    image = original.convert('RGB')
    return FastPolicyRgbFrame(image.width, image.height, image.tobytes())


def scope_rejection(lease, extension, *, require_subscription=True):
    if lease.version == 1:
        return None
    scope = extension or {}
    if scope.get('scope_id') is None or scope.get('scope_revision') != lease.scope_revision:
        return 'rejected_scope'
    if lease.program_camera is not None:
        # Recheck the actual contract at sample, schedule and send time. A
        # changed scope without its required revision bump is also invalid.
        if (type(scope.get('scope_revision')) is not int or scope.get('version') != 2
                or scope['scope_id'] != lease.start_extension['scope_id']
                or scope.get('actions') != lease.start_extension['actions']):
            return 'rejected_scope'
        if (scope.get('fields') != {} or scope.get('values') != {}
                or scope.get('camera_ids') != lease.start_extension['camera_ids']
                or (require_subscription and (
                    type(scope.get('camera_id')) is not int or scope['camera_id'] != lease.program_camera
                    or type(scope.get('subscription_id')) is not int))):
            return 'rejected_subscription'
    if not scope.get('ready'):
        return 'rejected_not_ready'
    if require_subscription and scope.get('subscription_id') != lease.subscription_id:
        return 'rejected_subscription'
    return None


def _command_state(lease, meta, extension, receipt):
    if lease.command is None:
        return None
    sequence = lease.command['command_seq']
    if meta.get('last_applied_command_seq') == sequence:
        receipt['applied_tick'] = meta.get('last_applied_command_tick')
        receipt['applied_sim_time'] = meta.get('last_applied_command_time')
    if extension.get('dispatch_seq') == sequence and extension.get('dispatch') == 'dispatched':
        receipt['dispatch_tick'] = extension.get('dispatch_tick')
        receipt['dispatch_sim_time'] = extension.get('dispatch_sim_time')
    if extension.get('completed_seq') == sequence:
        receipt['completion_tick'] = extension.get('completion_tick')
        receipt['completion_sim_time'] = extension.get('completion_sim_time')
        return extension.get('completion')
    if meta.get('last_command_seq') == sequence:
        status = meta.get('command_status', '')
        if status.startswith('rejected_'):
            return status
    if extension.get('dispatch_seq') == sequence and extension.get('dispatch') == 'failed':
        return 'dispatch_failed'
    return None


def execute_policy(owner, lease, actions, source, fields, camera, wait_seconds, tail_seconds, *,
                   worker_type=FastPolicyWorker, wall_deadline=None):
    """Run the rule outside the Unity owner, then use that owner's single command slot."""
    start = lease.start_meta
    sequence = start['observation_seq']
    receipt = {
        'version': lease.version, 'episode_epoch': lease.epoch,
        'started_sim_time': start['simulation_time'], 'samples': 0, 'remaining_delegations': lease.remaining,
    }
    if start.get('terminal'):
        return dict(receipt, status='terminal')
    if lease.remaining < 0:
        return dict(receipt, status='delegation_budget')
    if lease.start_extension.get('action_open'):
        return dict(receipt, status='rejected_busy')
    if lease.stop_requested is not None and lease.stop_requested.is_set():
        return dict(receipt, status='background_stopped')

    cutoff = start['simulation_time'] + wait_seconds
    if wall_deadline is None:
        wall_deadline = time.monotonic() + (wait_seconds + tail_seconds + 10.0) * 3.0
    options = {'sensor_names': fields, 'allow_rgb': camera is not None}
    if lease.vision_only:
        options.update(sensor_names=VISION_METADATA, vision_only=True)
        receipt.update(input_mode='vision_only', camera_id=camera, skipped=0, missing_frames=0)
        last_frame = sequence
    try:
        with worker_type(source, **options) as rule:
            while True:
                if lease.stop_requested is not None and lease.stop_requested.is_set():
                    return dict(receipt, status='background_stopped')
                if time.monotonic() >= wall_deadline:
                    return dict(receipt, status='wall_timeout')
                read = owner.read_fast_snapshot(lease, sequence, min(wall_deadline, time.monotonic() + STALL_SECONDS))
                if lease.stop_requested is not None and lease.stop_requested.is_set():
                    return dict(receipt, status='background_stopped')
                if read is None:
                    return dict(receipt, status='observation_stalled')
                observations, meta, extension = read
                sequence = meta['observation_seq']
                if meta.get('terminal'):
                    return dict(receipt, status='terminal')
                if meta['simulation_time'] >= cutoff:
                    return dict(receipt, status='no_trigger')
                if lease.version == 2:
                    rejection = scope_rejection(lease, extension, require_subscription=False)
                    if rejection:
                        return dict(receipt, status=rejection)
                    if extension.get('subscription_id') != lease.subscription_id:
                        continue
                    if extension.get('camera_id') != camera:
                        return dict(receipt, status='rejected_subscription')
                if extension.get('sample_valid') is False:
                    continue
                if lease.vision_only:
                    declared = extension.get('camera_ids')
                    if (extension.get('fields') != {} or extension.get('values') != {}
                            or not isinstance(declared, list) or any(type(i) is not int for i in declared)
                            or declared != lease.start_extension.get('camera_ids') or camera not in declared
                            or (lease.version == 2 and type(extension.get('camera_id')) is not int)):
                        return dict(receipt, status='rejected_subscription')
                    rgb = pack_rgb(observations, camera)
                    if rgb is None:
                        receipt['missing_frames'] += 1
                        continue
                    skipped = sequence - last_frame - 1
                    receipt['skipped'] += skipped
                    last_frame = sequence
                    sample = {'seq': sequence, 'time_s': meta['simulation_time'], 'skipped': skipped}
                else:
                    values = extension.get('values', {})
                    sample = {name: values.get(name) for name in fields}
                    rgb = pack_rgb(observations, camera)
                receipt['samples'] += 1
                decision = rule.evaluate(sample, rgb=rgb, timeout_s=RULE_SAMPLE_SECONDS)
                if decision == 'finish':
                    return dict(receipt, status='finished_without_action')
                if decision == 'trigger':
                    break
    except FastPolicyError as exc:
        return dict(receipt, status=exc.code)

    fixed_delta = extension['fixed_delta_seconds']
    maximum = extension['max_deadline_ticks']
    # Keep the trigger fresh even if policy execution or the following exchange is delayed.
    freshness = min(maximum, max(1, math.ceil(lease.interval * 2 / fixed_delta)))
    deadline_tick = min(meta['simulation_tick'] + freshness,
                        meta['simulation_tick'] + math.ceil((cutoff - meta['simulation_time']) / fixed_delta))
    if lease.program_camera is not None:
        # Never round a sub-tick program budget up past its dispatch window.
        deadline_tick = min(deadline_tick, meta['simulation_tick'] +
                            math.floor((cutoff - meta['simulation_time']) / fixed_delta + 1e-7))
    receipt.update(trigger_seq=sequence, trigger_tick=meta['simulation_tick'], trigger_sim_time=meta['simulation_time'])
    status = owner.schedule_fast_action(lease, actions, sequence, deadline_tick,
                                        min(wall_deadline, time.monotonic() + max(0.25, lease.interval * 2)))
    if status:
        return dict(receipt, status=status)
    receipt['command_seq'] = lease.command['command_seq']
    # Never use a game outcome as a release condition. The observation tail starts
    # after the correlated action boundary and is driven only by the sim clock.
    boundary = None
    while True:
        status = _command_state(lease, meta, extension, receipt)
        if meta.get('terminal'):
            return dict(receipt, status='terminal', action_status=status)
        if status and status != 'completed':
            return dict(receipt, status=status)
        if status == 'completed' and boundary is None:
            boundary = extension.get('completion_sim_time', meta['simulation_time']) + tail_seconds
        if boundary is not None and meta['simulation_time'] >= boundary - 1e-7:
            return dict(receipt, status='completed')
        if time.monotonic() >= wall_deadline:
            if boundary is not None:
                return dict(receipt, status='wall_timeout', action_status='completed')
            return dict(receipt, status='action_in_flight' if lease.sent else 'wall_timeout')
        read = owner.read_fast_snapshot(lease, sequence, min(wall_deadline, time.monotonic() + STALL_SECONDS))
        if read is None:
            if boundary is not None:
                return dict(receipt, status='observation_stalled', action_status='completed')
            return dict(receipt, status='action_in_flight' if lease.sent else 'observation_stalled')
        _, meta, extension = read
        sequence = meta['observation_seq']
        if not lease.sent:
            rejection = scope_rejection(lease, extension)
            if rejection:
                return dict(receipt, status=rejection)
            if meta['simulation_tick'] > deadline_tick or time.monotonic() >= lease.send_deadline:
                return dict(receipt, status='rejected_expired')
