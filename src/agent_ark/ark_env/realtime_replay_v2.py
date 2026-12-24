"""Fast-policy realtime replay tape, independent of Unity's wire protocol version."""

from copy import deepcopy
import json
from math import isfinite

from .realtime_replay import clock


_MAX_EVENTS = 262_144
_MAX_BYTES = 128 * 1024 * 1024
_MAX_ACTION_BYTES = 512 * 1024
_STATE_FIELDS = (
    'protocol_version', 'simulation_tick', 'observation_seq', 'simulation_time',
    'logical_actions', 'last_command_seq', 'last_applied_command_seq',
    'last_command_observation_seq', 'last_applied_command_tick', 'last_applied_command_time',
    'command_status', 'terminal', 'terminal_reward', 'truncated', 'terminal_origin', 'unity_terminal',
    'submitted_command_seq', 'based_on_observation_seq', 'action_applied', 'action_rejected',
)
_FAST_FIELDS = (
    'version', 'fixed_delta_seconds', 'max_deadline_ticks', 'scope_id', 'scope_revision', 'ready',
    'camera_ids', 'actions', 'camera_id', 'subscription_id', 'sample_valid', 'action_open',
    'dispatch_seq', 'dispatch', 'dispatch_tick', 'dispatch_sim_time',
    'completed_seq', 'completion', 'completion_tick', 'completion_sim_time',
)


def playback_state(meta, extension):
    """Keep Player acknowledgement data without images, sensor values or wall clocks."""
    return {
        'realtime': {key: meta[key] for key in _STATE_FIELDS if key in meta},
        'fast': ({key: deepcopy(extension[key]) for key in _FAST_FIELDS if key in extension}
                 if extension is not None else None),
    }


def _seat_mapping(values, seat):
    result = {'0': deepcopy(values[seat])} if seat in values else {}
    if '__all__' in values:
        result['__all__'] = values['__all__']
    return result


def playback_outcome(result, seat):
    _, reward, done, info = result
    return {
        'reward': _seat_mapping(reward, seat),
        'done': _seat_mapping(done, seat),
        'truncated': _seat_mapping(info.get('truncated', {}), seat),
        'func_render_errors': _seat_mapping(info.get('func_render_errors', {}), seat),
    }


def command_for_tape(command, seat):
    data = {key: deepcopy(value) for key, value in command.items() if key != 'episode_epoch'}
    if 'actions' in data:
        data['actions'] = _seat_mapping(data['actions'], seat)
    if 'fast_policy_subscription' in data:
        data['fast_policy_subscription'].pop('episode_epoch', None)
    return data


def command_from_tape(data, seat, epoch):
    command = deepcopy(data)
    if 'actions' in command:
        command['episode_epoch'] = epoch
        command['actions'] = actions_from_tape(command['actions'], seat)
    if 'fast_policy_subscription' in command:
        command['fast_policy_subscription']['episode_epoch'] = epoch
    return command


def actions_from_tape(actions, seat):
    return {seat: actions['0']} if '0' in actions else {}


def actions_for_tape(actions, seat):
    return _seat_mapping(actions or {}, seat)


def _counter(value):
    return type(value) is int and 0 <= value <= 9007199254740991


def _positive(value):
    return _counter(value) and value > 0


def _clock(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(map(_counter, value)):
        raise ValueError('Realtime replay v2 requires a fixed tick and observation sequence')
    return tuple(value)


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _actions(value):
    return (isinstance(value, dict) and set(value) <= {'0'}
            and all(action is None or isinstance(action, str)
                    and len(action.encode('utf-8')) <= _MAX_ACTION_BYTES for action in value.values()))


def _validate_wire(command, version, clock_before, previous_seq):
    if not isinstance(command, dict) or not command or set(command) - {
        'protocol_version', 'command_seq', 'observation_seq', 'actions', 'deadline_tick',
        'scope_revision', 'subscription_id', 'fast_policy_subscription',
    }:
        raise ValueError('Invalid realtime replay v2 command envelope')
    subscription = command.get('fast_policy_subscription')
    if 'fast_policy_subscription' in command:
        if (version != 2 or not isinstance(subscription, dict) or set(subscription) != {
            'scope_revision', 'subscription_id', 'active', 'fields', 'camera_id',
        } or not _counter(subscription['scope_revision']) or not _positive(subscription['subscription_id'])
                or type(subscription['active']) is not bool
                or not isinstance(subscription['fields'], list)
                or len(subscription['fields']) > 32
                or not all(isinstance(name, str) and 0 < len(name) <= 48 for name in subscription['fields'])
                or (subscription['camera_id'] is not None and not _counter(subscription['camera_id']))):
            raise ValueError('Invalid realtime replay v2 subscription')
    if 'actions' not in command:
        if set(command) != {'fast_policy_subscription'}:
            raise ValueError('Invalid realtime replay v2 subscription-only envelope')
        return previous_seq
    seq = command.get('command_seq')
    source = command.get('observation_seq')
    if (type(command.get('protocol_version')) is not int or command['protocol_version'] != 1
            or not _positive(seq) or seq <= previous_seq
            or not _positive(source) or source > clock_before[1] or not _actions(command['actions'])):
        raise ValueError('Invalid realtime replay v2 action or sequence')
    scoped = 'scope_revision' in command or 'subscription_id' in command
    deadline = command.get('deadline_tick')
    if 'deadline_tick' in command:
        if not _positive(deadline) or deadline < clock_before[0]:
            raise ValueError('Invalid realtime replay v2 deadline')
        if (version == 2 and (not _positive(command.get('scope_revision'))
                              or not _positive(command.get('subscription_id')))) or (version == 1 and scoped):
            raise ValueError('Invalid realtime replay v2 command scope')
    elif scoped:
        raise ValueError('Realtime replay v2 scope requires a deadline')
    return seq


def _validate_state(state, at, version):
    if not isinstance(state, dict) or set(state) != {'realtime', 'fast'}:
        raise ValueError('Missing realtime replay v2 Player state')
    meta, fast = state['realtime'], state['fast']
    if (clock(meta) != at or type(meta.get('protocol_version')) is not int or meta['protocol_version'] != 1
            or not all(_counter(meta.get(key)) for key in (
                'last_command_seq', 'last_applied_command_seq', 'last_applied_command_tick', 'logical_actions'))
            or type(meta.get('terminal')) is not bool or not isinstance(meta.get('command_status'), str)
            or not _finite(meta.get('simulation_time'))):
        raise ValueError('Invalid realtime replay v2 clock or acknowledgement')
    if set(meta) - set(_STATE_FIELDS) or (fast is not None and (
        not isinstance(fast, dict) or set(fast) - set(_FAST_FIELDS) or fast.get('version') != version
    )):
        raise ValueError('Invalid realtime replay v2 Player snapshot')
    return meta


def _validate_outcome(value):
    if not isinstance(value, dict) or set(value) != {'reward', 'done', 'truncated', 'func_render_errors'}:
        raise ValueError('Missing realtime replay v2 outcome')
    for key, mapping in value.items():
        if not isinstance(mapping, dict) or set(mapping) - {'0', '__all__'}:
            raise ValueError(f'Invalid realtime replay v2 {key}')
    if (not all(_finite(v) for v in value['reward'].values())
            or type(value['done'].get('__all__')) is not bool
            or not all(type(v) is bool for key in ('done', 'truncated') for v in value[key].values())
            or not all(isinstance(v, str) for v in value['func_render_errors'].values())):
        raise ValueError('Invalid realtime replay v2 reward, terminal flag or error')


def validate_replay_v2(header):
    """Validate every event before resetting a Player or sending a command."""
    if (not isinstance(header, dict) or type(header.get('version')) is not int or header['version'] != 2
            or type(header.get('fast_policy_version')) is not int or header['fast_policy_version'] not in (1, 2)):
        raise ValueError('Realtime replay requires a version 2 fast-policy tape')
    version = header['fast_policy_version']
    events = header.get('events')
    if not isinstance(events, list) or not 1 <= len(events) <= _MAX_EVENTS:
        raise ValueError('Missing or oversized realtime replay v2 tape')
    previous = None
    seq = total_bytes = 0
    last_kind = None
    last_terminal = False
    message = None
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f'Invalid realtime replay v2 event {index}')
        total_bytes += _wire_bytes(event)
        if total_bytes > _MAX_BYTES:
            raise ValueError('Realtime replay v2 tape exceeds the byte limit')
        at = _clock(event.get('clock'))
        kind = event.get('kind')
        if kind == 'reset':
            if set(event) != {'kind', 'clock', 'state'} or (index and (last_kind != 'cut' or not last_terminal)):
                raise ValueError(f'Invalid realtime replay v2 reset at event {index}')
            meta = _validate_state(event['state'], at, version)
            if (event['state']['fast'] is None or any(meta[key] for key in (
                'last_command_seq', 'last_applied_command_seq', 'last_applied_command_tick',
            ))):
                raise ValueError('Realtime replay v2 reset requires a fresh fast-policy handshake')
            seq = 0
        elif previous is None or any(a > b for a, b in zip(previous, at)):
            raise ValueError(f'Realtime replay v2 clock order differs at event {index}')
        elif kind == 'exchange':
            if set(event) != {'kind', 'clock', 'after', 'command', 'state'} or last_terminal:
                raise ValueError(f'Invalid realtime replay v2 exchange at event {index}')
            seq = _validate_wire(event['command'], version, at, seq)
            if 'actions' in event['command']:
                if message is not None:
                    raise ValueError(f'Multiple realtime replay v2 commands before cut at event {index}')
                message = event['command']
            after = _clock(event['after'])
            if after[0] < at[0] or after[1] <= at[1]:
                raise ValueError(f'Realtime replay v2 exchange does not advance at event {index}')
            meta = _validate_state(event['state'], after, version)
            at = after
        elif kind == 'cut':
            delivery = event.get('delivery')
            expected = {'kind', 'clock', 'delivery', 'state', 'outcome', 'sent_actions'}
            if delivery == 'fast':
                expected.add('fast_policy')
            if (delivery not in ('ordinary', 'fast') or set(event) != expected
                    or not _actions(event['sent_actions'])):
                raise ValueError(f'Invalid realtime replay v2 delivery at event {index}')
            meta = _validate_state(event['state'], at, version)
            _validate_outcome(event['outcome'])
            if event['sent_actions'] != (message['actions'] if message is not None else {}):
                raise ValueError(f'Unconfirmed realtime replay v2 action at event {index}')
            if delivery == 'fast':
                receipt = event['fast_policy']
                if (not isinstance(receipt, dict) or 'episode_epoch' in receipt or receipt.get('version') != version
                        or not isinstance(receipt.get('status'), str) or type(receipt.get('sent_to_unity')) is not bool
                        or type(receipt.get('logical_actions_delta')) is not int
                        or receipt['logical_actions_delta'] < 0 or receipt.get('observation_seq') != at[1]
                        or (message is not None) != receipt['sent_to_unity']
                        or (message is not None and ('deadline_tick' not in message
                                                     or message['command_seq'] != receipt.get('command_seq')))):
                    raise ValueError(f'Invalid realtime replay v2 fast receipt at event {index}')
                if receipt.get('vision_op') == 'run_controller' and (
                        not isinstance(receipt.get('policy_id'), str)
                        or not _finite(receipt.get('started_sim_time')) or not _finite(receipt.get('ended_sim_time'))):
                    raise ValueError(f'Invalid realtime replay v2 controller cut at event {index}')
            elif message is not None and 'deadline_tick' in message:
                raise ValueError(f'Unexpected realtime replay v2 fast command at ordinary cut {index}')
            message = None
        else:
            raise ValueError(f'Unknown realtime replay v2 event at index {index}')
        previous, last_kind = at, kind
        last_terminal = meta['terminal']
    if last_kind == 'exchange':
        raise ValueError('Realtime replay v2 must stop at a delivered observation or reset')
    return deepcopy(events)


def _wire_bytes(event):
    return len(json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8'))


class RealtimeTapeRecorder:
    """Append small immutable records; publish only through a delivered boundary."""

    def __init__(self, version):
        self.version = version
        self.events = []
        self.bytes = 0
        self.checkpoint = 0
        self.stopped = False
        self.pending_action = None

    def append(self, event):
        if self.stopped:
            return
        kind = event['kind']
        if kind == 'exchange' and 'actions' in event['command']:
            if self.pending_action is not None:
                self.stopped = True
                return
            self.pending_action = event['command']['actions']
        if kind == 'cut':
            # The host can return a timeout while the native transport call is
            # still in progress. Stop at the last delivered, confirmed prefix.
            receipt = event.get('fast_policy')
            if (event['sent_actions'] != (self.pending_action or {})
                    or (receipt is not None and receipt['sent_to_unity'] != (self.pending_action is not None))):
                self.stopped = True
                return
            self.pending_action = None
        size = _wire_bytes(event)
        if len(self.events) >= _MAX_EVENTS or self.bytes + size > _MAX_BYTES:
            self.stopped = True
            return
        self.events.append(event)
        self.bytes += size
        if kind != 'exchange':
            self.checkpoint = len(self.events)

    def export_prefix(self, through):
        if (type(through) is not int or not 1 <= through <= self.checkpoint
                or self.events[through - 1]['kind'] == 'exchange'):
            raise ValueError('Realtime replay v2 requires a sealed prefix')
        return {'version': 2, 'fast_policy_version': self.version, 'events': self.events[:through]}
