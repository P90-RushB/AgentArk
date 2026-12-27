"""Opt-in continuously driven environments; synchronous environments never use this module.

The worker owns all Unity calls.  Model inference runs on the caller's thread;
only immutable commands and observation snapshots cross the ownership boundary.
"""
from bisect import bisect_right
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from copy import deepcopy
from dataclasses import dataclass
import math
import queue
import threading
import time

from .realtime_replay import clock, supports_snapshot, validate_snapshot
from .realtime_replay_v2 import (
    RealtimeTapeRecorder, actions_for_tape, command_for_tape,
    command_from_tape, playback_outcome, playback_state,
)


PROTOCOL_VERSION = 1
_HISTORY_SECONDS = 12.0
_HISTORY_BUNDLES = 120
_HISTORY_BYTES = 64 * 1024 * 1024
_WINDOW_BUNDLES = 12
_WINDOW_BYTES = 48 * 1024 * 1024
_EARLY_OFFSETS_SECONDS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass(frozen=True)
class _CameraSnapshot:
    sequence: int
    time_seconds: float
    tick: int
    images: tuple
    size_bytes: int


@dataclass(frozen=True)
class _RealtimeWindow:
    snapshots: tuple[_CameraSnapshot, ...]
    history_truncated: bool


def _camera_snapshot(obs, meta):
    images = tuple(
        (uid, camera, frames[-1])
        for uid, observation in obs.items()
        for camera, frames in enumerate(observation.get('vis') or [])
        if frames
    )
    return _CameraSnapshot(
        int(meta['observation_seq']), float(meta['simulation_time']), int(meta['simulation_tick']),
        images, sum(image.width * image.height * 4 for _, _, image in images),
    )


def _spread_snapshots(snapshots, count, *, keep_latest=False):
    if count == 0:
        return ()
    if count == 1:
        return snapshots[-1:] if keep_latest else snapshots[:1]
    return tuple(snapshots[i * (len(snapshots) - 1) // (count - 1)] for i in range(count))


class _SnapshotHistory:
    """Keep early motion after the previous step and a rolling recent tail."""

    def __init__(self):
        self.recent = deque()
        self.recent_bytes = 0
        self.start_window(-1, 0.0)

    def start_window(self, sequence, time_seconds):
        self.early = []
        self.early_bytes = 0
        self.delivered_sequence = sequence
        self.delivered_time = time_seconds
        self._early_index = 0

    def append(self, snapshot):
        if self.recent and snapshot.sequence <= self.recent[-1].sequence:
            if snapshot.sequence < self.recent[-1].sequence:
                return
            self.recent_bytes -= self.recent.pop().size_bytes
        elapsed = snapshot.time_seconds - self.delivered_time
        early_index = bisect_right(_EARLY_OFFSETS_SECONDS, elapsed + 1e-7)
        if snapshot.sequence > self.delivered_sequence and early_index > self._early_index:
            self._early_index = early_index
            if self.early_bytes + snapshot.size_bytes <= _HISTORY_BYTES // 2:
                self.early.append(snapshot)
                self.early_bytes += snapshot.size_bytes
        while self.early and self.early_bytes + snapshot.size_bytes > _HISTORY_BYTES:
            self.early_bytes -= self.early.pop().size_bytes
        self.recent.append(snapshot)
        self.recent_bytes += snapshot.size_bytes
        # Charge overlaps to both allowances so the total is a conservative bound.
        while self.recent and (
            self.recent_bytes + self.early_bytes > _HISTORY_BYTES
            or len(self.recent) + len(self.early) > _HISTORY_BUNDLES
            or snapshot.time_seconds - self.recent[0].time_seconds > _HISTORY_SECONDS
        ):
            self.recent_bytes -= self.recent.popleft().size_bytes

    def window(self, first, last, *, initial=None):
        samples = {initial.sequence: initial} if initial is not None else {}
        samples.update(
            (snapshot.sequence, snapshot) for snapshot in (*self.early, *self.recent)
            if first <= snapshot.sequence <= last
        )
        matching = tuple(samples[sequence] for sequence in sorted(samples))
        truncated = len(matching) < last - first + 1
        if not matching:
            return _RealtimeWindow((), truncated)
        largest = max(snapshot.size_bytes for snapshot in matching)
        count = min(len(matching), _WINDOW_BUNDLES, max(1, _WINDOW_BYTES // max(1, largest)))
        if count == 1:
            return _RealtimeWindow(matching[-1:], truncated or len(matching) > 1)
        if count < len(matching):
            early_sequences = {snapshot.sequence for snapshot in self.early}
            if initial is not None:
                early_sequences.add(initial.sequence)
            early_sequences.discard(matching[-1].sequence)
            early = tuple(snapshot for snapshot in matching if snapshot.sequence in early_sequences)
            tail = tuple(snapshot for snapshot in matching if snapshot.sequence not in early_sequences)
            tail_count = min(len(tail), count - min(len(early), count // 2))
            sampled = (
                *_spread_snapshots(early, count - tail_count),
                *_spread_snapshots(tail, tail_count, keep_latest=True),
            )
            matching = tuple(sorted(sampled, key=lambda snapshot: snapshot.sequence))
            truncated = True
        return _RealtimeWindow(matching, truncated)


def execution_mode(config):
    raw = (config or {}).get('execution_mode', 'sync')
    if not isinstance(raw, str) or raw not in ('sync', 'realtime'):
        raise ValueError('execution_mode must be sync or realtime')
    return raw


def with_vision_transport_default(config):
    """Apply the 5 Hz default in the layer selecting vision-only, before merging."""
    params = config.get('task_params')
    rt = config.get('realtime', {})
    if (isinstance(params, dict) and params.get('fast_policy_input') == 'vision_only'
            and isinstance(rt, dict) and 'transport_interval_seconds' not in rt):
        return {**config, 'realtime': {**rt, 'transport_interval_seconds': 0.2}}
    return config


def resolve_transport_interval(config):
    """Normalize the transport cadence for both runtime and evaluation resume keys."""
    rt = with_vision_transport_default(config).get('realtime')
    if not isinstance(rt, dict):
        raise ValueError('realtime must be a mapping')
    value = rt.get('transport_interval_seconds', 0.1)
    try:
        interval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('realtime.transport_interval_seconds must be numeric') from exc
    if isinstance(value, bool) or not 0.02 <= interval <= 1.0:
        raise ValueError('realtime.transport_interval_seconds must be between 0.02 and 1')
    return interval


def validate_realtime_config(config):
    """Validate the effective contract without changing old synchronous defaults."""
    if execution_mode(config) == 'sync':
        rt = config.get('realtime')
        if isinstance(rt, dict) and 'fast_policy_version' in rt:
            version = rt['fast_policy_version']
            if type(version) is not int or version != 0:
                raise ValueError('realtime.fast_policy_version requires realtime execution')
        return None
    rt = config.get('realtime')
    if not isinstance(rt, dict):
        raise ValueError('realtime execution requires a task-authored realtime mapping')
    interval = resolve_transport_interval(config)
    try:
        if isinstance(rt.get('max_episode_sim_seconds'), bool):
            raise ValueError('boolean timing values are invalid')
        deadline = float(rt['max_episode_sim_seconds'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('realtime.max_episode_sim_seconds must be explicitly positive') from exc
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError('realtime.max_episode_sim_seconds must be explicitly positive')
    if type(config.get('num_parallel_envs', 1)) is not int or config.get('num_parallel_envs', 1) != 1:
        raise ValueError('realtime v1 requires num_parallel_envs=1 per Unity process')
    if str(config.get('obs_mode', 'decision')).lower() not in ('decision', '0'):
        raise ValueError('realtime v1 requires obs_mode=decision')
    engine = config.get('engine_para', {})
    if not isinstance(engine, dict) or isinstance(engine.get('time_scale'), bool) or engine.get('time_scale') != 1:
        raise ValueError('realtime v1 requires engine_para.time_scale=1 explicitly')
    if engine.get('capture_frame_rate', 0) != 0:
        raise ValueError('realtime v1 requires engine_para.capture_frame_rate=0')
    wrapper = config.get('env_wrapper_cfg') or {}
    initial = wrapper.get('initial_observation') or {} if isinstance(wrapper, dict) else {}
    if isinstance(initial, dict) and initial.get('enabled', False) not in (False, None, 0, 'false', 'False', '0'):
        raise ValueError('realtime v1 does not support initial_observation warmup')
    version = rt.get('fast_policy_version', 0)
    if type(version) is not int or version not in (0, 1, 2):
        raise ValueError('realtime.fast_policy_version must be 0, 1 or 2')
    params = config.get('task_params')
    if isinstance(params, dict) and 'fast_policy_input' in params:
        if params['fast_policy_input'] not in ('structured', 'vision_only'):
            raise ValueError('task_params.fast_policy_input must be structured or vision_only')
        if params['fast_policy_input'] == 'vision_only' and not version:
            raise ValueError('vision_only requires realtime.fast_policy_version 1 or 2')
    if version:
        if config.get('action_mode') != 'func':
            raise ValueError('realtime.fast_policy_version requires action_mode: func')
        window = config.get('time_between_decisions')
        if type(window) not in (int, float) or not 0 < window <= 3.402e38:
            raise ValueError('realtime.fast_policy_version requires a positive time_between_decisions')
    return {'transport_interval_seconds': interval, 'max_episode_sim_seconds': deadline}


def snapshot_metadata(obs, info=None):
    for value in (obs or {}).values():
        if isinstance(value, dict) and isinstance(value.get('realtime'), dict):
            return value['realtime']
    value = (info or {}).get('realtime', {})
    return value if isinstance(value, dict) else {}


def materialize_realtime_config(config):
    settings = validate_realtime_config(config)
    if settings is None:
        return config
    result = deepcopy(config)
    result['realtime'].update(settings)
    return result


class RealtimeWorker:
    """Single owner for reset/tick/close, with lossless reward and terminal delivery.

    ``tick(command)`` returns the existing sub-environment four-tuple. A None
    command means no new source, never re-execution of the last model action.
    Background ticks keep a latest observation and, on request, a bounded
    camera history. Rewards and bounded messages are accumulated until step.
    """

    def __init__(self, reset, tick, close, *, synchronous_step=None, timeout=150.0, replay_schedule=None,
                 record_v2=None, replay_v2=None):
        self._reset = reset
        self._tick = tick
        self._close = close
        self._synchronous_step = synchronous_step
        self._timeout = float(timeout)
        self._replay_schedule = replay_schedule
        self._record_v2 = record_v2
        self._v2_playback = replay_v2
        self._v2_recorder = None
        self._v2_cursor = 0
        self._v2_seat = None
        self._replay_turn = 0
        self._replay_heartbeats = 0
        self._record_dispatch = False
        self.supports_recording = False
        self._requests = queue.Queue()
        self._api_lock = threading.Lock()
        self._active = False
        self._terminal = False
        self._epoch = None
        self._sequence = 0
        self._latest = None
        self._rewards = {}
        self._messages = {}
        self._func_errors = {}
        self._error = None
        self._closed = False
        self._timed_out = False
        self._mode = 'realtime'
        self._snapshots_changed = threading.Condition()
        self._observing_ready = False
        self._observation_generation = 0
        self._capture_history = False
        self._history = _SnapshotHistory()
        self._fast_snapshot = None
        self._fast_lease = None
        self._fast_interval = None
        self._fast_version = None
        self._vision_only = False
        self._fast_delegations = 0
        self._fast_subscription_sequence = 0
        self._pending_fast_subscription = None
        self._thread = threading.Thread(target=self._run, name='agentark-realtime-owner', daemon=True)
        self._thread.start()

    @property
    def is_owner_thread(self):
        return threading.current_thread() is self._thread

    def reset(self, **kwargs):
        return self._call('reset', deepcopy(kwargs))

    def step(self, actions, *, expected_epoch=None, observation_seq=None, info=None, include_window=False,
             auto_record=False):
        result, window = self._call('step', (deepcopy(actions), expected_epoch, observation_seq, deepcopy(info or {}),
                                             auto_record))
        return (result, window) if include_window else result

    def configure_recording_v2(self, required):
        with self._snapshots_changed:
            self._record_v2 = required
            self._v2_recorder = None

    @property
    def recording_v2_enabled(self):
        with self._snapshots_changed:
            return self._v2_recorder is not None and not self._v2_recorder.stopped

    def replay_v2_checkpoint(self):
        with self._snapshots_changed:
            if self._v2_playback is not None:
                return self._v2_cursor
            return self._v2_recorder.checkpoint if self._v2_recorder is not None else 0

    def export_replay_v2(self, through):
        with self._snapshots_changed:
            if self._v2_recorder is None:
                raise ValueError('Realtime replay v2 recording did not start')
            header = self._v2_recorder.export_prefix(through)
        # Appended events are immutable after publication.
        return deepcopy(header)

    def replay_v2_delivery(self, info=None):
        return self._call('replay_v2_delivery', deepcopy(info or {}))

    def fast_policy_manifest(self):
        with self._snapshots_changed:
            generation = self._observation_generation
            deadline = time.monotonic() + min(3.0, max(0.75, 4 * (self._fast_interval or 0)))
            manifest = self._fast_policy_manifest()
            while (manifest is None and self._fast_interval is not None and self._observing_ready
                   and not self._terminal and self._error is None and generation == self._observation_generation):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._snapshots_changed.wait(remaining)
                if generation != self._observation_generation:
                    return None
                manifest = self._fast_policy_manifest()
            return manifest

    def _fast_policy_manifest(self):
        if self._fast_interval is None or self._fast_snapshot is None or not self._observing_ready:
            return None
        data = self._fast_snapshot
        fields = data.get('fields')
        delta = data.get('fixed_delta_seconds')
        maximum = data.get('max_deadline_ticks')
        version = data.get('version')
        if (type(version) is not int or version not in (1, 2) or not isinstance(fields, dict)
                or (self._fast_version is not None and version != self._fast_version)
                or type(delta) not in (int, float) or not 0 < delta <= 1
                or type(maximum) is not int or not 1 <= maximum <= 1000):
            return None
        sample = next(iter(self._latest[0].values()), {})
        camera_count = len(sample.get('vis') or [])
        declared = data.get('camera_ids', [])
        if not isinstance(declared, list):
            return None
        cameras = [index for index in declared if type(index) is int and 0 <= index < camera_count]
        manifest = {'version': version, 'fields': deepcopy(fields), 'cameras': cameras}
        if version == 2:
            scope_id, revision = data.get('scope_id'), data.get('scope_revision')
            actions, ready = data.get('actions'), data.get('ready')
            if (type(revision) is not int or revision < 0 or type(ready) is not bool
                    or not isinstance(actions, list) or any(type(name) is not str for name in actions)):
                return None
            if scope_id is None:
                if ready or fields or actions or declared:
                    return None
            elif type(scope_id) is not str or not scope_id or revision == 0 or not actions:
                return None
            manifest.update(scope_id=scope_id, scope_revision=revision, ready=ready, actions=list(actions))
        if self._vision_only:
            # Never infer this mode from a camera-only manifest. An older task or
            # mismatched Player can still publish a structured or mixed scope.
            active = version == 1 or manifest['scope_id'] is not None
            if (fields or data.get('values') != {} or (active and not cameras)
                    or len(cameras) != len(declared) or len(set(cameras)) != len(cameras)):
                return None
            manifest['input_mode'] = 'vision_only'
        return manifest

    @staticmethod
    def _split_fast_extension(obs, info):
        # Sensor values stay in the worker mailbox, out of returned observations,
        # public video metadata, evaluation history and the model's messages.
        meta = info.get('realtime') or {}
        extension = meta.pop('fast_policy', None)
        for observation in obs.values():
            observation_meta = observation.get('realtime')
            if isinstance(observation_meta, dict):
                candidate = observation_meta.pop('fast_policy', None)
                if extension is None:
                    extension = candidate
        return extension if isinstance(extension, dict) else None

    def run_fast_policy(self, actions, *, source, fields, camera_ids, wait_seconds, tail_seconds, info,
                        request_error=None, action_name=None, vision=None):
        from agent_ark.ark_env.fast_policy import (
            FastPolicyInterrupted, FastPolicyLease, MAX_DELEGATIONS, MAX_WAIT_SECONDS, execute_policy,
            validate_policy_request,
        )
        if self._v2_playback is not None:
            raise RuntimeError('Realtime replay v2 cannot run a live policy')

        if not self._api_lock.acquire(blocking=False):
            raise RuntimeError('realtime foreground API is busy')
        try:
            with self._snapshots_changed:
                manifest = self._fast_policy_manifest()
                if manifest is None:
                    raise RuntimeError('fast policy requires support from the opted-in task, Player and Python wrapper')
                if self._fast_lease is not None:
                    raise RuntimeError('a fast policy delegation is already running')
                if info.get('expected_epoch', self._epoch) != self._epoch:
                    raise ValueError('stale fast policy episode_epoch')
                version = manifest['version']
                rejection = None
                if vision is not None and (version != 2 or not self._vision_only):
                    raise ValueError('Vision programs require a scoped vision_only episode')
                if (vision is not None and vision.notice is not None
                        and getattr(vision, 'operation', None) != 'background_controller'):
                    # Publication and request errors consume pending feedback only.
                    rejection = vision.notice['status']
                elif version == 2:
                    revision = info.get('fast_policy_scope_revision')
                    if (manifest['scope_id'] is None or type(revision) is not int
                            or revision != manifest['scope_revision']):
                        rejection = 'rejected_scope'
                    elif not manifest['ready']:
                        rejection = 'rejected_not_ready'
                    elif vision is not None and vision.notice is not None:
                        # Arming is tied to the scope the foreground model saw.
                        rejection = ('rejected_busy' if self._fast_snapshot.get('action_open')
                                     else vision.notice['status'])
                    elif (request_error is None and action_name not in manifest['actions']
                          and (vision is None or vision.fixed_action)):
                        rejection = 'rejected_action'
                requested = None
                if rejection is None:
                    try:
                        max_wait_seconds = getattr(vision, 'max_wait_seconds', MAX_WAIT_SECONDS)
                        requested = validate_policy_request(
                            manifest, fields, camera_ids, wait_seconds, tail_seconds, max_wait_seconds=max_wait_seconds)
                    except ValueError:
                        if version == 1:
                            raise
                        rejection = 'rejected_subscription'
                meta = snapshot_metadata(self._latest[0], self._latest[3])
                self._fast_delegations = min(MAX_DELEGATIONS + 1, self._fast_delegations + 1)
                lease = FastPolicyLease(self._observation_generation, self._epoch, dict(meta), self._fast_snapshot,
                                        self._fast_interval, MAX_DELEGATIONS - self._fast_delegations,
                                        vision_only=self._vision_only)
                if vision is not None:
                    lease.on_interrupt = vision.cancel
                    lease.stop_requested = getattr(vision, 'stop_requested', None)
                if version == 2:
                    lease.scope_revision = manifest['scope_revision']
                    if (rejection is None and request_error is None and lease.remaining >= 0
                            and not meta.get('terminal') and not lease.start_extension.get('action_open')):
                        self._fast_subscription_sequence += 1
                        lease.subscription_id = self._fast_subscription_sequence
                        self._pending_fast_subscription = self._subscription_request(lease, *requested[:2])
                self._fast_lease = lease
        finally:
            self._api_lock.release()
        try:
            while True:
                if rejection is not None or request_error is not None:
                    receipt = {'version': lease.version, 'episode_epoch': lease.epoch,
                               'status': rejection or 'invalid_action', 'samples': 0,
                               'remaining_delegations': lease.remaining}
                    if vision is not None and vision.dynamic:
                        # A rejected controller still delivers a replay cut without entering execute_policy.
                        receipt['started_sim_time'] = lease.start_meta['simulation_time']
                    if rejection is None:
                        receipt['detail'] = request_error
                elif vision is not None:
                    receipt = vision.execute(self, lease, actions, *requested)
                else:
                    receipt = execute_policy(self, lease, actions, source, *requested)
                with self._snapshots_changed:
                    if self._fast_lease is not lease:
                        raise FastPolicyInterrupted(lease)
                    meta = snapshot_metadata(self._latest[0], self._latest[3])
                    if self._terminal:
                        receipt.update(status='terminal', action_status=receipt.get('action_status', receipt['status']))
                    receipt.update(ended_sim_time=meta['simulation_time'], observation_seq=meta['observation_seq'],
                                   logical_actions_delta=meta.get('logical_actions', 0) - lease.start_meta.get('logical_actions', 0),
                                   sent_to_unity=lease.sent)
                    result = self._consume(info)
                    result[3]['fast_policy'] = receipt
                    window = self._take_history_window(meta)
                    continuing = vision is not None and vision.continue_after(receipt)
                    self._record_v2_cut(result, 'fast', lease.command['actions'] if lease.sent else None)
                    if not continuing:
                        return result, window
                    # A completed command releases exactly one slot. Retain the
                    # subscription and do accounting outside the snapshot lock.
                    lease.command, lease.sent = None, False
                    lease.start_meta = dict(meta)
                vision.commit(result, window)
        finally:
            with self._snapshots_changed:
                if self._fast_lease is lease:
                    if lease.subscription_id is not None:
                        self._pending_fast_subscription = self._subscription_request(lease, (), None, active=False)
                    self._fast_lease = None

    @staticmethod
    def _subscription_request(lease, fields, camera, *, active=True):
        return {
            'episode_epoch': lease.epoch, 'scope_revision': lease.scope_revision,
            'subscription_id': lease.subscription_id, 'active': active,
            'fields': list(fields), 'camera_id': camera,
        }

    def read_fast_snapshot(self, lease, after_sequence, wall_deadline):
        with self._snapshots_changed:
            while self._fast_lease is lease and lease.generation == self._observation_generation:
                meta = snapshot_metadata(self._latest[0], self._latest[3])
                if self._fast_snapshot is None or self._error is not None or self._timed_out:
                    return None
                if self._terminal or meta['observation_seq'] > after_sequence:
                    return self._latest[0], meta, self._fast_snapshot
                remaining = wall_deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._snapshots_changed.wait(remaining)
        return None

    def schedule_fast_action(self, lease, actions, source_sequence, deadline_tick, wall_deadline):
        with self._snapshots_changed:
            if self._fast_lease is not lease or self._terminal:
                return 'terminal' if self._terminal else 'rejected_epoch'
            if lease.command is not None:
                raise RuntimeError('fast policy submitted more than one action')
            # Once a command is reserved, drain its correlated outcome. A
            # cooperative handoff can only prevent a *new* reservation.
            if lease.stop_requested is not None and lease.stop_requested.is_set():
                return 'background_stopped'
            if self._fast_snapshot is None or self._fast_snapshot.get('action_open'):
                return 'rejected_busy'
            rejection = self._fast_scope_rejection(lease)
            if rejection is not None:
                return rejection
            meta = snapshot_metadata(self._latest[0], self._latest[3])
            if (meta['simulation_tick'] > deadline_tick or time.monotonic() >= wall_deadline):
                return 'rejected_expired'
            self._sequence += 1
            lease.command = {
                'protocol_version': PROTOCOL_VERSION, 'episode_epoch': lease.epoch,
                'command_seq': self._sequence, 'observation_seq': source_sequence,
                'actions': deepcopy(actions), 'deadline_tick': deadline_tick,
            }
            if lease.version == 2:
                lease.command.update(scope_revision=lease.scope_revision, subscription_id=lease.subscription_id)
            lease.send_deadline = wall_deadline
        return None

    def _fast_scope_rejection(self, lease):
        from agent_ark.ark_env.fast_policy import scope_rejection

        return scope_rejection(lease, self._fast_snapshot)

    def _take_fast_command(self):
        with self._snapshots_changed:
            lease = self._fast_lease
            if lease is None or lease.command is None or lease.sent or self._terminal:
                return None
            if self._fast_scope_rejection(lease) is not None:
                return None
            meta = snapshot_metadata(self._latest[0], self._latest[3])
            if (meta['simulation_tick'] > lease.command['deadline_tick'] or time.monotonic() >= lease.send_deadline):
                return None
            lease.sent = True
            return lease.command

    def observe(self, seconds, *, expected_epoch=None, capture_frames=True):
        """Wait for a forward simulation interval without entering the Unity owner queue."""
        try:
            if type(seconds) not in (int, float):
                raise ValueError
            duration = float(seconds)
        except (OverflowError, ValueError) as exc:
            raise ValueError('seconds must be a finite non-negative number') from exc
        if not math.isfinite(duration) or duration < 0:
            raise ValueError('seconds must be a finite non-negative number')
        # Camera exchange and physics can make simulation time slower than
        # wall time. Use the existing owner wait bound for a stalled watch.
        deadline = time.monotonic() + self._timeout
        with self._snapshots_changed:
            generation = self._observation_generation
            self._require_observable(generation)
            if expected_epoch is not None and expected_epoch != self._epoch:
                raise ValueError('stale realtime observation: episode_epoch does not match')
            meta = snapshot_metadata(self._latest[0], self._latest[3])
            start_sequence = meta['observation_seq']
            start_time = meta['simulation_time']
            initial = self._history.recent[-1] if duration and capture_frames and self._history.recent else None
            while duration and not self._terminal and (
                meta['observation_seq'] == start_sequence or meta['simulation_time'] - start_time < duration - 1e-7
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('realtime observation interval did not elapse before timeout')
                self._snapshots_changed.wait(remaining)
                self._require_observable(generation)
                meta = snapshot_metadata(self._latest[0], self._latest[3])
            obs = self._latest[0]
            first = start_sequence if duration else meta['observation_seq']
            window = self._history.window(first, meta['observation_seq'], initial=initial) if capture_frames else None
        return deepcopy(obs), deepcopy(meta), window

    def _require_observable(self, generation):
        if self._error is not None:
            raise RuntimeError('realtime owner failed during observation') from self._error
        if self._timed_out:
            raise RuntimeError('realtime owner timed out during observation')
        if generation != self._observation_generation or not self._observing_ready:
            raise RuntimeError('realtime observation interrupted by reset or close')
        if not self._capture_history:
            raise RuntimeError('realtime observation requires env_wrapper_cfg.video_frame_selection=on_demand')

    def _invalidate_observers(self):
        with self._snapshots_changed:
            self._observation_generation += 1
            self._observing_ready = False
            self._capture_history = False
            self._history = _SnapshotHistory()
            lease = self._fast_lease
            self._fast_lease = None
            self._fast_snapshot = None
            self._pending_fast_subscription = None
            self._snapshots_changed.notify_all()
        if lease is not None and lease.on_interrupt is not None:
            lease.on_interrupt()

    def close(self):
        if self._closed:
            if self._thread.is_alive():
                self._thread.join(timeout=self._timeout)
                if self._thread.is_alive():
                    raise RuntimeError('realtime owner did not shut down; environment cannot be reused')
            return
        self._call('close', None)
        self._thread.join(timeout=self._timeout)
        if self._thread.is_alive():
            raise RuntimeError('realtime owner did not shut down; environment cannot be reused')

    def _call(self, kind, payload):
        if not self._api_lock.acquire(blocking=False):
            raise RuntimeError('realtime reset/step/close requires one foreground API owner')
        try:
            if self._closed:
                raise RuntimeError('realtime environment is closed')
            if self._timed_out and kind != 'close':
                raise RuntimeError('realtime owner timed out; only close is allowed')
            if self._error is not None:
                if kind == 'close':
                    self._thread.join(timeout=self._timeout)
                    if self._thread.is_alive():
                        raise RuntimeError('realtime owner cleanup is still running; environment cannot be reused')
                    self._closed = True
                    return
                raise RuntimeError('realtime owner failed; close this environment') from self._error
            if kind == 'step':
                with self._snapshots_changed:
                    if self._fast_lease is not None:
                        raise RuntimeError('realtime action belongs to the active fast policy delegation')
            future = Future()
            if kind in ('reset', 'close'):
                self._invalidate_observers()
            self._requests.put((kind, payload, future))
            try:
                if kind == 'replay_v2_delivery' or (kind == 'step' and self._replay_schedule is not None):
                    return self._wait_for_replay_step(future)
                return future.result(timeout=self._timeout)
            except FutureTimeoutError as exc:
                # The operation remains owned by the same worker. Never start
                # a second driver or call Unity.close from this caller thread.
                with self._snapshots_changed:
                    self._timed_out = True
                    self._snapshots_changed.notify_all()
                raise RuntimeError('realtime owner operation timed out; environment cannot be reused') from exc
        finally:
            self._api_lock.release()

    def _wait_for_replay_step(self, future):
        # The live worker covered inference time in the background. Replaying
        # a long idle period in one step can exceed a single transport timeout.
        while True:
            progress = self._replay_heartbeats
            try:
                return future.result(timeout=self._timeout)
            except FutureTimeoutError:
                if future.done() or self._replay_heartbeats == progress:
                    raise

    def _run(self):
        try:
            while True:
                try:
                    request = self._requests.get(block=not self._active)
                except queue.Empty:
                    self._advance(self._take_fast_command())
                    continue
                kind, payload, future = request
                try:
                    if kind == 'close':
                        self._active = False
                        self._close()
                        self._closed = True
                        future.set_result(None)
                        return
                    if kind == 'reset':
                        self._active = False
                        self.supports_recording = False
                        obs, info = self._reset(**payload)
                        self._record_dispatch = (
                            info.pop('_realtime_worker_record_dispatch', False) or self._replay_schedule is not None
                        )
                        if info.pop('_realtime_worker_sync', False):
                            if self._record_dispatch or self._record_v2 is True or self._v2_playback is not None:
                                raise ValueError('Realtime recording and replay require a realtime task')
                            with self._snapshots_changed:
                                if self._v2_recorder is not None:
                                    self._v2_recorder.stopped = True
                            self._mode = 'sync'
                            self._epoch = None
                            self._latest = None
                            future.set_result(deepcopy((obs, info)))
                            continue
                        meta = snapshot_metadata(obs, info)
                        self._require_protocol(meta)
                        self._epoch = meta['episode_epoch']
                        self._mode = 'realtime'
                        self._sequence = 0
                        self._terminal = bool(meta.get('terminal'))
                        self._rewards = {}
                        self._messages = {}
                        self._func_errors = {}
                        capture_history = info.pop('_realtime_worker_frame_history', False)
                        fast_interval = info.pop('_realtime_worker_fast_interval', None)
                        fast_version = info.pop('_realtime_worker_fast_version', None)
                        vision_only = info.pop('_realtime_worker_vision_only', False)
                        # Inspect the actual reset before consuming the private fast-policy extension.
                        self.supports_recording = (
                            len(obs) == 1 and not fast_version and fast_interval is None
                            and supports_snapshot(meta, reset=True)
                        )
                        extension = self._split_fast_extension(obs, info)
                        if extension is not None:
                            self.supports_recording = False
                        if self._record_dispatch:
                            if len(obs) != 1 or fast_version or extension is not None:
                                raise ValueError('Realtime replay requires a single seat without fast policy')
                            validate_snapshot(meta)
                        with self._snapshots_changed:
                            self._latest = (obs, {}, {'__all__': self._terminal}, info)
                            self._fast_interval = fast_interval
                            self._fast_version = fast_version
                            self._vision_only = vision_only
                            self._fast_snapshot = extension
                            self._fast_delegations = 0
                            self._fast_subscription_sequence = 0
                            self._observing_ready = True
                            self._capture_history = capture_history
                            self._reset_v2(obs, meta, extension, fast_version)
                            if capture_history:
                                self._history.start_window(meta['observation_seq'], meta['simulation_time'])
                                self._history.append(_camera_snapshot(obs, meta))
                            self._snapshots_changed.notify_all()
                        # Replay owns a paused transport from the very first reset.
                        # An empty schedule is a valid zero-step partial recording.
                        self._active = (not self._terminal and self._replay_schedule is None
                                        and self._v2_playback is None)
                        future.set_result(deepcopy((obs, info)))
                    elif kind == 'step':
                        if self._v2_playback is not None:
                            raise RuntimeError('Realtime replay v2 requires recorded deliveries')
                        future.set_result(self._submit(*payload))
                    elif kind == 'replay_v2_delivery':
                        future.set_result(self._replay_v2_delivery(payload))
                    else:
                        raise RuntimeError('unknown realtime owner operation')
                except Exception as exc:
                    future.set_exception(exc)
                    if self._error is not None:
                        return
                    if kind == 'reset':
                        self._active = False
        except Exception as exc:
            with self._snapshots_changed:
                self._error = exc
                self._snapshots_changed.notify_all()
        finally:
            if not self._closed:
                try:
                    self._close()
                except Exception:
                    pass
            while True:
                try:
                    _, _, future = self._requests.get_nowait()
                except queue.Empty:
                    break
                future.set_exception(RuntimeError('realtime owner stopped'))

    @staticmethod
    def _require_protocol(meta):
        if meta.get('protocol_version') != PROTOCOL_VERSION or not meta.get('episode_epoch'):
            raise RuntimeError('Player does not support AgentArk realtime protocol v1; rebuild the base Player')

    def _advance(self, command):
        try:
            with self._snapshots_changed:
                subscription = self._pending_fast_subscription
                self._pending_fast_subscription = None
                if subscription is not None:
                    command = {**(command or {}), 'fast_policy_subscription': subscription}
                recorder = self._v2_recorder
                wire = None
                if recorder is not None and command and not recorder.stopped:
                    try:
                        before = clock(snapshot_metadata(self._latest[0], self._latest[3]))
                        wire = command_for_tape(command, self._v2_seat)
                    except Exception:
                        # Replay evidence must not prevent the actual command
                        # or subscription from reaching Unity.
                        recorder.stopped = True
            result = self._tick(command)
            obs, rewards, done, info = result
            meta = snapshot_metadata(obs, info)
            self._require_protocol(meta)
            if meta['episode_epoch'] != self._epoch:
                raise RuntimeError('Unity changed realtime episode without a foreground reset')
        except Exception as exc:
            with self._snapshots_changed:
                self._error = exc
                self._snapshots_changed.notify_all()
            raise
        extension = self._split_fast_extension(obs, info)
        with self._snapshots_changed:
            if wire is not None and self._v2_recorder is recorder:
                try:
                    recorder.append({
                        'kind': 'exchange', 'clock': list(before), 'command': wire,
                        'after': list(clock(meta)), 'state': playback_state(meta, extension),
                    })
                except Exception:
                    recorder.stopped = True
            for uid, reward in rewards.items():
                self._rewards[uid] = self._rewards.get(uid, 0.0) + float(reward)
            self._func_errors.update((info or {}).get('func_render_errors', {}))
            for uid, value in obs.items():
                messages = value.get('step_msg') or []
                if isinstance(messages, str):
                    messages = [messages]
                if messages:
                    retained = self._messages.setdefault(uid, [])
                    retained.extend(messages)
                    # Keep feedback bounded independently of the image mailbox.
                    self._messages[uid] = retained[-256:]
            self._latest = result
            self._fast_snapshot = extension
            self._terminal = bool(done.get('__all__', False) or meta.get('terminal'))
            if self._capture_history:
                self._history.append(_camera_snapshot(obs, meta))
            if self._capture_history or self._fast_interval is not None:
                self._snapshots_changed.notify_all()
        if self._terminal:
            self._active = False

    def _advance_to_dispatch(self, observation_seq):
        """Drive only the missing heartbeats, never an action from the recorded epoch."""
        turn = self._replay_turn
        if turn >= len(self._replay_schedule):
            raise RuntimeError(f'Realtime replay exhausted its recorded actions at turn {turn}')
        dispatch = self._replay_schedule[turn]
        current = clock(snapshot_metadata(self._latest[0], self._latest[3]))
        if current != dispatch.decision or observation_seq != current[1]:
            raise RuntimeError(f'Realtime replay decision mismatch at turn {turn}: '
                               f'expected {dispatch.decision}, got {current} based on {observation_seq}')
        while current != dispatch.boundary:
            if (self._terminal or current[0] > dispatch.boundary[0] or current[1] >= dispatch.boundary[1]
                    or self._timed_out):
                raise RuntimeError(f'Unreachable realtime dispatch at turn {turn}: '
                                   f'expected {dispatch.boundary}, got {current}')
            self._advance(None)
            previous = current
            current = clock(snapshot_metadata(self._latest[0], self._latest[3]))
            if current[0] < previous[0] or current[1] <= previous[1]:
                raise RuntimeError(f'Realtime replay clock failed to advance at turn {turn}')
            self._replay_heartbeats += 1
        if self._timed_out:
            raise RuntimeError('Realtime replay owner timed out before dispatch')
        if dispatch.sent != (not self._terminal):
            raise RuntimeError(f'Realtime replay terminal state mismatch before dispatch at turn {turn}')

    def _submit(self, actions, expected_epoch, observation_seq, info, auto_record):
        if self._mode == 'sync':
            return self._synchronous_step(actions, info=info), None
        if self._latest is None:
            raise RuntimeError('reset must precede realtime step')
        if expected_epoch is not None and expected_epoch != self._epoch:
            raise ValueError('stale realtime action: episode_epoch does not match its observation')
        if self._replay_schedule is not None:
            self._advance_to_dispatch(observation_seq)
        dispatch = None
        if self._record_dispatch or (auto_record and self.supports_recording):
            before = snapshot_metadata(self._latest[0], self._latest[3])
            if self._record_dispatch or (self._fast_snapshot is None and supports_snapshot(before)):
                tick, seq = validate_snapshot(before)
                dispatch = {'simulation_tick': tick, 'observation_seq': seq, 'sent': not self._terminal}
        command = None
        if not self._terminal:
            self._sequence += 1
            latest_meta = snapshot_metadata(self._latest[0], self._latest[3])
            command = {
                'protocol_version': PROTOCOL_VERSION,
                'episode_epoch': self._epoch,
                'command_seq': self._sequence,
                'observation_seq': observation_seq if observation_seq is not None else latest_meta['observation_seq'],
                'actions': actions,
            }
            self._advance(command)
            until = time.monotonic() + self._timeout
            while not self._terminal and snapshot_metadata(self._latest[0], self._latest[3]).get('last_command_seq', -1) < self._sequence:
                if time.monotonic() >= until:
                    raise RuntimeError('realtime command was not acknowledged by the Player')
                self._advance(None)
        result = self._consume(info)
        self._annotate_ordinary_result(result, command)
        with self._snapshots_changed:
            window = self._take_history_window(result[3]['realtime'])
            self._record_v2_cut(result, 'ordinary', command['actions'] if command else None)
        if dispatch is not None and (self._record_dispatch or (
                self._fast_snapshot is None and supports_snapshot(result[3]['realtime']))):
            # Keep transport audit data out of the observations and message history.
            validate_snapshot(result[3]['realtime'])
            result[3]['realtime']['dispatch'] = dispatch
            if self._replay_schedule is not None:
                self._replay_turn += 1
        return result, window

    @staticmethod
    def _annotate_ordinary_result(result, command):
        if command is None:
            result[3]['realtime']['action_rejected'] = 'terminal'
            result[3]['realtime']['action_applied'] = False
        else:
            result[3]['realtime']['submitted_command_seq'] = command['command_seq']
            result[3]['realtime']['based_on_observation_seq'] = command['observation_seq']
            result[3]['realtime']['action_applied'] = (
                result[3]['realtime'].get('last_applied_command_seq') == command['command_seq']
            )
        for value in result[0].values():
            value['realtime'] = deepcopy(result[3]['realtime'])
            if not result[3]['realtime']['action_applied']:
                status = result[3]['realtime'].get('command_status')
                if result[3]['realtime'].get('terminal') or command is None:
                    reason = 'the episode terminated before the command could be applied'
                else:
                    reason = {
                        'rejected_busy': 'another logical action is still running',
                        'rejected_empty_source': 'the submission contained no executable action',
                        'rejected_epoch': 'the command belongs to a different episode',
                        'rejected_sequence': 'the command was duplicated or outdated',
                        'rejected_observation': 'the observation reference was invalid',
                        'rejected_budget': 'the action budget was exhausted',
                        'rejected_terminal': 'the episode had already terminated',
                    }.get(status, 'the environment rejected the command')
                old_context = value.get('step_context')
                value['step_context'] = (str(old_context) + '\n' if old_context else '') + (
                    '<action_feedback>The submitted action was not executed because '
                    + reason + '.</action_feedback>'
                )

    def _reset_v2(self, obs, meta, extension, version):
        if self._v2_playback is None and self._record_v2 is None:
            return
        try:
            snapshot = {key: value for key, value in meta.items() if key != 'fast_policy'}
            actions = snapshot.get('logical_actions')
            sim_time = snapshot.get('simulation_time')
            supported = (len(obs) == 1 and version in (1, 2) and isinstance(extension, dict)
                         and extension.get('version') == version and supports_snapshot(snapshot, reset=True)
                         and type(actions) is int and actions >= 0
                         and type(sim_time) in (int, float) and math.isfinite(sim_time))
            if not supported:
                raise ValueError('Realtime replay v2 requires a single-seat fast-policy handshake')
            self._v2_seat = next(iter(obs))
            event = {'kind': 'reset', 'clock': list(clock(meta)), 'state': playback_state(meta, extension)}
            if self._v2_playback is not None:
                self._require_v2_event(event)
                self._v2_cursor += 1
                return
            if self._v2_recorder is None:
                self._v2_recorder = RealtimeTapeRecorder(version)
            elif self._v2_recorder.version != version:
                raise ValueError('Realtime replay v2 fast-policy version changed during the rollout')
            self._v2_recorder.append(event)
        except Exception:
            if self._record_v2 is True or self._v2_playback is not None:
                raise
            if self._v2_recorder is not None:
                self._v2_recorder.stopped = True

    def _record_v2_cut(self, result, kind, sent_actions):
        recorder = self._v2_recorder
        if recorder is None or recorder.stopped:
            return
        try:
            meta = result[3]['realtime']
            event = {
                'kind': 'cut', 'clock': list(clock(meta)), 'delivery': kind,
                'state': playback_state(meta, self._fast_snapshot),
                'outcome': playback_outcome(result, self._v2_seat),
                'sent_actions': actions_for_tape(sent_actions, self._v2_seat),
            }
            if kind == 'fast':
                event['fast_policy'] = {key: deepcopy(value) for key, value in result[3]['fast_policy'].items()
                                        if key != 'episode_epoch'}
            recorder.append(event)
        except Exception:
            recorder.stopped = True

    def _require_v2_event(self, actual):
        if self._v2_cursor >= len(self._v2_playback):
            raise RuntimeError(f'Realtime replay v2 exhausted at event {self._v2_cursor}')
        expected = self._v2_playback[self._v2_cursor]
        if expected != actual:
            fields = ', '.join(key for key in sorted(expected.keys() | actual.keys())
                               if expected.get(key) != actual.get(key))
            raise RuntimeError(f'Realtime replay v2 mismatch at event {self._v2_cursor}: {fields}')

    def _advance_v2_to(self, target):
        current = clock(snapshot_metadata(self._latest[0], self._latest[3]))
        while current != target:
            if self._terminal or self._timed_out or current[0] > target[0] or current[1] >= target[1]:
                raise RuntimeError(f'Unreachable realtime replay v2 clock at event {self._v2_cursor}: '
                                   f'expected {target}, got {current}')
            self._advance(None)
            observed = clock(snapshot_metadata(self._latest[0], self._latest[3]))
            if observed[0] < current[0] or observed[1] <= current[1]:
                raise RuntimeError(f'Realtime replay v2 clock failed to advance at event {self._v2_cursor}')
            current = observed
            self._replay_heartbeats += 1

    def _replay_v2_delivery(self, info):
        if self._v2_playback is None or self._latest is None:
            raise RuntimeError('Realtime replay v2 requires a tape and a reset Player')
        command = None
        while self._v2_cursor < len(self._v2_playback):
            event = self._v2_playback[self._v2_cursor]
            if event['kind'] == 'reset':
                raise RuntimeError(f'Realtime replay v2 expected reset before event {self._v2_cursor}')
            at = tuple(event['clock'])
            self._advance_v2_to(at)
            if event['kind'] == 'exchange':
                if self._terminal:
                    raise RuntimeError(f'Realtime replay v2 cannot send after terminal at event {self._v2_cursor}')
                outgoing = command_from_tape(event['command'], self._v2_seat, self._epoch)
                if 'actions' in outgoing:
                    command = outgoing
                self._advance(outgoing)
                self._replay_heartbeats += 1
                meta = snapshot_metadata(self._latest[0], self._latest[3])
                self._require_v2_event({**event, 'after': list(clock(meta)),
                                        'state': playback_state(meta, self._fast_snapshot)})
                self._v2_cursor += 1
                continue
            result = self._consume(info)
            delivery = event['delivery']
            sent = command['actions'] if command is not None else {}
            if delivery == 'ordinary':
                self._annotate_ordinary_result(result, command)
            else:
                result[3]['fast_policy'] = {**deepcopy(event['fast_policy']), 'episode_epoch': self._epoch}
            meta = result[3]['realtime']
            self._require_v2_event({
                **event, 'state': playback_state(meta, self._fast_snapshot),
                'outcome': playback_outcome(result, self._v2_seat),
                'sent_actions': actions_for_tape(sent, self._v2_seat),
            })
            self._v2_cursor += 1
            return result, self._take_history_window(meta), sent, delivery
        raise RuntimeError(f'Realtime replay v2 exhausted at event {self._v2_cursor}')

    def _take_history_window(self, meta):
        if not self._capture_history:
            return None
        sequence = meta['observation_seq']
        window = self._history.window(self._history.delivered_sequence + 1, sequence)
        self._history.start_window(sequence, meta['simulation_time'])
        return window

    def _consume(self, caller_info):
        obs, _, done, info = deepcopy(self._latest)
        for uid, value in obs.items():
            if self._messages.get(uid):
                value['step_msg'] = self._messages[uid]
        output_info = dict(caller_info)
        output_info.update(info or {})
        if self._func_errors:
            output_info['func_render_errors'] = dict(self._func_errors)
        output_info['realtime'] = deepcopy(snapshot_metadata(obs, info))
        output_info['realtime']['delivered_monotonic'] = time.monotonic()
        result = (obs, dict(self._rewards), done, output_info)
        self._rewards = {}
        self._messages = {}
        self._func_errors = {}
        return result
