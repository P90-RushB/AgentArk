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


def validate_realtime_config(config):
    """Validate the effective contract without changing old synchronous defaults."""
    if execution_mode(config) == 'sync':
        return None
    rt = config.get('realtime')
    if not isinstance(rt, dict):
        raise ValueError('realtime execution requires a task-authored realtime mapping')
    try:
        if isinstance(rt.get('transport_interval_seconds'), bool) or isinstance(rt.get('max_episode_sim_seconds'), bool):
            raise ValueError('boolean timing values are invalid')
        interval = float(rt.get('transport_interval_seconds', 0.1))
        deadline = float(rt['max_episode_sim_seconds'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('realtime.max_episode_sim_seconds must be explicitly positive') from exc
    if not math.isfinite(interval) or not 0.02 <= interval <= 1.0:
        raise ValueError('realtime.transport_interval_seconds must be between 0.02 and 1')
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

    def __init__(self, reset, tick, close, *, synchronous_step=None, timeout=150.0):
        self._reset = reset
        self._tick = tick
        self._close = close
        self._synchronous_step = synchronous_step
        self._timeout = float(timeout)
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
        self._thread = threading.Thread(target=self._run, name='agentark-realtime-owner', daemon=True)
        self._thread.start()

    @property
    def is_owner_thread(self):
        return threading.current_thread() is self._thread

    def reset(self, **kwargs):
        return self._call('reset', deepcopy(kwargs))

    def step(self, actions, *, expected_epoch=None, observation_seq=None, info=None, include_window=False):
        result, window = self._call('step', (deepcopy(actions), expected_epoch, observation_seq, deepcopy(info or {})))
        return (result, window) if include_window else result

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
            self._snapshots_changed.notify_all()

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
            future = Future()
            if kind in ('reset', 'close'):
                self._invalidate_observers()
            self._requests.put((kind, payload, future))
            try:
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

    def _run(self):
        try:
            while True:
                try:
                    request = self._requests.get(block=not self._active)
                except queue.Empty:
                    self._advance(None)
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
                        obs, info = self._reset(**payload)
                        if info.pop('_realtime_worker_sync', False):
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
                        with self._snapshots_changed:
                            self._latest = (obs, {}, {'__all__': self._terminal}, info)
                            self._observing_ready = True
                            self._capture_history = capture_history
                            if capture_history:
                                self._history.start_window(meta['observation_seq'], meta['simulation_time'])
                                self._history.append(_camera_snapshot(obs, meta))
                            self._snapshots_changed.notify_all()
                        self._active = not self._terminal
                        future.set_result(deepcopy((obs, info)))
                    elif kind == 'step':
                        future.set_result(self._submit(*payload))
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
        with self._snapshots_changed:
            self._latest = result
            self._terminal = bool(done.get('__all__', False) or meta.get('terminal'))
            if self._capture_history:
                self._history.append(_camera_snapshot(obs, meta))
                self._snapshots_changed.notify_all()
        if self._terminal:
            self._active = False

    def _submit(self, actions, expected_epoch, observation_seq, info):
        if self._mode == 'sync':
            return self._synchronous_step(actions, info=info), None
        if self._latest is None:
            raise RuntimeError('reset must precede realtime step')
        if expected_epoch is not None and expected_epoch != self._epoch:
            raise ValueError('stale realtime action: episode_epoch does not match its observation')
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
        window = None
        if self._capture_history:
            meta = result[3]['realtime']
            sequence = meta['observation_seq']
            with self._snapshots_changed:
                window = self._history.window(self._history.delivered_sequence + 1, sequence)
                self._history.start_window(sequence, meta['simulation_time'])
        return result, window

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
