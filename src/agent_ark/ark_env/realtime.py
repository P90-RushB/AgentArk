"""Opt-in continuously driven environments; synchronous environments never use this module.

The worker owns all Unity calls.  Model inference runs on the caller's thread;
only immutable commands and observation snapshots cross the ownership boundary.
"""
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from copy import deepcopy
import math
import queue
import threading
import time


PROTOCOL_VERSION = 1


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
    Background ticks keep only one image snapshot. Rewards and bounded messages
    are accumulated until the caller consumes a result.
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
        self._thread = threading.Thread(target=self._run, name='agentark-realtime-owner', daemon=True)
        self._thread.start()

    @property
    def is_owner_thread(self):
        return threading.current_thread() is self._thread

    def reset(self, **kwargs):
        return self._call('reset', deepcopy(kwargs))

    def step(self, actions, *, expected_epoch=None, observation_seq=None, info=None):
        return self._call('step', (deepcopy(actions), expected_epoch, observation_seq, deepcopy(info or {})))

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
            self._requests.put((kind, payload, future))
            try:
                return future.result(timeout=self._timeout)
            except FutureTimeoutError as exc:
                # The operation remains owned by the same worker. Never start
                # a second driver or call Unity.close from this caller thread.
                self._timed_out = True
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
                        self._terminal = False
                        self._latest = (obs, {}, {'__all__': False}, info)
                        self._rewards = {}
                        self._messages = {}
                        self._func_errors = {}
                        self._active = True
                        future.set_result(deepcopy((obs, info)))
                    elif kind == 'step':
                        future.set_result(self._submit(*payload))
                    else:
                        raise RuntimeError('unknown realtime owner operation')
                except Exception as exc:
                    future.set_exception(exc)
                    if kind == 'reset':
                        self._active = False
        except Exception as exc:
            self._error = exc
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
        result = self._tick(command)
        obs, rewards, done, info = result
        meta = snapshot_metadata(obs, info)
        self._require_protocol(meta)
        if meta['episode_epoch'] != self._epoch:
            raise RuntimeError('Unity changed realtime episode without a foreground reset')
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
        self._terminal = bool(done.get('__all__', False) or meta.get('terminal'))
        if self._terminal:
            self._active = False

    def _submit(self, actions, expected_epoch, observation_seq, info):
        if self._mode == 'sync':
            return self._synchronous_step(actions, info=info)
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
        return result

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
