"""Own one opt-in controller until its last acknowledged action is collected."""

from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from threading import Event, Lock, Thread, current_thread


BACKGROUND_MAX_SIM_MS = 300_000
BACKGROUND_MAX_WALL_SECONDS = 600
BACKGROUND_MAX_ACTIONS = 512


@dataclass(frozen=True)
class BackgroundSnapshot:
    """One detached view, with a cursor valid only for its controller session."""

    cursor: int
    transition: tuple
    finished: bool


class BackgroundObservations:
    """Keep the latest committed view and the message deltas between cuts."""

    def __init__(self):
        self._lock = Lock()
        self._latest = None
        self._messages = []
        self._message_ends = [0]
        self._delta_seat = None

    def publish(self, transition, *, delta_seat=None):
        obs, reward, done, info = transition
        # The final controller result has extra fields added after settlement.
        # Give the journal its own maps so these cannot change a prior view.
        view = {key: dict(value) for key, value in obs.items()}
        with self._lock:
            if delta_seat is not None:
                self._delta_seat = delta_seat
                self._messages.extend(view[delta_seat].pop('messages', ()) or ())
            self._message_ends.append(len(self._messages))
            self._latest = (view, dict(reward), dict(done), dict(info))

    def _validate_after(self, after):
        if type(after) is not int or not 0 <= after < len(self._message_ends):
            raise ValueError('Invalid background observation cursor')

    def validate_after(self, after):
        with self._lock:
            self._validate_after(after)

    def peek(self, after, *, finished):
        with self._lock:
            self._validate_after(after)
            cursor = len(self._message_ends) - 1
            if after == cursor:
                return None
            latest = self._latest
            seat = self._delta_seat
            messages = self._messages[self._message_ends[after]:]
        # Copy outside the journal lock so serializing a model observation
        # cannot block the controller's next physical action.
        obs, reward, done, info = deepcopy(latest)
        if seat is not None:
            obs[seat]['messages'] = deepcopy(messages)
        return BackgroundSnapshot(cursor, (obs, reward, done, info), finished)

    def finish(self, transition, after):
        with self._lock:
            self._validate_after(after)
            cursor = len(self._message_ends) - 1
            seat = self._delta_seat
            messages = self._messages[self._message_ends[after]:]
        obs, reward, done, info = transition
        if seat is not None:
            # Settlement and replay always keep the full action/reward group.
            # Only model-facing message deltas use the observation cursor.
            obs[seat]['messages'] = messages
        info['background_controller']['cursor'] = cursor
        return obs, reward, done, info


class BackgroundController:
    """A nonblocking handle. ArkEnv owns the result and releases it once."""

    def __init__(self, run, stop_requested, observations):
        self._run = run
        self._stop_requested = stop_requested
        self._observations = observations
        self._result = Future()
        self._thread = Thread(target=self._execute, name='AgentArk background controller', daemon=True)

    def request_stop(self):
        """Drain any action already reserved in the transport's single slot."""
        self._stop_requested.set()

    def done(self):
        return self._result.done()

    def peek(self, after=0):
        """Return a detached view and unseen message deltas, without stopping."""
        return self._observations.peek(after, finished=self.done())

    def _execute(self):
        try:
            obs, reward, done, info = self._run()
            receipt = info['fast_policy']
            # A timeout or lost acknowledgement while a command may still be
            # executing is not permission to dispatch another physical move.
            safe = (not receipt['sent_to_unity'] or receipt['status'] == 'terminal'
                    or receipt.get('completion_tick') is not None
                    or receipt['status'].startswith('rejected_')
                    or receipt['status'] == 'dispatch_failed')
            info['background_controller'] = {
                'status': info['controller']['status'],
                'stop_requested': self._stop_requested.is_set(),
                'control_safe': safe,
            }
        except BaseException as exc:
            self._result.set_exception(exc)
        else:
            self._result.set_result((obs, reward, done, info))

    def _ensure_caller(self):
        if current_thread() is self._thread:
            raise RuntimeError('The background controller cannot take foreground ownership')

    def _wait(self):
        self._ensure_caller()
        self._thread.join()


class BackgroundOwnership:
    """Reserve the environment before launching and through final settlement."""

    def __init__(self):
        self._lock = Lock()
        self._foregrounds = 0
        self._job = None
        self._collecting = False
        self._fault = False
        self._closing = False

    def _check_available(self):
        if self._job is not None:
            raise RuntimeError('Collect the background controller before using foreground actions')
        if self._fault:
            raise RuntimeError('Background action outcome is unconfirmed; close this environment')
        if self._closing:
            raise RuntimeError('This environment is closing')

    @contextmanager
    def foreground(self):
        with self._lock:
            self._check_available()
            self._foregrounds += 1
        try:
            yield
        finally:
            with self._lock:
                self._foregrounds -= 1

    def start(self, run_factory):
        with self._lock:
            self._check_available()
            if self._foregrounds:
                raise RuntimeError('A foreground environment operation is running')
            stop_requested = Event()
            observations = BackgroundObservations()
            job = BackgroundController(
                run_factory(stop_requested, observations), stop_requested, observations,
            )
            self._job = job
            try:
                job._thread.start()
            except Exception:
                self._job = None
                raise
            except BaseException:
                # A caller interruption can occur after Thread.start has
                # launched the thread. Keep its reservation until collected.
                job.request_stop()
                raise
            return job

    def peek(self, after):
        with self._lock:
            job = self._job
        return job.peek(after) if job is not None else None

    def done(self):
        with self._lock:
            job = self._job
        return job is not None and job.done()

    def stop(self, after=0):
        with self._lock:
            job = self._job
            if job is None or self._collecting or self._closing:
                raise RuntimeError('No uncollected background controller')
            job._ensure_caller()
            job._observations.validate_after(after)
            self._collecting = True
            job.request_stop()
        fault = True
        try:
            job._wait()
            transition = job._observations.finish(job._result.result(), after)
            fault = not transition[3]['background_controller']['control_safe']
            return transition
        finally:
            with self._lock:
                if self._job is job:
                    # If the caller was interrupted while joining, the still
                    # owned job can be collected by a later stop or close.
                    if job.done():
                        self._job = None
                        self._fault = fault
                    self._collecting = False

    @contextmanager
    def close(self):
        with self._lock:
            if self._closing:
                raise RuntimeError('This environment is closing')
            job = self._job
            if job is not None:
                job._ensure_caller()
                job.request_stop()
            self._closing = True
        closed = False
        try:
            if job is not None:
                job._wait()
            yield
            closed = True
        finally:
            with self._lock:
                self._closing = False
                if closed:
                    self._fault = False
                    self._job = None
                    self._collecting = False


def ownership(env):
    # Most environments initialize this in __init__. The fallback accommodates
    # callers constructing lightweight ArkEnv fixtures without a Unity Player.
    state = getattr(env, '_background_ownership', None)
    if state is None:
        state = env.__dict__.setdefault('_background_ownership', BackgroundOwnership())
    return state


def foreground_only(method):
    @wraps(method)
    def run(env, *args, **kwargs):
        with ownership(env).foreground():
            return method(env, *args, **kwargs)
    return run
