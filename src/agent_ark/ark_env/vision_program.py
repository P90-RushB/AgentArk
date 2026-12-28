"""Opt-in Python policies for trusted, local research runs.

The local backend supervises process lifetime and deliberately supplies no host
observations other than RGB/timing. It runs as the current user. It cannot deny
filesystem, network or process access. Use an isolated machine for untrusted code.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import signal
import stat
import sys
import tempfile
import threading
import uuid

from .fast_policy_rules import (
    FastPolicyError, FastPolicyWorker, VISION_METADATA, _read_message, _vision_worker_env,
)

_MAX_ENTRY = 256 * 1024
DEFAULT_MAX_UNIQUE_PUBLICATIONS = 128
_MAX_ASSETS = 32
_MAX_PROGRAM_BYTES = 256 * 1024 * 1024
_MAX_CAPTURE_BYTES = 512 * 1024 * 1024


class VisionRuntimeError(ValueError):
    """A bounded, public diagnostic. Never include paths or child output."""


class VisionPublicationError(ValueError):
    """A public publication-quota diagnostic, without paths or source content."""


@dataclass(frozen=True)
class _Runtime:
    """Bind a workspace venv to a trusted base without copying the package tree."""

    python_executable: str
    base: Path = field(repr=False)
    sha256: str
    python_version: str
    numpy_version: str = ''
    packages_sha256: str = ''

    def audit(self):
        return dict(python_executable=self.python_executable, sha256=self.sha256,
                    python_version=self.python_version, numpy_version=self.numpy_version,
                    packages_sha256=self.packages_sha256)


@dataclass(frozen=True)
class VisionProgram:
    """One immutable, rollout-local publication. Source bytes never enter policy receipts."""

    policy_id: str
    entrypoint: str
    _files: tuple[tuple[str, bytes], ...] = field(repr=False)
    workspace: VisionWorkspace = field(repr=False, compare=False)
    _runtime: _Runtime | None = field(default=None, repr=False)

    def audit(self):
        """Evaluator-only evidence from the immutable publication, never the live directory."""
        return {
            'policy_id': self.policy_id,
            'entrypoint': self.entrypoint,
            'source': self._files[0][1].decode('utf-8'),
            'files': [dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                      for name, data in self._files],
            **({'runtime': self._runtime.audit()} if self._runtime else {}),
        }


def _regular(path, *, directory=False):
    meta = path.lstat()
    if (getattr(meta, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(meta.st_mode) if directory
                    else stat.S_ISREG(meta.st_mode) and meta.st_nlink == 1)):
        raise ValueError('A workspace path is not a regular file or directory.')
    return meta


def _path_parts(name):
    if (type(name) is not str or not 1 <= len(name) <= 240 or not name.isprintable()
            or ':' in name or '\\' in name or PureWindowsPath(name).is_reserved()):
        raise ValueError('Use a relative workspace path with forward slashes.')
    parts = name.split('/')
    for part in parts:
        if not part or part.endswith((' ', '.')) or PureWindowsPath(part).is_reserved():
            raise ValueError('Invalid workspace path component.')
    return parts


def _workspace_path(root, name):
    path = root
    for part in _path_parts(name):
        _regular(path, directory=True)
        path = path / part
    return path


def _read_asset(root, name, budget):
    path = _workspace_path(root, name)
    before = _regular(path)
    if before.st_size > budget:
        raise VisionPublicationError('Program exceeds the publication quota: '
                                     f'{before.st_size} requested bytes, {budget} bytes available in the snapshot.')
    with path.open('rb') as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError('Program file changed.')
        data = stream.read(before.st_size + 1)
    if len(data) != before.st_size:
        raise ValueError('Program file changed.')
    return data


_POSIX_PYTHON = re.compile(r'python(?:3(?:\.[0-9]{1,2}t?)?)?')


def validate_python_executable_path(value):
    """Pure syntax validation shared with the model-facing publication schema."""
    try:
        parts = _path_parts(value)
        if len(parts) >= 3 and not any(c in value for c in '*?"<>|'):
            if os.name == 'nt':
                if [part.lower() for part in parts[-2:]] == ['scripts', 'python.exe']:
                    return value
            elif parts[-2] == 'bin' and _POSIX_PYTHON.fullmatch(parts[-1]):
                return value
    except ValueError:
        pass
    raise VisionRuntimeError('Use a workspace-relative venv Python path with forward slashes.')


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.digest()


def _launcher_hash(path, base, actual, base_hash):
    """Accept only a stock venv launcher or a POSIX link to the chosen base."""
    if os.name != 'nt':
        # python -> python3 -> /approved/bin/python3 is common. Do not
        # traverse arbitrary symlink targets, even to check their contents.
        for _ in range(8):
            if not path.is_symlink():
                break
            target = Path(os.readlink(path))
            if target in (base, actual):
                return base_hash
            if not _POSIX_PYTHON.fullmatch(str(target)):
                raise ValueError()
            path = path.parent / target
        if not os.access(path, os.X_OK):
            raise ValueError()
        candidates = (actual,)
    else:
        scripts = base.parent / 'Lib' / 'venv' / 'scripts' / 'nt'
        candidates = (scripts / 'python.exe', scripts / 'venvlauncher.exe')
    size = _regular(path).st_size
    for candidate in candidates:
        if candidate.is_file() and size == candidate.stat().st_size:
            expected = base_hash if candidate == actual else _sha256(candidate)
            if _sha256(path) == expected:
                return expected
    raise ValueError()


def _bind_runtime(root, name, bases):
    if not bases:
        raise VisionRuntimeError('Workspace Python environments are disabled for this case.')
    validate_python_executable_path(name)
    try:
        path = _workspace_path(root, name)
        config = _read_asset(root, name.rsplit('/', 2)[0] + '/pyvenv.cfg', 16384)
        values = {}
        for line in config.decode('utf-8').splitlines():
            key, _, value = line.partition('=')
            key = key.strip().lower()
            if key in values:
                raise ValueError()
            values[key] = value.strip()
        if values.get('include-system-site-packages', '').lower() != 'false':
            raise ValueError()
        version = values.get('version', values.get('version_info', ''))
        if not re.fullmatch(r'3\.[0-9]{1,2}\.[0-9]{1,3}', version):
            raise ValueError()
        home = Path(values.get('home', ''))
        for base, (actual, base_hash) in bases.items():
            if home not in (base.parent, actual.parent):
                continue
            if 'executable' in values and Path(values['executable']) not in (base, actual):
                continue
            try:
                if base.resolve(strict=True) != actual or _sha256(actual) != base_hash:
                    continue
                launcher_hash = _launcher_hash(path, base, actual, base_hash)
            except (OSError, ValueError, RuntimeError):
                continue
            digest = hashlib.sha256(config + launcher_hash + base_hash)
            return _Runtime(name, actual, digest.hexdigest(), version)
    except (OSError, ValueError, RuntimeError):
        pass
    raise VisionRuntimeError('Use an intact local venv from an approved Python without system site packages.')


class VisionWorkspace:
    """Pair a per-seat shell directory with private, content-addressed policy snapshots."""

    def __init__(self, root, *, backend='local_experimental', python_executable=None, base_executables=(),
                 python_fingerprint=None, max_unique_publications=DEFAULT_MAX_UNIQUE_PUBLICATIONS,
                 deduplicate_program_bytes=False):
        if backend != 'local_experimental':
            raise ValueError('Unsupported vision program backend.')
        if type(max_unique_publications) is not int or max_unique_publications < 1:
            raise ValueError('Expected a positive max_unique_publications.')
        executable = Path(python_executable or sys.executable)
        if not executable.is_absolute() or not executable.is_file():
            raise ValueError('Supply an absolute, operator-approved Python executable.')
        self.backend = backend
        self.python_executable = executable
        self._python_fingerprint = dict(python_fingerprint) if python_fingerprint is not None else None
        self.root = Path(root).resolve(strict=True)
        _regular(self.root, directory=True)
        self._bases = {}
        for base in map(Path, base_executables):
            if not base.is_absolute() or not base.is_file() or not os.access(base, os.X_OK):
                raise ValueError('Supply absolute, operator-approved base Python executables.')
            actual = base.resolve(strict=True)
            if actual.is_relative_to(self.root):
                raise ValueError('Approve only Python bases outside the case workspace.')
            self._bases[base] = (actual, _sha256(actual))
        self._registry = {}
        self.max_unique_publications = max_unique_publications
        self._blobs = {} if deduplicate_program_bytes else None
        self._program_bytes = self._frame_bytes = 0
        self._frame_root = None
        self._index = None
        self._workers = set()
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._registry.clear()
            if self._blobs is not None:
                self._blobs.clear()
            if self._index is not None:
                self._index.close()
            workers = list(self._workers)
        for worker in workers:
            worker.close()

    def publish(self, entrypoint, assets=(), *, python_executable=None):
        if (type(entrypoint) is not str or not entrypoint.endswith('.py')
                or type(assets) not in (list, tuple) or len(assets) > _MAX_ASSETS
                or any(type(name) is not str for name in assets)):
            raise ValueError('Publish a .py entrypoint and at most 32 asset files.')
        names = [entrypoint, *sorted(assets)]
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError('Duplicate publication file.')
        snapshot = []
        size = 0
        try:
            for name in names:
                budget = _MAX_ENTRY if not snapshot else _MAX_PROGRAM_BYTES - size
                data = _read_asset(self.root, name, budget)
                snapshot.append((name, data))
                size += len(data)
            if not snapshot[0][1].decode('utf-8-sig').strip():
                raise ValueError('The entrypoint is empty.')
        except (OSError, UnicodeError):
            raise ValueError('Cannot read the requested workspace files.') from None
        file_manifest = [(name, hashlib.sha256(data).hexdigest()) for name, data in snapshot]
        manifest = file_manifest
        runtime = None
        if python_executable is not None:
            runtime = _bind_runtime(self.root, python_executable, self._bases)
            try:
                with tempfile.TemporaryDirectory(prefix='vision-probe-') as directory:
                    with self._launch(Path(directory), None, runtime) as probe:
                        runtime = replace(runtime, numpy_version=probe.numpy_version,
                                          packages_sha256=probe.packages_sha256)
            except (FastPolicyError, OSError):
                raise VisionRuntimeError('Check the venv uses CPython 3.9+ and has a working NumPy install.') from None
            manifest = [manifest, runtime.audit()]
        elif self._python_fingerprint is not None:
            manifest = [manifest, self._python_fingerprint]
        identity = json.dumps(manifest, separators=(',', ':')).encode('ascii')
        policy_id = hashlib.sha256(identity).hexdigest()
        with self._lock:
            if self._closed:
                raise ValueError('The vision workspace is closed.')
            if policy_id not in self._registry:
                if len(self._registry) >= self.max_unique_publications:
                    raise VisionPublicationError(
                        f'Publication budget exhausted: {len(self._registry)} of '
                        f'{self.max_unique_publications} unique programs. Reuse a previously published policy ID.')
                new_blobs = {}
                if self._blobs is not None:
                    shared = []
                    for (name, data), (_, digest) in zip(snapshot, file_manifest):
                        if digest in self._blobs:
                            data = self._blobs[digest]
                        else:
                            data = new_blobs.setdefault(digest, data)
                        shared.append((name, data))
                    snapshot = shared
                    size = sum(len(data) for data in new_blobs.values())
                if self._program_bytes + size > _MAX_PROGRAM_BYTES:
                    raise VisionPublicationError(
                        f'Publication byte budget exhausted: {self._program_bytes} bytes retained, '
                        f'{size} additional bytes requested, {_MAX_PROGRAM_BYTES} byte limit. '
                        'Reuse a previously published policy ID.')
                if self._blobs is not None:
                    self._blobs.update(new_blobs)
                self._registry[policy_id] = VisionProgram(policy_id, entrypoint, tuple(snapshot), self, runtime)
                self._program_bytes += size
            return self._registry[policy_id]

    def resolve(self, policy_id):
        with self._lock:
            if type(policy_id) is not str or policy_id not in self._registry:
                raise ValueError('Unknown policy ID for this workspace.')
            return self._registry[policy_id]

    def export_observation(self, image, *, seq, time_s):
        """Copy public pixels only and append their simulation clock to the frame index."""
        if not (1 <= image.width <= 2048 and 1 <= image.height <= 2048
                and type(seq) is int and seq >= 0 and type(time_s) in (float, int) and 0 <= time_s < float('inf')):
            raise ValueError('Invalid public observation.')
        from PIL import Image
        data = io.BytesIO()
        # Reconstruct without the source's embedded metadata.
        Image.frombytes('RGB', image.size, image.convert('RGB').tobytes()).save(data, 'PNG', compress_level=1)
        try:
            with self._lock:
                if self._closed or self._frame_bytes + data.tell() > _MAX_CAPTURE_BYTES:
                    raise ValueError('Frame quota exhausted or workspace closed.')
                _regular(self.root, directory=True)
                if self._frame_root is None:
                    target = self.root / ('frames-' + uuid.uuid4().hex)
                    target.mkdir()
                    self._index = (target / 'index.jsonl').open('x', encoding='utf-8')
                    self._frame_root = target
                _regular(self._frame_root, directory=True)
                path = self._frame_root / (uuid.uuid4().hex + '.png')
                with path.open('xb') as output:
                    output.write(data.getbuffer())
                record = dict(file=path.relative_to(self.root).as_posix(), seq=seq, time_s=time_s)
                self._frame_bytes += data.tell()
                self._index.write(json.dumps(record) + '\n')
                self._index.flush()
                return dict(record, index=self._frame_root.name + '/index.jsonl')
        except OSError:
            raise ValueError('Unable to write observation to workspace.') from None

    @contextmanager
    def worker(self, program, *, on_started=None):
        if self.resolve(program.policy_id) is not program:
            raise ValueError('Policy belongs to a different workspace.')
        runtime = program._runtime
        if runtime:
            try:
                current = _bind_runtime(self.root, runtime.python_executable, self._bases)
                if current != replace(runtime, numpy_version='', packages_sha256=''):
                    raise VisionRuntimeError('Runtime changed.')
            except VisionRuntimeError:
                raise FastPolicyError('invalid_runtime', 'The Python environment changed. Republish the policy.') from None
        with tempfile.TemporaryDirectory(prefix='vision-') as directory:
            path = Path(directory)
            for name, data in program._files:
                target = path / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
                target.chmod(stat.S_IREAD)
            with self._launch(path, program.entrypoint, runtime, on_started) as worker:
                yield worker

    @contextmanager
    def _launch(self, directory, entrypoint, runtime, on_started=None):
        worker = None

        def register(started):
            # Register before the child imports NumPy or executes any policy files.
            nonlocal worker
            worker = started
            with self._lock:
                if self._closed:
                    raise ValueError('The vision workspace is closed.')
                self._workers.add(worker)
            if on_started is not None:
                on_started(worker)

        # Model-created environments always run via an approved base. Only an
        # operator can supply a direct interpreter for the entire case.
        executable = runtime.base if runtime else self.python_executable
        venv = self.root / runtime.python_executable if runtime else None
        expected = runtime.audit() if runtime else self._python_fingerprint
        if runtime is None and expected is not None:
            try:
                valid = _sha256(executable).hex() == expected.get('sha256')
            except OSError:
                valid = False
            if not valid:
                raise FastPolicyError('invalid_runtime', 'The approved Python executable changed.')
        try:
            yield _VisionWorker(executable, directory, entrypoint, register, expected, venv)
        finally:
            if worker is not None:
                worker.close()
                with self._lock:
                    self._workers.discard(worker)


def probe_python_executable(executable, *, expected=None):
    """Verify an operator-selected interpreter in the actual supervised worker."""
    if type(executable) is not str or not executable.isprintable() or not Path(executable).is_absolute():
        raise VisionRuntimeError('Supply an absolute, operator-approved Python executable.')
    path = Path(executable)  # Preserve venv symlinks when launching Python.
    try:
        if ('..' in path.parts or not path.is_file() or not os.access(path, os.X_OK)
                or (os.name == 'nt' and path.suffix.lower() != '.exe')):
            raise VisionRuntimeError('Supply an existing, executable Python file.')
        digest = _sha256(path).hex()
        if expected is not None and digest != expected.get('sha256'):
            raise VisionRuntimeError('Approved Python executable changed since case preparation.')
        with tempfile.TemporaryDirectory(prefix='vision-probe-') as directory:
            with VisionWorkspace(directory, python_executable=path) as workspace:
                with workspace._launch(workspace.root, None, None) as probe:
                    result = dict(version=1, platform=sys.platform, sha256=digest,
                                  python_version=probe.python_version, numpy_version=probe.numpy_version,
                                  packages_sha256=probe.packages_sha256)
    except (OSError, FastPolicyError):
        raise VisionRuntimeError('Check the approved Python executable and its NumPy installation.') from None
    if expected is not None and result != expected:
        raise VisionRuntimeError('Approved Python environment changed since case preparation.')
    return result


class _VisionWorker(FastPolicyWorker):
    """Run an independent Python program with the existing bounded sample pipe."""

    def __init__(self, executable, directory, entrypoint, register, expected, venv):
        self._sensor_names = frozenset(VISION_METADATA)
        self._allow_rgb = self._vision_only = True
        self._job = None
        self._probe = entrypoint is None
        self._probe_executable = self._probe and venv is None
        env = _vision_worker_env()
        env.update(TEMP=str(directory), TMP=str(directory), TMPDIR=str(directory),
                   HOME=str(directory), USERPROFILE=str(directory))
        if os.name == 'nt':
            prefix = executable.parent
            system = Path(env['SystemRoot'])
            env['PATH'] = os.pathsep.join(map(str, (
                prefix, prefix / 'DLLs', prefix / 'Library' / 'bin', system / 'System32', system,
            )))
        bootstrap = Path(__file__).with_name('vision_worker.py').read_text(encoding='utf-8')
        setup = (entrypoint, str(venv) if venv else None, expected)
        command = [str(executable), '-I', '-S', '-B', '-c', bootstrap]
        self._gated = os.name == 'nt' and venv is None and (self._probe or expected is not None)
        if self._gated:
            # A Windows venv launcher can spawn a child before job assignment.
            # Start it only after the trusted parent belongs to our job.
            from agent_ark.agent.simple_agent.command_process import _GATE
            command = [sys._base_executable, '-I', '-S', '-B', '-c', _GATE, *command]
        self._start(command, setup, 5.0,
                    on_started=register, cwd=directory, env=env, start_new_session=os.name != 'nt')

    def _before_setup(self):
        if os.name != 'nt':
            return
        if self._gated:
            from agent_ark.agent.simple_agent.command_process import _WindowsJob
            try:
                self._job = _WindowsJob(self._process)
                self._process.stdin.write(b'!')
                self._process.stdin.flush()
            except OSError:
                raise FastPolicyError('worker_error', 'Could not start a supervised Python worker.') from None
            return
        import ctypes
        from ctypes.wintypes import HANDLE
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.restype = HANDLE
        self._kernel = kernel
        self._job = kernel.CreateJobObjectW(None, None)
        if not self._job or not kernel.AssignProcessToJobObject(HANDLE(self._job), HANDLE(self._process._handle)):
            if self._job:
                kernel.CloseHandle(HANDLE(self._job))
                self._job = None
            raise FastPolicyError('worker_error', 'Could not attach worker process to its job.')

    def _kill(self):
        if self._gated and self._job:
            self._job.terminate()
            self._job = None
        elif os.name == 'nt' and self._job:
            from ctypes.wintypes import HANDLE
            self._kernel.TerminateJobObject(HANDLE(self._job), 1)
            self._kernel.CloseHandle(HANDLE(self._job))
            self._job = None
        elif os.name != 'nt':
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        super()._kill()

    def _read_response(self):
        # Treat the entire response as untrusted, including exception strings and codes.
        reply = _read_message(self._process.stdout, 8192)
        if self._probe:
            if self._probe_executable:
                version = reply.pop('python_version', None) if type(reply) is dict else None
                if type(version) is not str or not re.fullmatch(r'[0-9][a-zA-Z0-9.+_-]{0,63}', version):
                    raise ValueError('Invalid Python version in probe reply.')
                self.python_version = version
            if (type(reply) is not dict or set(reply) != {'numpy_version', 'packages_sha256'}
                    or type(reply['numpy_version']) is not str
                    or not re.fullmatch(r'[0-9][a-zA-Z0-9.+_-]{0,63}', reply['numpy_version'])
                    or type(reply['packages_sha256']) is not str
                    or not re.fullmatch(r'[0-9a-f]{64}', reply['packages_sha256'])):
                raise ValueError('Invalid runtime probe reply.')
            self.numpy_version = reply['numpy_version']
            self.packages_sha256 = reply['packages_sha256']
            return {'ready': True}
        if reply == {'invalid_runtime': True}:
            return {'code': 'invalid_runtime', 'message': 'Check the Python environment and republish the policy.'}
        if type(reply) is dict and set(reply) == {'decision'}:
            return reply
        if type(reply) is dict and set(reply) == {'ready'} and reply['ready'] is True:
            return reply
        raise ValueError('Invalid policy reply.')

    def _decision(self, response):
        if type(response.get('decision')) is dict:
            return response['decision']
        return super()._decision(response)
