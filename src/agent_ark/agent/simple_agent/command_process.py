"""Supervised local shell for trusted commands. This is not a security sandbox."""
from __future__ import annotations

import base64
import codecs
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading


def command_environment(root: Path, extra=None, *, path_prefix=(), online_packages=False,
                        python_executable: Path | None = None) -> dict[str, str]:
    """Build a clean environment. Extensions come only from the trusted caller."""
    directory = str(root)
    python = Path(python_executable or sys.executable).parent
    env = dict(HOME=directory, TEMP=directory, TMP=directory, TMPDIR=directory,
               PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               UV_OFFLINE="1", UV_NO_CONFIG="1", UV_NO_PYTHON_DOWNLOADS="1")
    if os.name == "nt":
        system = Path(os.environ["SystemRoot"])
        system32 = system / "System32"
        prefix = python.parent if python_executable and python.name.lower() == "scripts" else python
        libraries = (prefix / "Scripts", prefix / "DLLs", prefix / "Library" / "bin")
        if python_executable is not None:
            libraries = tuple(path for path in libraries if path != python and path.is_dir())
        env.update(SystemRoot=str(system), WINDIR=str(system), USERPROFILE=directory,
                   APPDATA=directory, LOCALAPPDATA=directory, COMSPEC=str(system32 / "cmd.exe"),
                   PATHEXT=".COM;.EXE;.BAT;.CMD", PATH=os.pathsep.join(map(str, (
                       *libraries, system32, system32 / "WindowsPowerShell" / "v1.0", system))))
    else:
        env.update(LANG="C.UTF-8", PATH=os.defpath)
    if python_executable is not None:
        env["AGENTARK_PYTHON"] = str(python_executable)
        path_prefix = (python, *path_prefix)
    else:
        path_prefix = (*path_prefix, python)
    env["PATH"] = os.pathsep.join((*map(str, path_prefix), env["PATH"]))
    for name, value in (extra or {}).items():
        if (type(name) is not str or not name.isidentifier() or type(value) is not str or "\0" in value
                or name.upper() in {key.upper() for key in env}):
            raise ValueError("Invalid or reserved command environment entry")
        env[name] = value
    env.setdefault("PIP_REQUIRE_VIRTUALENV", "1")
    if online_packages:
        del env["PIP_NO_INDEX"], env["UV_OFFLINE"]
    return env


# Gate execution on one *unbuffered* byte. The supervisor attaches the job
# before releasing the gate. stdin after that byte belongs to the command.
_GATE = """import os, subprocess, sys
if os.read(0, 1) != b'!':
    sys.exit(1)
sys.exit(subprocess.call(sys.argv[1:], stdin=sys.stdin, stdout=sys.stdout,
                         stderr=sys.stderr, creationflags=subprocess.CREATE_NO_WINDOW))
"""


class _WindowsJob:
    def __init__(self, process):
        import ctypes
        from ctypes.wintypes import DWORD, HANDLE

        size = ctypes.c_size_t

        class BasicLimits(ctypes.Structure):
            _fields_ = [("time_limits", ctypes.c_longlong * 2), ("flags", DWORD),
                        ("working_set", size * 2), ("active_processes", DWORD), ("affinity", size),
                        ("priority", DWORD), ("scheduling_class", DWORD)]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_ulonglong * 6),
                        ("memory_limits", size * 4)]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.restype = HANDLE
        self.handle = HANDLE(self.kernel.CreateJobObjectW(None, None))
        if not self.handle:
            raise OSError("Could not create command job")
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, including owner crashes.
        if (not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                or not self.kernel.AssignProcessToJobObject(self.handle, HANDLE(process._handle))):
            self.kernel.CloseHandle(self.handle)
            raise OSError("Could not supervise command process")

    def terminate(self):
        self.kernel.TerminateJobObject(self.handle, 1)
        self.kernel.CloseHandle(self.handle)


def _argv(cmd: str, env: dict[str, str], shell: Path | None = None) -> list[str]:
    if os.name != "nt":
        return [str(shell or "/bin/sh"), "-c", cmd]
    shell = shell or Path(env["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    prefix = ("[Console]::OutputEncoding = [Console]::InputEncoding = "
              "$OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
              "$ProgressPreference = 'SilentlyContinue'\n")
    # A Windows venv redirector could start another process before job assignment.
    encoded = base64.b64encode((prefix + cmd).encode("utf-16-le")).decode("ascii")
    argv = [sys._base_executable, "-I", "-S", "-B", "-c", _GATE, str(shell),
            "-NoLogo", "-NoProfile", "-NonInteractive", "-OutputFormat", "Text", "-EncodedCommand", encoded]
    if len(subprocess.list2cmdline(argv).encode("utf-16-le")) > 2 * 32766:
        raise ValueError("Command length exceeds the Windows process limit")
    return argv


class CommandProcess:
    """One shell job, with finite lifetime, bounded pipes and incremental output."""

    def __init__(self, cmd, *, cwd, env, timeout_seconds, max_output_bytes, shell=None):
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._input = queue.Queue(maxsize=2)
        self._eof = False
        self._output = bytearray()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._truncated = False
        self._limit = max_output_bytes
        self._status = "running"
        self._job = None
        self._process = subprocess.Popen(
            _argv(cmd, env, shell), cwd=cwd, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
            start_new_session=os.name != "nt", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            if os.name == "nt":
                self._job = _WindowsJob(self._process)
                self._process.stdin.write(b"!")
            self._reader = threading.Thread(target=self._read, daemon=True)
            self._writer = threading.Thread(target=self._write, daemon=True)
            self._reader.start()
            self._writer.start()
            threading.Thread(target=self._watch, args=(timeout_seconds,), daemon=True).start()
        except BaseException:
            self._terminate("cancelled")
            self._process.wait()
            self._process.stdin.close()
            self._process.stdout.close()
            raise

    def _read(self):
        # Always drain the pipe. A large or binary stream cannot block the
        # producer just because the model has not polled yet.
        with self._process.stdout as stream:
            while chunk := stream.read(16_384):
                with self._lock:
                    room = self._limit - len(self._output)
                    self._output.extend(chunk[:room])
                    self._truncated |= len(chunk) > room

    def _write(self):
        try:
            with self._process.stdin as stream:
                while True:
                    data, eof = self._input.get()
                    while data:
                        data = data[stream.write(data):]
                    if eof:
                        return
        except OSError:
            pass  # Child already exited or closed stdin.

    def _terminate(self, reason):
        with self._lock:
            if self._status != "running":
                return
            self._status = reason
            if self._job:
                self._job.terminate()
            elif os.name == "nt":
                self._process.kill()  # Failed to attach. Gate still closed.
            else:
                try:
                    os.killpg(self._process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def _watch(self, timeout):
        try:
            self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._terminate("timeout")
            self._process.wait()
        # Reap background descendants even when the shell exited normally.
        self._terminate("exited")
        try:
            self._input.put_nowait((b"", True))
        except queue.Full:
            pass  # An outstanding write will see the closed pipe.
        self._writer.join(timeout=.5)
        self._reader.join(timeout=.5)
        self._done.set()

    def cancel(self):
        self._terminate("cancelled")
        self._done.wait(timeout=2)

    def poll(self, seconds: float, *, data=b"", eof=False):
        if data or eof:
            with self._lock:
                if self._eof or not self._writer.is_alive() or self._status != "running":
                    raise ValueError("Command stdin is closed")
                try:
                    self._input.put_nowait((data, eof))
                except queue.Full:
                    raise ValueError("Command stdin is busy") from None
                self._eof = eof
        self._done.wait(seconds)
        with self._lock:
            done = self._done.is_set()
            result = dict(output=self._decoder.decode(self._output, final=done or self._truncated),
                          truncated=self._truncated, status="running")
            self._output.clear()
            self._truncated = False
            if done:
                result.update(status=self._status, exit_code=self._process.returncode)
            return result
