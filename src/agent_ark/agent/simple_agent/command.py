"""Optional shell tools for an explicitly trusted, caller-owned directory.

The local backend runs as the current user. Relative tool paths, a clean
environment and process supervision do not deny filesystem or network access.
Use an isolated executor for untrusted commands.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import threading
import time
from types import MappingProxyType
import uuid

from .command_process import CommandProcess, command_environment
from .tools import ToolError, ToolRegistry, _json, _path, _read_regular, _root, _safe_stat
from .types import ImagePart, TextPart, ToolSpec

_MIN_RECEIPT = len(_json(dict(output="", truncated=False, status="running", session_id="0" * 32)))
_MAX_COMMAND = 11_000


@dataclass(frozen=True, slots=True)
class CommandConfig:
    enabled: bool = False
    executor: str | None = None
    timeout_seconds: float = 300.0
    max_sessions: int = 4
    max_output_bytes: int = 8192
    profile: CommandProfile | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if (type(self.enabled) is not bool or self.executor not in (None, "local_experimental")
                or self.enabled and self.executor is None):
            raise ValueError("Command tools require explicit enabled and executor=local_experimental")
        if type(self.timeout_seconds) not in (int, float) or not 0 < self.timeout_seconds <= 3600:
            raise ValueError("Command timeout_seconds must be positive and at most 3600")
        if type(self.max_sessions) is not int or not 1 <= self.max_sessions <= 16:
            raise ValueError("Command max_sessions must be in [1, 16]")
        if type(self.max_output_bytes) is not int or not 1 <= self.max_output_bytes <= 65536:
            raise ValueError("Command max_output_bytes must be in [1, 65536]")
        if self.profile is not None and (not self.enabled or not isinstance(self.profile, CommandProfile)):
            raise ValueError("A CommandProfile requires explicit simple_agent.tools.command opt-in")

    @classmethod
    def from_mapping(cls, options):
        if options is None:
            return cls()
        if not isinstance(options, Mapping) or set(options) - cls.__dataclass_fields__.keys():
            raise ValueError("Expected a command options mapping with supported settings")
        if "profile" not in options:
            return cls(**options)
        settings = dict(options)
        profile = settings.pop("profile")
        command = cls(**settings)
        if not command.enabled:
            raise ValueError("A command profile requires explicit enabled and executor=local_experimental")
        return replace(command, profile=CommandProfile.from_mapping(profile))

    def summary(self):
        if not self.enabled:
            return {"enabled": False}
        summary = dict(enabled=True, version=1, executor=self.executor,
                       shell="powershell" if os.name == "nt" else "sh",
                       timeout_seconds=float(self.timeout_seconds),
                       max_sessions=self.max_sessions, max_output_bytes=self.max_output_bytes)
        if self.profile is not None:
            summary.update(self.profile.summary())
        return summary


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandProfile:
    """Trusted options supplied by the operator, never by a tool call.

    The local shell runs with host privileges. Network and package choices
    govern instructions and installer defaults. Supply an isolated backend
    to enforce access controls. It owns shell selection and process cleanup.
    """

    workspace: Path | None = field(default=None, repr=False)
    workspace_parent: Path | None = field(default=None, repr=False)
    shell: Path | None = field(default=None, repr=False)
    python_executable: Path | None = field(default=None, repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    path_prefix: tuple[Path, ...] = field(default=(), repr=False)
    allow_network: bool = False
    package_policy: str = "installed"
    backend: Callable | None = field(default=None, repr=False)

    @classmethod
    def from_mapping(cls, options):
        """Parse only data. Custom executors are exclusively a Python API."""
        supported = {"workspace", "workspace_parent", "shell", "python_executable", "path_prefix",
                     "allow_network", "package_policy", "env"}
        if not isinstance(options, Mapping) or set(options) - supported:
            raise ValueError("Expected a command.profile mapping with supported settings (backend is Python-only)")

        def absolute(value):
            if type(value) is not str or not value or not value.isprintable():
                raise ValueError("Command profile paths must be nonempty strings")
            path = Path(os.path.expanduser(os.path.expandvars(value)))
            if not path.is_absolute() or ".." in path.parts:
                raise ValueError("Command profile paths must be absolute and without traversal")
            return path

        settings = dict(options)
        for name in ("workspace", "workspace_parent", "shell", "python_executable"):
            if name in settings:
                settings[name] = absolute(settings[name])
        if "path_prefix" in settings:
            if not isinstance(settings["path_prefix"], (tuple, list)):
                raise ValueError("Expected a sequence of PATH directories")
            settings["path_prefix"] = tuple(absolute(path) for path in settings["path_prefix"])
        try:
            return cls(**settings)
        except (OSError, ToolError):
            raise ValueError("Command profile paths must exist and workspace paths must be link-free") from None

    def __post_init__(self):
        if type(self.allow_network) is not bool or self.package_policy not in ("installed", "offline", "online"):
            raise ValueError("Expected boolean allow_network and installed, offline or online package_policy")
        if self.package_policy == "online" and not self.allow_network:
            raise ValueError("Online packages require explicit allow_network=True")
        if self.backend is not None and (not callable(self.backend) or self.shell is not None):
            raise ValueError("An injected backend must be callable and selects its own shell")
        if self.workspace is not None and self.workspace_parent is not None:
            raise ValueError("Choose either workspace or workspace_parent")
        if self.workspace is not None:
            object.__setattr__(self, "workspace", _root(Path(self.workspace)))
        if self.workspace_parent is not None:
            object.__setattr__(self, "workspace_parent", _root(Path(self.workspace_parent)))
        if self.python_executable is not None:
            # Resolving a venv symlink would silently change its site-packages.
            python = Path(self.python_executable)
            if (not python.is_absolute() or os.pathsep in str(python.parent) or not python.is_file()
                    or not os.access(python, os.X_OK) or (os.name == "nt" and python.suffix.lower() != ".exe")):
                raise ValueError("Specify an absolute path to an existing Python executable")
            object.__setattr__(self, "python_executable", python)
        if self.shell is not None:
            shell = Path(self.shell)
            if not shell.is_absolute() or not shell.is_file() or not os.access(shell, os.X_OK):
                raise ValueError("Specify an absolute path to an executable shell")
            object.__setattr__(self, "shell", shell)
        if not isinstance(self.path_prefix, (tuple, list)):
            raise ValueError("Expected a sequence of PATH directories")
        paths = tuple(Path(entry) for entry in self.path_prefix)
        if any(not path.is_absolute() or os.pathsep in str(path) or not path.is_dir() for path in paths):
            raise ValueError("PATH entries must be existing absolute directories")
        object.__setattr__(self, "path_prefix", paths)
        if not isinstance(self.env, Mapping):
            raise ValueError("Expected a command environment mapping")
        env = dict(self.env)
        if any(type(name) is not str or name.upper() == "PIP_REQUIRE_VIRTUALENV" for name in env):
            raise ValueError("Invalid or reserved command environment entry")
        # Validate reserved names and values before the first model request.
        command_environment(self.workspace or Path.cwd(), env, python_executable=self.python_executable)
        object.__setattr__(self, "env", MappingProxyType(env))

    def instructions(self, *, application_bases=()) -> str:
        network = ("Network access is allowed for this task." if self.allow_network
                   else "Do not access network resources.")
        packages = {
            "installed": "Use installed dependencies only.",
            "offline": "Install packages only from local sources into a workspace virtual environment.",
            "online": "You may install packages from online sources into a workspace virtual environment.",
        }[self.package_policy]
        if application_bases:
            packages = ("For the application virtual environment, use only an approved Python base "
                        f"({', '.join(application_bases)}) and install only from the local wheelhouse/ directory.")
            if self.package_policy == "installed":
                packages += " Use installed dependencies only for other commands."
            else:
                packages += " Other installations require local sources and a workspace virtual environment."
        python = ""
        if self.python_executable is not None:
            invocation = "& $env:AGENTARK_PYTHON" if os.name == "nt" else '"$AGENTARK_PYTHON"'
            scope = "other workspace commands" if application_bases else "workspace commands"
            python = (f" Use the approved existing interpreter via `{invocation}` for {scope}. "
                      "Leave that environment unchanged.")
        return (f"Stay inside the supplied workspace. Do not inspect credentials or unrelated files. "
                f"{network} {packages}{python}")

    def summary(self) -> dict:
        shell = "powershell" if os.name == "nt" else "sh"
        if self.backend is not None:
            shell = "backend"
        elif self.shell is not None:
            shell = "custom"
        # Only the digest enters traces and resume identities. Include the actual
        # inputs, since changing a workspace or toolchain can change the answer.
        settings = dict(workspace=self.workspace, workspace_parent=self.workspace_parent,
                        shell=self.shell, python_executable=self.python_executable,
                        path_prefix=self.path_prefix, env=dict(self.env),
                        allow_network=self.allow_network, package_policy=self.package_policy)
        material = json.dumps(settings, default=str, sort_keys=True, separators=(",", ":"))
        workspace = "caller" if self.workspace is not None else "temporary"
        return dict(profile="caller", backend="injected" if self.backend is not None else "local",
                    shell=shell, workspace="temporary_child" if self.workspace_parent else workspace,
                    python_executable="configured" if self.python_executable else "default",
                    allow_network=self.allow_network, package_policy=self.package_policy,
                    profile_sha256=sha256(material.encode()).hexdigest())


class CommandWorkspace:
    """Register once per workspace. The caller retains ownership of all files.

    An injected backend is a trusted callable with the CommandProcess constructor
    and poll/cancel interface. It must enforce its own lifetime and isolation.
    """

    def __init__(self, root, config: CommandConfig, *, env=None, backend=None, profile: CommandProfile | None = None):
        if not isinstance(config, CommandConfig) or not config.enabled:
            raise ValueError("Enable trusted command execution before creating a command workspace")
        self.config = config
        self.root = _root(Path(root))
        if config.profile is not None:
            if profile is not None:
                raise ValueError("Supply a command profile only once")
            profile = config.profile
        self.profile = profile
        if profile is not None:
            if not isinstance(profile, CommandProfile) or env is not None or backend is not None:
                raise ValueError("Pass a CommandProfile or individual command overrides")
            if profile.workspace is not None and self.root != profile.workspace:
                raise ValueError("Command root must match the profile workspace")
            self._env = command_environment(self.root, profile.env, path_prefix=profile.path_prefix,
                                            python_executable=profile.python_executable,
                                            online_packages=profile.package_policy == "online")
            backend = profile.backend
        else:
            self._env = command_environment(self.root, env)
        self._injected = backend is not None
        self._backend = backend if self._injected else CommandProcess
        if profile is not None and profile.shell is not None:
            self._backend = partial(CommandProcess, shell=profile.shell)
        if not callable(self._backend):
            raise ValueError("Expected a command backend factory")
        self._lock = threading.Lock()
        self._closed = False
        self._registry = None
        self._jobs = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
        self.cancel_all()

    def cancel_all(self):
        with self._lock:
            jobs, self._jobs = self._jobs, {}
        self._stop(process for _, process in jobs.values())

    def _stop(self, processes):
        failed = False
        for process in processes:
            try:
                process.cancel()
            except Exception:
                failed = True
        if failed:
            # Do not start more jobs after the backend failed to confirm cleanup.
            with self._lock:
                self._closed = True
            raise ToolError("Command backend failed to cancel one or more sessions.")

    def register(self, registry: ToolRegistry, *, application_bases=()):
        if self._closed or self._registry is not None:
            raise ValueError("Register each live command workspace only once")

        def tool(name, description, properties, required, handler):
            schema = dict(type="object", properties=properties, required=required, additionalProperties=False)
            registry.register(ToolSpec(name, description, _json(schema)), handler)

        path = dict(type="string", maxLength=512, description="Workspace-relative path with forward slashes.")
        session_id = dict(type="string", maxLength=32, description="The ID returned for a running command.")
        wait = dict(type="integer", minimum=0, maximum=30_000,
                    description="Wait up to this many milliseconds. Default 1000, use 0 to return immediately.")
        shell = "Windows PowerShell" if os.name == "nt" else "POSIX /bin/sh"
        policy = "Stay inside your workspace. Use local files and offline package sources only."
        if self.profile is not None:
            policy = self.profile.instructions(application_bases=application_bases)
            if self.profile.backend is not None:
                shell = "caller-provided shell"
            elif self.profile.shell is not None:
                shell = "PowerShell" if os.name == "nt" else "POSIX shell"
        tool("exec_command",
             f"Run a {shell} command in this workspace. Workdir defaults to '.'. {policy} No interactive terminal. "
             f"Timeout {self.config.timeout_seconds:g} s. At most {self.config.max_sessions} sessions. "
             f"Each result includes up to {self.config.max_output_bytes} new output bytes, status, "
             "and exit_code or a running session_id to poll with write_stdin. Files persist between calls.",
             dict(cmd=dict(type="string", maxLength=_MAX_COMMAND), workdir=path, yield_time_ms=wait),
             ["cmd"], self._execute)
        tool("write_stdin",
             "Poll a running command for new output. Optional chars are UTF-8 input, with no implicit "
             "newline. Omit or use empty chars to poll. Set eof to true to close stdin after sending.",
             dict(session_id=session_id, chars=dict(type="string", maxLength=8192),
                  eof=dict(type="boolean"), yield_time_ms=wait), ["session_id"], self._execute)
        tool("cancel_command", "Stop one running session and its child processes.",
             dict(session_id=session_id), ["session_id"], self._cancel)
        tool("view_workspace_image", "View a single PNG or JPEG from the command workspace.",
             dict(path=path), ["path"], self._image)
        self._registry = registry
        registry.cancel_commands = self.cancel_all

    def _path(self, name, *, file=False):
        if self._closed:
            raise ToolError("Command workspace is closed.")
        try:
            parts = _path(name, empty=not file)
            directory = self.root
            _safe_stat(directory, directory=True)
            for part in (parts[:-1] if file else parts):
                directory /= part
                _safe_stat(directory, directory=True)
            return directory / parts[-1] if file else directory
        except (ToolError, OSError, ValueError):
            raise ToolError("Use an existing workspace path without links or traversal.") from None

    @staticmethod
    def _scope(session):
        key = session.identity
        return key.episode_id, key.incarnation, session.generation

    def _lookup(self, key, session):
        job = self._jobs.get(key)
        if not job or job[0] != self._scope(session):
            raise ToolError("Unknown or expired command session.")
        return job[1]

    def _execute(self, args, session):
        if self._remaining(session) < _MIN_RECEIPT:
            raise ToolError("Not enough space for a command receipt.")
        with self._lock:
            if "cmd" in args:
                cmd = args["cmd"]
                if not cmd.strip() or "\0" in cmd or len(cmd.encode("utf-8")) > _MAX_COMMAND:
                    raise ToolError(f"Supply a nonempty command of at most {_MAX_COMMAND} UTF-8 bytes.")
                if len(self._jobs) >= self.config.max_sessions:
                    raise ToolError("Session limit reached. Poll or cancel an existing command first.")
                cwd = self._path(args.get("workdir", "."))
                if session.deadline <= time.monotonic():
                    raise ToolError("Command deadline expired.")
                key = uuid.uuid4().hex
                try:
                    process = self._backend(cmd, cwd=cwd, env=dict(self._env),
                                            timeout_seconds=self.config.timeout_seconds,
                                            max_output_bytes=self.config.max_output_bytes)
                except Exception:
                    raise ToolError("Could not start a supervised command.") from None
                self._jobs[key] = self._scope(session), process
            else:
                key = args["session_id"]
                process = self._lookup(key, session)
        data = args.get("chars", "").encode("utf-8")
        if len(data) > 8192:
            raise ToolError("Supply at most 8192 UTF-8 bytes of stdin per call.")
        wait = min(args.get("yield_time_ms", 1000) / 1000, max(0, session.deadline - time.monotonic()))
        eof = args.get("eof", False)
        writing = bool(data or eof)
        try:
            receipt = process.poll(wait, data=data, eof=eof)
            writing = False
            result = self._receipt(receipt)
        except Exception as exc:
            if writing and isinstance(exc, ValueError):
                # A rejected write leaves the session available for polling.
                raise ToolError("Stdin unavailable. Poll without sending input.") from None
            # A failed first poll has no session ID the caller can use for cleanup.
            with self._lock:
                job = self._jobs.pop(key, None)
            if job is not None:
                self._stop((process,))
            raise ToolError("Command backend failed to return a valid result.") from None
        if time.monotonic() >= session.deadline:
            self.cancel_all()
            raise ToolError("Command deadline expired.")
        if result["status"] == "running":
            result["session_id"] = key
        else:
            with self._lock:
                self._jobs.pop(key, None)
        return self._result(result, session)

    def _cancel(self, args, session):
        with self._lock:
            key = args["session_id"]
            process = self._lookup(key, session)
            del self._jobs[key]
        self._stop((process,))
        try:
            result = self._receipt(process.poll(0))
            if result["status"] == "running":
                raise ValueError("Expected terminal command status")
        except Exception:
            raise ToolError("Command backend failed to return a cancellation result.") from None
        return self._result(result, session)

    def _receipt(self, receipt):
        # Never serialize backend metadata, including its own session identifiers.
        status, output, truncated = receipt["status"], receipt["output"], receipt["truncated"]
        if (type(status) is not str or status not in ("running", "exited", "timeout", "cancelled")
                or type(truncated) is not bool or type(output) is not str):
            raise ValueError("Invalid command receipt")
        if self._injected:
            # Local pipes are bounded before incremental decoding. An external
            # backend supplies text directly, so enforce its UTF-8 byte limit here.
            limit = self.config.max_output_bytes
            encoded = output[:limit].encode("utf-8")
            if len(output) > limit or len(encoded) > limit:
                output, truncated = encoded[:limit].decode("utf-8", errors="ignore"), True
        result = dict(output=output, truncated=truncated, status=status)
        if status != "running":
            code = receipt["exit_code"]
            if type(code) is not int or not -(2**31) <= code < 2**32:
                raise ValueError("Invalid command exit code")
            result["exit_code"] = code
        return result

    def _remaining(self, session):
        limits = self._registry.limits
        return min(limits.max_text_bytes, limits.max_total_text_bytes - session.text_bytes)

    def _result(self, result, session):
        # Preserve status and session ID even when JSON escaping expands binary output.
        bound = self._remaining(session)
        while result["output"] and len(_json(result).encode()) > bound:
            result["output"] = result["output"][:len(result["output"]) // 2]
            result["truncated"] = True
        return (TextPart(_json(result)),)

    def _image(self, args, session):
        target = self._path(args["path"], file=True)
        limits = self._registry.limits
        bound = min(5 * 1024 * 1024, limits.max_image_bytes, limits.max_total_image_bytes - session.image_bytes)
        try:
            # Pillow is only needed for this tool. Validate before handing the bytes to a provider.
            from PIL import Image
            data = _read_regular(target, bound)
            with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as image:
                if max(image.size) > 4096 or getattr(image, "is_animated", False):
                    raise ToolError("Use a single image up to 4096 pixels per side.")
                image.load()
                part = ImagePart(data, Image.MIME[image.format], width=image.width, height=image.height)
        except ImportError:
            raise ToolError("Viewing workspace images requires Pillow.") from None
        except (OSError, ValueError, Image.DecompressionBombError):
            raise ToolError("Use a readable, bounded PNG or JPEG in your workspace.") from None
        return (TextPart(_json({"path": args["path"]})), part)
