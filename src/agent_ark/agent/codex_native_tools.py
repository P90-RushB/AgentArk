"""Case-scoped Codex dynamic tools for selecting environment decisions.

The original transport acknowledges one provisional action and waits for a
completed turn. Continuous mode hands each validated selection to the decision
owner immediately and returns its actual outcome to the app-server. Neither
transport executes the environment in the SDK reader thread.
"""
from __future__ import annotations

import json
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from ..interaction.application import ApplicationChoice
from .simple_agent.action_submission import AlternateSubmission, SUBMISSION_SPEC, translate_submission
from .simple_agent.models import ModelResponseError
from .simple_agent.types import ModelCompletion, ToolCall

if TYPE_CHECKING:
    from .codex_continuous import ContinuousNativeSession


_MAX_ARGUMENT_BYTES = 131072
_MAX_AUDIT_CALLS = 16
_MAX_ACTION_BYTES = 512000
_MAX_ACTION_CHARACTERS = 120000
_ACK = "Selection recorded provisionally. The environment has not executed it. End this turn; the next observation reports the outcome."


class NativeSubmissionError(ValueError):
    """A turn cannot be used as an environment decision."""

    def __init__(self, reason: str, audit: dict):
        super().__init__(reason)
        self.audit = audit


@dataclass(frozen=True)
class NativeToolSelection:
    action: str | None
    action_selection: dict | None
    audit: dict


@dataclass(eq=False)
class _DecisionSlot:
    thread_id: str
    turn_id: str | None = None
    call_count: int = 0
    calls: list[dict] = field(default_factory=list)
    arguments_json: str | None = None
    tool: str | None = None
    action: str | None = None
    action_selection: dict | None = None
    rejection: str | None = None


def _member(value: Any, name: str, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _valid_id(value: Any) -> bool:
    try:
        return type(value) is str and bool(value.strip()) and len(value.encode("utf-8")) <= 4096
    except UnicodeError:
        return False


def _arguments_json(value: Any) -> str:
    if type(value) is not dict:
        raise ValueError("Expected an argument object")
    text = json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(text.encode("utf-8")) > _MAX_ARGUMENT_BYTES or json.loads(text) != value:
        raise ValueError("Expected bounded JSON arguments")
    return text


def _tool_response(success: bool, message: str) -> dict:
    return {"success": success, "contentItems": [{"type": "inputText", "text": message}]}


class NativeToolTransport:
    """Bridge SDK app-server dynamic tools to AgentArk's existing action ABI."""

    def __init__(self, choices: Sequence[ApplicationChoice], *, continuous: bool = False):
        self._choices = tuple(AlternateSubmission.from_choice(choice) for choice in choices)
        specs = (SUBMISSION_SPEC, *(choice.spec for choice in self._choices))
        if len({spec.name for spec in specs}) != len(specs):
            raise ValueError("Expected distinct native action tool names")
        self._continuous = continuous
        self._registrations = tuple({
            "type": "function", "name": spec.name, "description": spec.description,
            "inputSchema": spec.schema, "deferLoading": False,
        } for spec in specs)
        if continuous:
            from .codex_continuous import continuous_tool_schema
            self._registrations = tuple({
                **registration,
                "description": ("Select and execute one environment action and receive its actual outcome. "
                    "Use tool_call for inner JSON {name,arguments}, params for legacy parameter content, "
                    "code for the complete plain C# source, or raw for a delimiter-free legacy action."
                    if registration["name"] == SUBMISSION_SPEC.name else registration["description"])
                    + " Supply the observation_id from the latest observation. This tool returns the "
                    "environment outcome before the next decision.",
                "inputSchema": continuous_tool_schema(registration["inputSchema"]),
            } for registration in self._registrations)
        self._names = frozenset(spec.name for spec in specs)
        self._lock = threading.Lock()
        self._active: dict[str, _DecisionSlot] = {}
        self._continuous_active: dict[str, ContinuousNativeSession] = {}
        self._retired_turns: dict[str, set[str]] = {}
        self._blocked_threads: set[str] = set()
        self._invalidated = False
        self._client = None

    @property
    def registrations(self) -> tuple[dict, ...]:
        return deepcopy(self._registrations)

    def create_client(self, config=None) -> NativeToolTransport:
        """Open the SDK transport with experimental app-server RPC enabled."""
        try:
            from openai_codex import CodexConfig
            from openai_codex.client import CodexClient
        except ImportError:
            raise RuntimeError("Native action tools require the Codex SDK app-server client") from None
        config = config if config is not None else CodexConfig()
        if getattr(config, "experimental_api", None) is not True:
            raise RuntimeError("Native action tools require Codex experimental app-server support")
        with self._lock:
            if self._client is not None or self._invalidated:
                raise RuntimeError("Native Codex client is already open or no longer usable")
            try:
                client = CodexClient(config=config, approval_handler=self.handle_request)
            except Exception:
                raise RuntimeError("Could not create Codex app-server native tools transport") from None
            self._client = client
        try:
            client.start()
            with self._lock:
                if self._invalidated or self._client is not client:
                    raise RuntimeError("Native Codex client was cancelled during startup")
            client.initialize()
            with self._lock:
                if self._invalidated or self._client is not client:
                    raise RuntimeError("Native Codex client was cancelled during initialization")
        except Exception:
            try:
                # close() may have detached the client before start() actually
                # launched the process. The starting worker still owns cleanup.
                with self._lock:
                    if self._client is client:
                        self._client = None
                    self._invalidated = True
                client.close()
            except Exception:
                pass
            # An SDK exception can embed the caller's settings or process output.
            raise RuntimeError("Could not start Codex app-server native tools transport") from None
        return self

    def __enter__(self) -> NativeToolTransport:
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()

    def close(self) -> None:
        with self._lock:
            self._invalidated = True
            for slot in self._active.values():
                slot.rejection = "Native action decision was closed"
            self._active.clear()
            for session in self._continuous_active.values():
                session.close()
            self._continuous_active.clear()
            self._retired_turns.clear()
            self._blocked_threads.clear()
            client, self._client = self._client, None
        if client is not None:
            client.close()

    def thread_start(self, *, approval_mode=None, sandbox=None, **kwargs):
        """Use the SDK's raw thread parameters and public persistent Thread."""
        from openai_codex import Thread

        with self._lock:
            if self._client is None or self._invalidated:
                raise RuntimeError("Native Codex client is not open or no longer usable")
            client = self._client
        if approval_mode is not None and _enum_value(approval_mode) != "deny_all":
            raise ValueError("Native Codex action turns require approval_mode=deny_all")
        aliases = {
            "base_instructions": "baseInstructions", "config": "config", "cwd": "cwd",
            "developer_instructions": "developerInstructions", "ephemeral": "ephemeral", "model": "model",
            "model_provider": "modelProvider", "personality": "personality", "service_name": "serviceName",
            "service_tier": "serviceTier", "session_start_source": "sessionStartSource", "thread_source": "threadSource",
        }
        if set(kwargs) - set(aliases):
            raise ValueError("Unsupported native Codex thread option")
        params = {aliases[key]: _enum_value(value) for key, value in kwargs.items() if value is not None}
        if sandbox is not None:
            mode = {"read-only": "read-only", "workspace-write": "workspace-write",
                    "full-access": "danger-full-access"}.get(_enum_value(sandbox))
            if mode is None:
                raise ValueError("Unsupported native Codex sandbox")
            params["sandbox"] = mode
        params.update(approvalPolicy="never", dynamicTools=list(self.registrations))
        try:
            started = client.thread_start(params)
            thread_id = _member(_member(started, "thread"), "id")
            if not _valid_id(thread_id):
                raise ValueError("Invalid SDK thread identity")
            with self._lock:
                if self._invalidated or self._client is not client:
                    raise RuntimeError("Native Codex client was cancelled during thread creation")
                return Thread(client, thread_id)
        except Exception:
            raise RuntimeError("Codex app-server could not register native action tools on this thread") from None

    def begin(self, thread_id: str) -> _DecisionSlot:
        """Open one outstanding selection slot attached to this SDK thread."""
        if not _valid_id(thread_id):
            raise ValueError("Invalid native Codex decision thread ID")
        with self._lock:
            if self._continuous:
                raise RuntimeError("Continuous native tools require a continuous session")
            if self._invalidated or thread_id in self._active or thread_id in self._blocked_threads:
                raise RuntimeError("Native Codex decision thread is busy or no longer usable")
            slot = _DecisionSlot(thread_id)
            self._active[thread_id] = slot
            return slot

    def _new_continuous_session(self, thread_id: str, observation_id: int) -> ContinuousNativeSession:
        from .codex_continuous import ContinuousNativeSession

        return ContinuousNativeSession(thread_id, observation_id, self._choices, self._names)

    def begin_continuous(self, thread_id: str, observation_id: int) -> ContinuousNativeSession:
        """Open a continuous session for one SDK turn before running that turn."""
        if not _valid_id(thread_id):
            raise ValueError("Invalid native Codex decision thread ID")
        with self._lock:
            if not self._continuous:
                raise RuntimeError("Continuous native action tools are not registered")
            if self._invalidated or thread_id in self._continuous_active or thread_id in self._blocked_threads:
                raise RuntimeError("Native Codex decision thread is busy or no longer usable")
            session = self._new_continuous_session(thread_id, observation_id)
            self._continuous_active[thread_id] = session
            return session

    def finish_continuous(self, session: ContinuousNativeSession, result: Any) -> None:
        """Retire the SDK turn before waking the evaluator at its completion."""
        with self._lock:
            if self._continuous_active.get(session.thread_id) is not session:
                session.close()
                return
            self._continuous_active.pop(session.thread_id)
            turn_id = _member(result, "id")
            if _valid_id(turn_id):
                self._retired_turns.setdefault(session.thread_id, set()).add(turn_id)
            else:
                self._blocked_threads.add(session.thread_id)
            if session.turn_id is not None:
                self._retired_turns.setdefault(session.thread_id, set()).add(session.turn_id)
            session.finish(result)
            if session.status != "completed":
                self._blocked_threads.add(session.thread_id)

    def fail_continuous(self, session: ContinuousNativeSession, error: BaseException) -> None:
        """Block reuse when a failed SDK turn may still have in-flight callbacks."""
        with self._lock:
            if self._continuous_active.get(session.thread_id) is not session:
                session.close()
                return
            self._continuous_active.pop(session.thread_id)
            self._blocked_threads.add(session.thread_id)
            session.fail(error)

    @staticmethod
    def _deny_request(method: str) -> dict:
        if method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
            return {"decision": "decline"}
        if method == "item/permissions/requestApproval":
            return {"permissions": {}, "scope": "turn"}
        if method == "item/tool/requestUserInput":
            return {"answers": {}}
        if method == "mcpServer/elicitation/request":
            return {"action": "decline"}
        # Unknown server callbacks receive no authorization.
        return {}

    def handle_request(self, method: str, params: dict | None) -> dict:
        """Handle one SDK callback from its reader thread, without environment I/O."""
        if method != "item/tool/call":
            return self._deny_request(method)
        if type(params) is not dict:
            return _tool_response(False, "Invalid native action selection request")
        thread_id, turn_id = params.get("threadId"), params.get("turnId")
        if not _valid_id(thread_id) or not _valid_id(turn_id):
            return _tool_response(False, "Invalid native action selection identity")
        if self._continuous:
            with self._lock:
                session = self._continuous_active.get(thread_id)
                if session is None or turn_id in self._retired_turns.get(thread_id, ()):
                    return _tool_response(False, "No active native action decision for this turn")
            # The SDK reader can block for the real outcome. Never hold the
            # transport lock while the evaluator owns the outstanding step.
            return session.handle_request(params)
        with self._lock:
            slot = self._active.get(thread_id)
            if slot is None or turn_id in self._retired_turns.get(thread_id, ()):
                return _tool_response(False, "No active native action decision for this turn")
            if slot.turn_id is None:
                slot.turn_id = turn_id
            elif slot.turn_id != turn_id:
                slot.rejection = "Native action callback crossed decision turns"
                return _tool_response(False, slot.rejection)

            slot.call_count += 1
            call_id, name = params.get("callId"), params.get("tool")
            event = {"call_id": call_id if _valid_id(call_id) else None,
                     "tool": name if type(name) is str and name in self._names else None}
            if len(slot.calls) < _MAX_AUDIT_CALLS:
                slot.calls.append(event)

            arguments_json = None
            if type(name) is str and name in self._names and slot.call_count <= _MAX_AUDIT_CALLS:
                try:
                    arguments_json = _arguments_json(params.get("arguments"))
                    event["arguments"] = json.loads(arguments_json)
                except (TypeError, ValueError, RecursionError):
                    pass
            if slot.call_count > 1:
                slot.rejection = "Expected exactly one native action selection"
            elif (not _valid_id(call_id) or type(name) is not str or name not in self._names
                  or params.get("namespace") not in (None, "")):
                slot.rejection = "Unknown or invalid native action tool identity"
            elif arguments_json is None:
                slot.rejection = "Invalid native action arguments; expected bounded JSON object"
            else:
                try:
                    completion = ModelCompletion("", tool_calls=(ToolCall(call_id, name, arguments_json),))
                    _, translated = translate_submission(
                        completion, max_bytes=_MAX_ACTION_BYTES, max_characters=_MAX_ACTION_CHARACTERS,
                        alternate=self._choices,
                    )
                    if translated is None:
                        raise ValueError("Unknown native action tool")
                    slot.arguments_json = arguments_json
                    slot.tool = name
                    slot.action = translated["translated_action"]
                    slot.action_selection = translated.get("selection")
                except ModelResponseError as error:
                    # The shared action validator's public diagnostics are part of
                    # its tool contract. Keep these concise and omit an exception
                    # body from any other source.
                    reason = str(error)
                    if (name == SUBMISSION_SPEC.name and len(reason) <= 256
                            and all(character.isprintable() for character in reason)):
                        slot.rejection = reason
                    else:
                        slot.rejection = f"Invalid {name} arguments; use the declared tool schema"
                except Exception:
                    # Bad parameters must not terminate the SDK's reader or expose
                    # arbitrary normalizer internals. The whole turn is unusable.
                    slot.rejection = "Invalid native action arguments; use the declared tool schema"
            if slot.rejection:
                event["status"] = "rejected"
                return _tool_response(False, slot.rejection)
            event["status"] = "provisional"
            return _tool_response(True, _ACK)

    def _audit(self, slot: _DecisionSlot, *, status: str, reason: str | None = None) -> dict:
        audit = {"thread_id": slot.thread_id, "turn_id": slot.turn_id, "call_count": slot.call_count,
                 "calls": deepcopy(slot.calls), "status": status}
        if reason is not None:
            audit["reason"] = reason
        return audit

    def finish(self, slot: _DecisionSlot, result: Any) -> NativeToolSelection:
        """Commit a selection only with matching, successful completed SDK evidence."""
        with self._lock:
            if self._active.get(slot.thread_id) is not slot:
                reason = "Native action decision is no longer active"
                raise NativeSubmissionError(reason, self._audit(slot, status="rejected", reason=reason))
            self._active.pop(slot.thread_id)
            turn_id = _member(result, "id")
            if _valid_id(turn_id):
                self._retired_turns.setdefault(slot.thread_id, set()).add(turn_id)
            else:
                # Without a completed turn ID, a late callback cannot be safely
                # distinguished from a later selection on this same thread.
                self._blocked_threads.add(slot.thread_id)
            if slot.turn_id is not None:
                self._retired_turns.setdefault(slot.thread_id, set()).add(slot.turn_id)

            reason = slot.rejection
            if _enum_value(_member(result, "status")) != "completed":
                reason = "Native action requires a completed Codex turn"
            elif not reason and (slot.call_count != 1 or slot.arguments_json is None):
                reason = "Expected exactly one native action selection"
            elif not reason and (not _valid_id(turn_id) or slot.turn_id != turn_id):
                reason = "Native action callback and SDK turn identity differ"

            audit_item_id = None
            if reason is None:
                try:
                    items = [_member(item, "root", item) for item in (_member(result, "items", ()) or ())]
                    dynamic = [item for item in items if _member(item, "type") == "dynamicToolCall"]
                    item, = dynamic
                    if (_member(item, "tool") != slot.tool or _member(item, "namespace") not in (None, "")
                            or _enum_value(_member(item, "status")) != "completed"
                            or _member(item, "success") is not True
                            or _arguments_json(_member(item, "arguments")) != slot.arguments_json
                            or not _valid_id(_member(item, "id"))):
                        raise ValueError("Mismatched dynamic tool item")
                    # The app-server item ID need not be its RPC callId.
                    audit_item_id = _member(item, "id")
                    if any(_member(later, "type") not in ("agentMessage", "reasoning", "contextCompaction")
                           for later in items[items.index(item) + 1:]):
                        reason = "Native action turn continued with other work after selection"
                except (TypeError, ValueError, RecursionError):
                    reason = "Native action callback did not match one successful SDK tool item"

            if reason is not None:
                audit = self._audit(slot, status="rejected", reason=reason)
                if _valid_id(turn_id):
                    audit["sdk_turn_id"] = turn_id
                raise NativeSubmissionError(reason, audit)
            audit = self._audit(slot, status="accepted")
            audit["sdk_item_id"] = audit_item_id
            return NativeToolSelection(slot.action, deepcopy(slot.action_selection), audit)

    def cancel(self, slot: _DecisionSlot) -> dict:
        """Invalidate one outstanding slot and prohibit reuse of an uncertain turn."""
        with self._lock:
            if self._active.get(slot.thread_id) is slot:
                self._active.pop(slot.thread_id)
                self._blocked_threads.add(slot.thread_id)
            reason = "Native action decision was cancelled"
            slot.rejection = reason
            return self._audit(slot, status="cancelled", reason=reason)

    def cancel_active(self) -> list[dict]:
        """Invalidate this whole transport and any slots that may receive late callbacks."""
        with self._lock:
            self._invalidated = True
            reason = "Native action decision was cancelled"
            audits = []
            for slot in self._active.values():
                slot.rejection = reason
                audits.append(self._audit(slot, status="cancelled", reason=reason))
            self._active.clear()
            for session in self._continuous_active.values():
                session.close()
                audits.append(session.audit)
            self._continuous_active.clear()
            return audits
