"""Rendezvous between one Codex turn and the environment's decision owner.

The SDK reader invokes dynamic tools, sometimes more than once per model
response. It never executes the environment or makes SDK requests itself.
The evaluator receives one validated selection for the current observation and
returns the actual step outcome to that waiting callback.
"""
from __future__ import annotations

import hashlib
import json
import threading
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .codex_native_tools import (
    NativeSubmissionError, NativeToolSelection, _arguments_json, _enum_value,
    _member, _tool_response, _valid_id, _MAX_ACTION_BYTES, _MAX_ACTION_CHARACTERS,
)
from .simple_agent.action_submission import SUBMISSION_SPEC, translate_submission
from .simple_agent.models import ModelResponseError
from .simple_agent.types import ModelCompletion, ToolCall


OBSERVATION_ID_FIELD = "observation_id"
MAX_OBSERVATION_ID = (1 << 52) - 1
_MAX_REJECTED_ARGUMENT_AUDIT_BYTES = 4096


def valid_observation_id(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_OBSERVATION_ID


def continuous_tool_schema(schema: dict) -> dict:
    """Make the observation identity part of every environment tool call."""
    schema = deepcopy(schema)
    properties = schema.get("properties")
    required = schema.get("required", [])
    if (schema.get("type") != "object" or not isinstance(properties, dict)
            or not isinstance(required, list) or OBSERVATION_ID_FIELD in properties):
        raise ValueError("Continuous native action tools require a distinct observation_id field")
    properties[OBSERVATION_ID_FIELD] = {
        "type": "integer", "minimum": 0, "maximum": MAX_OBSERVATION_ID,
        "description": "Exact observation_id from the latest environment observation. "
                       "Wait for the observation returned by this action before selecting another action.",
    }
    schema["required"] = [*required, OBSERVATION_ID_FIELD]
    return schema


@dataclass
class _PendingSelection:
    selection: NativeToolSelection
    event: dict
    taken: bool = False
    response: dict | None = None


class ContinuousNativeSession:
    """One active SDK turn with a single outstanding environment selection.

    Only the decision owner invokes next_selection/deliver. Every callback is
    matched against this turn, a unique call ID, and the current observation.
    Observation IDs should be unpredictable because parallel calls can be
    delivered serially by the SDK's reader.
    """

    def __init__(self, thread_id: str, observation_id: int, choices, names):
        if not _valid_id(thread_id) or not valid_observation_id(observation_id):
            raise ValueError("Invalid continuous native turn or observation identity")
        self.thread_id = thread_id
        self._observation_id = observation_id
        self._seen_observations = {observation_id}
        self._choices = choices
        self._names = names
        self._condition = threading.Condition()
        self._turn_id: str | None = None
        self._seen_calls: set[str] = set()
        self._calls: list[dict] = []
        self._audit_cursor = 0
        self._pending: _PendingSelection | None = None
        self._terminal = False
        self._closed = False
        self._close_reason: str | None = None
        self._finished = False
        self._error: Exception | None = None
        self._result: Any = None

    @property
    def turn_id(self) -> str | None:
        with self._condition:
            return self._turn_id

    @property
    def result(self) -> Any:
        with self._condition:
            return self._result

    @property
    def status(self) -> str:
        with self._condition:
            return ("cancelled" if self._closed else "failed" if self._error else
                    "completed" if self._finished else "active")

    @property
    def audit(self) -> dict:
        with self._condition:
            result = {"thread_id": self.thread_id, "turn_id": self._turn_id,
                      "status": self.status, "terminal": self._terminal,
                      "call_count": len(self._calls), "calls": deepcopy(self._calls)}
            if self._error is not None:
                result["reason"] = str(self._error)
            elif self._close_reason is not None:
                result["reason"] = self._close_reason
            return result

    @staticmethod
    def _reject(event: dict, reason: str) -> dict:
        # Preserve every callback and its status without retaining oversized
        # rejected payloads across a potentially long correction loop. All
        # accepted arguments remain complete for replay and SDK-item matching.
        if "arguments" in event:
            encoded = _arguments_json(event["arguments"]).encode("utf-8")
            if len(encoded) > _MAX_REJECTED_ARGUMENT_AUDIT_BYTES:
                event["arguments_bytes"] = len(encoded)
                event["arguments_sha256"] = hashlib.sha256(encoded).hexdigest()
                del event["arguments"]
        event.update(status="rejected", reason=reason)
        return _tool_response(False, reason)

    def handle_request(self, params: dict) -> dict:
        """Validate an SDK dynamic tool request and wait for its real outcome."""
        with self._condition:
            call_id, name = params.get("callId"), params.get("tool")
            event = {"call_id": call_id if _valid_id(call_id) else None,
                     "tool": name if type(name) is str and name in self._names else None,
                     "turn_id": params.get("turnId") if _valid_id(params.get("turnId")) else None}
            self._calls.append(event)
            if (params.get("threadId") != self.thread_id or not _valid_id(params.get("turnId"))):
                return self._reject(event, "Invalid continuous native action identity")
            if self._closed or self._finished:
                return self._reject(event, "This continuous native turn is no longer active")
            if self._turn_id is None:
                self._turn_id = params["turnId"]
            elif self._turn_id != params["turnId"]:
                return self._reject(event, "Native action callback crossed SDK turns")
            if (not _valid_id(call_id) or type(name) is not str or name not in self._names
                    or params.get("namespace") not in (None, "")):
                return self._reject(event, "Unknown or invalid native action tool identity")
            try:
                arguments = json.loads(_arguments_json(params.get("arguments")))
                event["arguments"] = arguments
            except (TypeError, ValueError, RecursionError):
                return self._reject(event, "Invalid native action arguments; expected bounded JSON object")
            observation_id = arguments.get(OBSERVATION_ID_FIELD)
            event["observation_id"] = observation_id if valid_observation_id(observation_id) else None
            if call_id in self._seen_calls:
                return self._reject(event, "Duplicate native action call ID; the environment will not execute it again")
            self._seen_calls.add(call_id)
            if self._terminal:
                return self._reject(event, "Environment interaction has ended; end this SDK turn")
            if not valid_observation_id(observation_id) or observation_id != self._observation_id:
                return self._reject(event, "Stale or invalid observation_id; use the latest returned observation")
            if self._pending is not None:
                return self._reject(event, "An action already owns this observation; wait for its environment outcome")

            inner_arguments = {key: value for key, value in arguments.items() if key != OBSERVATION_ID_FIELD}
            try:
                completion = ModelCompletion("", tool_calls=(ToolCall(call_id, name,
                                                                       _arguments_json(inner_arguments)),))
                _, translated = translate_submission(completion, max_bytes=_MAX_ACTION_BYTES,
                                                     max_characters=_MAX_ACTION_CHARACTERS,
                                                     alternate=self._choices)
                if translated is None:
                    raise ValueError("Unknown native action tool")
            except ModelResponseError as error:
                reason = str(error)
                if (name != SUBMISSION_SPEC.name or len(reason) > 256
                        or not all(character.isprintable() for character in reason)):
                    reason = f"Invalid {name} arguments; use the declared tool schema"
                return self._reject(event, reason)
            except Exception:
                return self._reject(event, "Invalid native action arguments; use the declared tool schema")

            event.update(status="accepted", delivery_status="pending")
            decision_calls = deepcopy(self._calls[self._audit_cursor:])
            self._audit_cursor = len(self._calls)
            audit = {"thread_id": self.thread_id, "turn_id": self._turn_id, "call_id": call_id,
                     "tool": name, "observation_id": observation_id, "arguments": deepcopy(arguments),
                     "status": "accepted", "call_count": len(decision_calls), "calls": decision_calls}
            pending = _PendingSelection(NativeToolSelection(translated["translated_action"],
                                                           deepcopy(translated.get("selection")), audit), event)
            self._pending = pending
            self._condition.notify_all()
            self._condition.wait_for(lambda: pending.response is not None)
            return pending.response

    def next_selection(self, timeout_s: float | None = None) -> NativeToolSelection | None:
        """Wait for a new decision or a normally completed idle turn."""
        with self._condition:
            if not self._condition.wait_for(
                    lambda: ((self._pending is not None and not self._pending.taken)
                             or self._finished or self._closed), timeout_s):
                self._close_locked("Continuous native decision timed out")
                raise TimeoutError("Continuous native decision timed out")
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("Continuous native action turn was closed")
            if self._finished:
                return None
            self._pending.taken = True
            return self._pending.selection

    def deliver(self, content_items: list[dict], next_observation_id: int | None, *, terminal: bool = False) -> None:
        """Commit the real outcome and optionally open a fresh observation."""
        if not isinstance(content_items, list) or not content_items or any(
                not isinstance(item, dict) or
                (item.get("type") == "inputText" and not isinstance(item.get("text"), str)) or
                (item.get("type") == "inputImage" and not isinstance(item.get("imageUrl"), str)) or
                item.get("type") not in ("inputText", "inputImage") for item in content_items):
            raise ValueError("Continuous native outcomes require text or image content items")
        with self._condition:
            if self._closed or self._finished or self._pending is None or not self._pending.taken:
                raise RuntimeError("No owned continuous native selection awaits an outcome")
            if terminal:
                if next_observation_id is not None:
                    raise ValueError("A terminal outcome cannot open another observation")
            elif (not valid_observation_id(next_observation_id)
                  or next_observation_id in self._seen_observations):
                raise ValueError("Continuous native outcomes require a fresh observation_id")
            self._terminal = terminal
            if not terminal:
                self._observation_id = next_observation_id
                self._seen_observations.add(next_observation_id)
            pending, self._pending = self._pending, None
            pending.event["delivery_status"] = "delivered"
            pending.response = {"success": True, "contentItems": deepcopy(content_items)}
            self._condition.notify_all()

    def finish(self, result: Any) -> None:
        """Settle the SDK turn and match its completed items to delivered calls."""
        with self._condition:
            if self._closed or self._finished:
                return
            self._result = result
            self._finished = True
            turn_id = _member(result, "id")
            reason = None
            if _enum_value(_member(result, "status")) != "completed":
                reason = "Continuous native action requires a completed Codex turn"
            elif not _valid_id(turn_id) or (self._turn_id is not None and self._turn_id != turn_id):
                reason = "Continuous native action callback and SDK turn identity differ"
            elif self._pending is not None:
                reason = "Codex turn completed while an environment outcome was pending"
            else:
                self._turn_id = turn_id
                try:
                    dynamic = [_member(item, "root", item) for item in (_member(result, "items", ()) or ())]
                    successful = [item for item in dynamic if _member(item, "type") == "dynamicToolCall"
                                  and _member(item, "success") is True]
                    delivered = [event for event in self._calls if event.get("delivery_status") == "delivered"]
                    # Distinct observation IDs guarantee one-to-one matching even
                    # though an SDK item ID need not be its callback callId.
                    for event, item in zip(delivered, successful):
                        if (_member(item, "tool") != event["tool"] or _member(item, "namespace") not in (None, "")
                                or _enum_value(_member(item, "status")) != "completed"
                                or _arguments_json(_member(item, "arguments")) != _arguments_json(event["arguments"])
                                or not _valid_id(_member(item, "id"))):
                            raise ValueError("Mismatched continuous native tool item")
                        event["sdk_item_id"] = _member(item, "id")
                    if len(delivered) != len(successful):
                        raise ValueError("Mismatched continuous native tool item count")
                except (TypeError, ValueError, RecursionError):
                    reason = "Continuous native action callbacks did not match successful SDK tool items"
            if reason is not None:
                self._release_pending(reason)
                self._error = NativeSubmissionError(reason, {**self.audit, "status": "failed", "reason": reason})
            self._condition.notify_all()

    def fail(self, error: BaseException) -> None:
        """Propagate only a bounded diagnostic, never SDK exception payloads."""
        with self._condition:
            if self._closed or self._finished:
                return
            kind = TimeoutError if isinstance(error, TimeoutError) else RuntimeError
            self._error = kind(f"Native Codex SDK turn failed ({type(error).__name__})")
            self._finished = True
            self._release_pending("Continuous native action turn failed")
            self._condition.notify_all()

    def _release_pending(self, reason: str) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.event["delivery_status"] = "cancelled"
            pending.response = _tool_response(False, reason)

    def _close_locked(self, reason: str) -> None:
        if self._closed or self._finished:
            return
        self._closed = True
        self._close_reason = reason
        self._release_pending(reason)
        self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._close_locked("Continuous native action turn was closed")
