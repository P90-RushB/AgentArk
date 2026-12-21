"""Closed native final-action transport; it never executes environment actions."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Callable

from .models import ModelResponseError
from .types import Message, ModelCompletion, TextPart, ToolSpec


SUBMISSION_NAME = "submit_action"
SUBMISSION_SPEC = ToolSpec(
    SUBMISSION_NAME,
    "Finish this decision by selecting one environment action. This selects an action only; "
    "the environment executes it later and reports the outcome in the next observation. "
    "Use tool_call for inner JSON {name,arguments}, params for legacy parameter content, "
    "code for the complete plain C# source, or raw for a delimiter-free legacy action.",
    json.dumps({"type": "object", "properties": {
        "format": {"type": "string", "enum": ["tool_call", "params", "code", "raw"]},
        "content": {"type": "string"}}, "required": ["format", "content"],
        "additionalProperties": False}, separators=(",", ":")),
)

NATIVE_INSTRUCTIONS = files(__package__).joinpath("info", "native_system_prompt.txt").read_text(encoding="utf-8")

_ENVELOPE = re.compile(r"<\s*/?\s*(?:tool_call|params|code)\b[^>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class AlternateSubmission:
    """A trusted, case-scoped selection, optionally with a preselected Func."""

    spec: ToolSpec
    instructions: str
    normalize: Callable[[dict], tuple[dict | None, dict]]
    objective: str = ""

    @classmethod
    def from_choice(cls, choice) -> AlternateSubmission:
        """Convert an application's declaration at the native transport boundary."""
        if isinstance(choice, cls):
            return choice
        spec = choice.spec
        return cls(ToolSpec(spec.name, spec.description, spec.parameters_json),
                   choice.instructions, choice.normalize, getattr(choice, "objective", ""))

    def native_instructions(self) -> str:
        return (
            "SimpleAgent native action transport protocol. Use only the supplied task rules, "
            "observations and visible interaction history. Use declared observation or note "
            "tools in separate calls if needed. Finish every decision with exactly one standalone "
            "call to submit_action or " + self.spec.name + ". Put a brief action rationale in "
            "the assistant message, separate from the tool arguments. For submit_action use "
            "format tool_call and set content to a JSON string with exactly name and arguments "
            "from the task's available functions. Task examples describe actions within this "
            "transport. The adapter selects the action. Read the execution outcome in the next "
            "observation. Summaries and notes may help you remember prior observations.\n\n" + self.instructions
        )


def _error(detail: str) -> ModelResponseError:
    return ModelResponseError("invalid submit_action: " + detail)


def _strict_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise _error("duplicate JSON fields")
            result[key] = value
        return result

    def constant(value):
        raise _error("nonfinite JSON numbers")

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise _error("nonfinite JSON numbers")
        if isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
        finite(value)
        return value
    except ModelResponseError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise _error("malformed JSON") from None


def native_choice_instructions(choices: tuple[AlternateSubmission, ...]) -> str:
    if not choices:
        return NATIVE_INSTRUCTIONS
    if len(choices) == 1:
        return choices[0].native_instructions()
    names = ", ".join([SUBMISSION_NAME, *(choice.spec.name for choice in choices)])
    return (
        "SimpleAgent native action transport protocol. Use declared host tools in separate calls. "
        f"Finish each decision with exactly one standalone native call chosen from {names}. "
        "Give a brief public rationale in assistant content. For an ordinary task function, call "
        "submit_action with format tool_call and content a JSON string containing exactly name and "
        "arguments. For application choices, call the declared tool directly with its own arguments. "
        "The next observation reports the outcome. Use only the current decision's capability.\n\n"
        + "\n\n".join(f"{choice.spec.name}\n{choice.instructions}" for choice in choices)
    )


def _alternates(value):
    if value is None:
        return ()
    return value if isinstance(value, tuple) else (value,)


def register_submission(registry, alternate=None) -> None:
    """Reserve the declaration before caller-owned host tool registration."""
    registry.register_final(SUBMISSION_SPEC)
    for choice in _alternates(alternate):
        registry.register_final(AlternateSubmission.from_choice(choice).spec)


def _translated(completion, call, kind, translated, selection):
    assistant = Message("assistant", (TextPart(completion.text),) if completion.text else (), (call,),
                        native_assistant=completion.native_assistant)
    ack = Message("tool", (TextPart(
        "Synthetic adapter acknowledgement: Adapter selected action; not executed yet; next observation gives outcome."
        if translated is not None else
        "Adapter selected an application decision. The next observation reports the outcome."),),
        tool_call_id=call.call_id)
    event = {"kind": "action_translation", "call_id": call.call_id,
             "format": kind, "translated_action": translated, "source": "simple_agent_adapter"}
    if selection is not None:
        event["selection"] = {"name": call.name, "arguments": selection}
    return ModelCompletion(translated or "", completion.usage, context_messages=(assistant, ack)), event


def translate_submission(completion: ModelCompletion, *, max_bytes: int, max_characters: int,
                         alternate=None):
    """Return (completion, event) while preserving the provider's native pair.

    A final submission consumes one finite control slot per decision. It never
    enters ToolRegistry.execute, and ordinary host calls remain runtime-owned.
    """
    choices = {choice.spec.name: choice for choice in _alternates(alternate)}
    calls = [call for call in completion.tool_calls if call.name == SUBMISSION_NAME or call.name in choices]
    if not calls:
        return completion, None
    if len(calls) != 1 or len(completion.tool_calls) != 1 or completion.context_messages:
        raise _error("require exactly one standalone submission")
    call = calls[0]
    if len(call.arguments_json.encode("utf-8")) > 131072:
        raise _error("native arguments exceed their byte bound")
    arguments = _strict_json(call.arguments_json)
    selection = None
    if call.name in choices:
        if not isinstance(arguments, dict):
            raise _error(f"{call.name} arguments must be an object")
        try:
            action, selection = choices[call.name].normalize(arguments)
        except ValueError as error:
            raise _error(f"{call.name}: {error}") from None
        if action is None:
            try:
                encoded = json.dumps(selection, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                size = len(encoded.encode("utf-8"))
            except (TypeError, ValueError, RecursionError):
                raise _error("selection must contain valid finite Unicode JSON") from None
            if type(selection) is not dict or size > max_bytes or len(encoded) > max_characters:
                raise _error("expected a bounded application selection")
            return _translated(completion, call, "application", None, selection)
        kind, content = "tool_call", json.dumps(action, ensure_ascii=False, allow_nan=False)
    else:
        if not isinstance(arguments, dict) or set(arguments) != {"format", "content"}:
            raise _error("arguments must contain only format and content")
        kind, content = arguments["format"], arguments["content"]
    if kind not in ("tool_call", "params", "code", "raw") or not isinstance(content, str) or not content.strip():
        raise _error("unsupported format or empty content")
    try:
        size = len(content.encode("utf-8"))
    except UnicodeEncodeError:
        raise _error("content must be valid Unicode") from None
    if size > max_bytes or len(content) > max_characters:
        raise _error("decoded action exceeds its bound")
    if kind == "tool_call":
        payload = _strict_json(content)
        if (not isinstance(payload, dict) or set(payload) != {"name", "arguments"}
            or not isinstance(payload["name"], str) or not payload["name"].strip()
            or not isinstance(payload["arguments"], dict)):
            raise _error("tool_call content must be an inner name/arguments object")
        # Escape literal delimiters inside JSON strings. JSON decoding by the
        # existing environment restores the exact values without nested XML.
        try:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            body = body.replace("<", "\\u003c").replace(">", "\\u003e")
            body.encode("utf-8")
        except (ValueError, UnicodeEncodeError):
            raise _error("tool_call content must be valid finite Unicode JSON") from None
        translated = "<tool_call>" + body + "</tool_call>"
    else:
        if _ENVELOPE.search(content):
            raise _error("content cannot contain nested action envelopes")
        if kind == "code" and content.lstrip().startswith("```"):
            raise _error("code content must be complete plain source without fences")
        translated = "<params>" + content + "</params>" if kind == "params" else content
    if len(translated.encode("utf-8")) > max_bytes or len(translated) > max_characters:
        raise _error("translated action exceeds its bound")
    return _translated(completion, call, kind, translated, selection)
