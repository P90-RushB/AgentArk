"""Application-owned final choices. Harness adapters transport, never dispatch, them."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ApplicationSpec:
    name: str
    description: str
    parameters_json: str

    @property
    def schema(self) -> dict:
        return json.loads(self.parameters_json)


@dataclass(frozen=True)
class ApplicationChoice:
    """A case-scoped declaration with a pure validator shared across transports.

    normalize returns an optional ordinary Func and validated application
    arguments. No action is dispatched until the evaluator commits the choice.
    Adapters return action_selection={name, arguments} next to the usual
    action/assistant pair. Choices with no preselected Func use action=None.
    """

    spec: ApplicationSpec
    instructions: str
    normalize: Callable[[dict], tuple[dict | None, dict]]
    objective: str = ""


def decode_application_choice(payload: str, choices: tuple[ApplicationChoice, ...]) -> tuple[str | None, dict]:
    """Strict text adapter for one {name,arguments} selection, without any XML."""
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate application field")
            result[key] = value
        return result

    try:
        if len(payload.encode("utf-8")) > 131072:
            raise ValueError("oversized application choice")
        value = json.loads(payload, object_pairs_hook=unique)
        # Reject overflowing literals (1e999), NaN, and malformed Unicode.
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise ValueError("Application choice requires bounded, finite, unique-field UTF-8 JSON") from None
    if (type(value) is not dict or set(value) != {"name", "arguments"}
            or type(value["name"]) is not str or type(value["arguments"]) is not dict):
        raise ValueError("Expected one application choice with name and arguments")
    choice = next((item for item in choices if item.spec.name == value["name"]), None)
    if choice is None:
        raise ValueError("Unavailable application choice")
    action, arguments = choice.normalize(value["arguments"])
    return selected_func(action), {"name": choice.spec.name, "arguments": arguments}


def selected_func(action: dict | None) -> str | None:
    if action is None:
        return None
    body = json.dumps(action, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return "<tool_call>" + body + "</tool_call>"
