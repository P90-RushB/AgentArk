"""Native OpenAI Responses and the ordered replay codec shared with LiteLLM."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from ..api_agent import APIAgent
from .action_submission import SUBMISSION_NAME
from .cache import cache_counts, compact_json, fingerprints
from .encoding import api_chat_messages, chat_messages, tool_declarations
from .models import ModelResponseError, SummaryResponseError
from .types import LiteLLMAssistantState, ModelCompletion, ModelRequest, ModelUsage, ToolCall


OPENAI_BASE_URL = "https://api.openai.com/v1"


def api_options(options: Mapping, *, provider: str, model: Any, thinking: Any) -> tuple[str, bool]:
    """Resolve native API settings identically at resume and construction time."""
    api = options.get("api", "chat_completions")
    if api not in ("chat_completions", "responses", "responses_websocket"):
        raise ValueError("simple_agent.api must be chat_completions, responses or responses_websocket")
    if "api" in options and (options.get("backend", "native") != "native" or provider == "codex"):
        raise ValueError("simple_agent.api requires a native HTTP API provider")
    if api != "chat_completions":
        if provider != "openai" or not isinstance(model, str) or not model.strip():
            raise ValueError("Native Responses requires provider: openai and an explicit model")
        if thinking is not None:
            raise ValueError("Native Responses uses reasoning_effort; thinking must be null")
    diagnostics = options.get("cache_diagnostics", api != "chat_completions")
    if type(diagnostics) is not bool or (diagnostics and provider == "codex"):
        raise ValueError("simple_agent.cache_diagnostics requires a boolean and an API provider")
    return api, diagnostics


def summary_cache_option(options: Mapping, *, api: str) -> str:
    """Resolve the native summary policy after api_options validates the backend."""
    policy = options.get("summary_prompt_cache", "default")
    if policy not in ("default", "disabled"):
        raise ValueError("simple_agent.summary_prompt_cache must be default or disabled")
    if policy == "disabled" and api not in ("responses", "responses_websocket"):
        raise ValueError("simple_agent.summary_prompt_cache: disabled requires native OpenAI Responses")
    return policy


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _json_value(value: Any) -> Any:
    """Detach SDK objects without stringifying unknown implementation objects."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        value = dump(mode="json", exclude_unset=True)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("non-string JSON object key")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError("unsupported SDK JSON value")


class ResponsesCodec:
    """Use the same bounded native replay state in independent adapter scopes."""
    label = "OpenAI"

    def _record_usage(self, usage: Any) -> None:
        self.last_response_metadata["usage"] = APIAgent._usage_to_jsonable(usage)
        if getattr(self.owner, "cache_diagnostics", False):
            self.last_response_metadata["cache_counts"] = cache_counts(usage)

    def _responses_parameters(self, request: ModelRequest, kwargs: dict, *, sdk_timeout=None) -> dict:
        owner = self.owner
        bound = request.max_output_tokens
        if request.purpose == "action" and owner.max_completion_tokens is not None:
            bound = min(bound, owner.max_completion_tokens)
        if bound < 16:
            raise ValueError("OpenAI Responses requires an output token budget of at least 16")
        kwargs.update(max_output_tokens=bound, store=False, include=["reasoning.encrypted_content"])
        if owner.temperature is not None:
            kwargs["temperature"] = owner.temperature
        if owner.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": owner.reasoning_effort}
        if sdk_timeout is not None:
            kwargs["timeout"] = sdk_timeout
        if request.tools:
            kwargs["tools"] = [{"type": "function", **tool["function"], "strict": False}
                               for tool in tool_declarations(request.tools)]
        if request.purpose == "action" and any(tool.name == SUBMISSION_NAME for tool in request.tools):
            kwargs["tool_choice"] = owner.tool_choice
        return kwargs

    def request_messages(self, request: ModelRequest) -> list[dict]:
        messages = (chat_messages(request.messages) if request.purpose == "summary" else
                    api_chat_messages(request.messages, native_scope=self.native_scope))
        result = []
        for message in messages:
            if "responses_output" in message:
                result.extend(message["responses_output"])
                continue
            role, content = message["role"], message.get("content")
            if role == "tool":
                result.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                               "output": content or ""})
                continue
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
            converted = []
            for part in parts:
                if part.get("type") == "text":
                    converted.append({"type": "output_text" if role == "assistant" else "input_text", "text": part["text"]})
                elif part.get("type") == "image_url" and role != "assistant":
                    image = part["image_url"]
                    converted.append({"type": "input_image", "image_url": image["url"] if isinstance(image, dict) else image})
                else:
                    raise ModelResponseError(f"unsupported {self.label} Responses message content")
            if converted:
                result.append({"type": "message", "role": role, "content": converted})
            for call in message.get("tool_calls") or ():
                result.append({"type": "function_call", "call_id": call["id"],
                               "name": call["function"]["name"], "arguments": call["function"]["arguments"]})
        return result

    def _state(self, native: dict) -> LiteLLMAssistantState:
        try:
            state = LiteLLMAssistantState(self.native_scope, json.dumps(
                _json_value(native), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ModelResponseError(f"{self.label} returned invalid native assistant state") from None
        self.last_response_metadata["native_assistant"] = {"scope": state.scope, "message": state.message}
        return state

    def _responses_completion(self, response: Any, request: ModelRequest) -> ModelCompletion:
        usage = _field(response, "usage")
        self._record_usage(usage)
        status = _field(response, "status")
        self.last_response_metadata["status"] = status
        details = _field(response, "incomplete_details")
        incomplete = (request.purpose == "summary" and status == "incomplete"
                      and _field(details, "reason") == "max_output_tokens")
        if _field(response, "error") or (status != "completed" and not incomplete):
            raise ModelResponseError(f"{self.label} Responses completion was not complete")
        output = _field(response, "output")
        if not isinstance(output, (list, tuple)) or len(output) > 256:
            raise ModelResponseError(f"{self.label} returned invalid Responses output")
        texts, calls = [], []
        try:
            raw_output = _json_value(output)
            for item in raw_output:
                if not isinstance(item, dict):
                    raise ValueError("invalid output item")
                kind = item.get("type")
                if kind == "message":
                    if item.get("role") != "assistant" or (item.get("status", "completed") != "completed" and not incomplete):
                        raise ValueError("incomplete assistant output")
                    content = item.get("content")
                    if not isinstance(content, list):
                        raise ValueError("invalid output content")
                    for part in content:
                        if not isinstance(part, dict) or part.get("type") != "output_text" or not isinstance(part.get("text"), str):
                            raise ValueError("unsupported or refused output content")
                        texts.append(part["text"])
                elif kind == "function_call":
                    # OpenAI's function-call status is optional and nullable;
                    # the response's completed status is checked above.
                    if item.get("status") not in (None, "completed"):
                        raise ValueError("incomplete tool output")
                    calls.append(ToolCall(item.get("call_id"), item.get("name"), item.get("arguments")))
                elif kind != "reasoning":
                    raise ValueError("unsupported output item")
            if calls and not request.tools:
                raise ValueError("unavailable tools")
            counts = ModelUsage(_field(usage, "input_tokens"), _field(usage, "output_tokens"), _field(usage, "total_tokens"))
            content = "".join(texts).strip()
            native = {"role": "assistant", "content": content, "responses_output": raw_output}
            if calls:
                native["tool_calls"] = [{"id": call.call_id, "type": "function", "function": {
                    "name": call.name, "arguments": call.arguments_json}} for call in calls]
            state = self._state(native) if raw_output and request.purpose == "action" else None
            completion = ModelCompletion(content, counts, tuple(calls), native_assistant=state)
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ModelResponseError(f"{self.label} returned invalid Responses content, tools or usage") from None
        return self._validate_completion(completion, request, incomplete)

    def _validate_completion(self, completion: ModelCompletion, request: ModelRequest, incomplete: bool) -> ModelCompletion:
        if incomplete:
            raise SummaryResponseError("incomplete", completion.usage)
        if request.purpose == "summary" and not completion.text:
            raise SummaryResponseError("empty_content", completion.usage)
        if request.purpose == "action" and not completion.text and not completion.tool_calls:
            raise ModelResponseError(f"{self.label} returned no assistant content or tool calls")
        return completion


@dataclass(frozen=True)
class _Cursor:
    response_id: str
    parameters: bytes
    # Ordered hashes of one full input and its validated native output.
    prefix: tuple[tuple[bytes, int], ...]


def _unique_fields(pairs: list) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ModelResponseError("Duplicate JSON field in Responses WebSocket event")
    return fields


class _Restart(Exception):
    """A provider rejection before generation, eligible for one full send."""


class ResponsesModel(ResponsesCodec):
    """An owned HTTP client, optionally with a private single-lane action socket."""
    def __init__(self, owner: Any, *, websocket: bool = False) -> None:
        self.owner = owner
        self.websocket = websocket
        self.client = None
        self._socket = None
        self._cursor: _Cursor | None = None
        self._completed_ids: set[bytes] = set()
        self.input_fingerprints = None
        self.last_response_metadata: dict = {}

    @property
    def native_scope(self) -> str:
        return "simple-responses:" + sha256(compact_json([self.owner.base_url, self.owner.model])).hexdigest()

    def request_parameters(self, request: ModelRequest) -> dict:
        params = self._responses_parameters(request, {"model": self.owner.model})
        if request.purpose == "summary" and self.owner.summary_prompt_cache == "disabled":
            # Portable summary input has no breakpoints. Explicit mode therefore
            # skips both reads and writes without changing action caching.
            params["prompt_cache_options"] = {"mode": "explicit"}
        return params

    def request_transport(self, request: ModelRequest) -> dict:
        parsed = urlsplit(self.owner.base_url)
        endpoint = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
        ws = self.websocket and request.purpose == "action"
        return {"backend": "native", "api": "responses", "endpoint": endpoint,
                "transport": "websocket" if ws else "http", "kind": "logical_sdk_request",
                "sdk_method": "responses.connect" if ws else "responses.create"}

    def _client(self):
        if self.client is None:
            from openai import AsyncOpenAI
            if not self.owner._api_key:
                raise ValueError("Native Responses requires an API key or OPENAI_API_KEY")
            kwargs = {"api_key": self.owner._api_key, "base_url": self.owner.base_url,
                      "max_retries": self.owner.max_retries}
            if self.owner.timeout_s is not None:
                kwargs["timeout"] = self.owner.timeout_s
            self.client = AsyncOpenAI(**kwargs)
        if not hasattr(self.client, "responses"):
            raise RuntimeError("Native Responses requires a recent OpenAI SDK; install agent-ark[responses]")
        return self.client

    async def _connect(self):
        client = self._client()
        connect = getattr(client.responses, "connect", None)
        if not callable(connect):
            raise RuntimeError("Responses WebSocket support requires agent-ark[responses]")
        # The SDK sends authorization on connect but omits these HTTP headers.
        headers = {name: value for name, value in (
            ("OpenAI-Project", getattr(client, "project", None)),
            ("OpenAI-Organization", getattr(client, "organization", None))) if value}
        try:
            from websockets.asyncio.client import connect as _ws_connect  # noqa: F401
        except ImportError:
            raise RuntimeError("Responses WebSocket support requires agent-ark[responses]") from None
        # Disable automatic resumption. A new connection cannot use an old ID
        # with store=false. Only opening the connection can use network retries.
        for attempt in range(self.owner.max_retries + 1):
            try:
                return await connect(max_retries=0, extra_headers=headers, websocket_connection_options={
                    # websockets otherwise imposes a separate 10-second deadline.
                    # The runtime's remaining decision time still bounds this await.
                    "open_timeout": self.owner.timeout_s, "max_size": 4 * 1024 * 1024, "close_timeout": 1,
                }).enter()
            except OSError:
                if attempt == self.owner.max_retries:
                    raise
                await asyncio.sleep(min(2, 0.25 * (attempt + 1)))

    async def _disconnect(self) -> None:
        socket, self._socket, self._cursor = self._socket, None, None
        self._completed_ids.clear()
        if socket is not None:
            try:
                await asyncio.wait_for(socket.close(), timeout=2)
            except Exception:
                # Invalidate before closing so cleanup never revives a stale ID
                # or masks the original cancellation / protocol error.
                pass

    async def close(self) -> None:
        await self._disconnect()
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def _receive(self, previous: str | None) -> dict:
        started = False
        response_id = None
        while True:
            event = json.loads(await self._socket.recv_bytes(), object_pairs_hook=_unique_fields)
            if not isinstance(event, dict) or not isinstance(event.get("type"), str) or event.get("stream_id") is not None:
                raise ModelResponseError("Invalid Responses WebSocket event")
            kind = event["type"]
            if kind == "error":
                code = _field(event.get("error"), "code") or event.get("code")
                if not started and (code == "websocket_connection_limit_reached" or
                                    (previous and code == "previous_response_not_found")):
                    raise _Restart(code)
                raise ModelResponseError("Responses WebSocket request failed")
            started = True
            if kind not in ("response.created", "response.in_progress", "response.completed",
                            "response.failed", "response.incomplete", "response.cancelled"):
                # Never execute partial tools or assemble text from deltas.
                if not kind.startswith("response."):
                    raise ModelResponseError("Unexpected Responses WebSocket event")
                continue
            response = event.get("response")
            if not isinstance(response, dict):
                raise ModelResponseError("Missing Responses WebSocket response")
            identifier = response.get("id")
            if response_id is not None and identifier is not None and identifier != response_id:
                raise ModelResponseError("Responses WebSocket response ID changed")
            if identifier is not None:
                response_id = identifier
            if kind in ("response.created", "response.in_progress"):
                continue
            if (response.get("status") != kind.removeprefix("response.")
                    or response.get("previous_response_id", previous) != previous
                    or response.get("store", False) is not False):
                self._record_usage(response.get("usage"))
                raise ModelResponseError("Inconsistent Responses WebSocket completion")
            if kind == "response.completed":
                if not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 512:
                    raise ModelResponseError("Missing or invalid Responses WebSocket response ID")
                digest = sha256(identifier.encode("utf-8")).digest()
                if digest in self._completed_ids or identifier == previous:
                    raise ModelResponseError("Repeated Responses WebSocket response ID")
                self._completed_ids.add(digest)
            return response

    async def _action(self, request: ModelRequest, messages: list[dict], params: dict) -> ModelCompletion:
        settings = sha256(compact_json(params)).digest()
        items = self.input_fingerprints = fingerprints(messages)
        audit = self.last_response_metadata["transport"]
        audit["logical_input_bytes"] = _array_size(items)
        reason = "initial"
        # SDK 2.x has no public connection status. Use the underlying close code
        # only as a pre-send hint. Never replay an ambiguous send or receive.
        if getattr(getattr(self._socket, "_connection", None), "close_code", None) is not None:
            reason = "closed"
            await self._disconnect()
        for attempt in range(2):
            if self._socket is None:
                self._socket = await self._connect()
            cursor = self._cursor
            previous, offset = None, 0
            if cursor is not None:
                if settings != cursor.parameters:
                    reason = "parameters_changed"
                elif len(items) <= len(cursor.prefix) or items[:len(cursor.prefix)] != cursor.prefix:
                    reason = "prefix_changed"
                else:
                    previous, offset = cursor.response_id, len(cursor.prefix)
                    reason = "exact_prefix"
            event = {"type": "response.create", **params, "input": messages[offset:]}
            if previous is not None:
                event["previous_response_id"] = previous
            data = compact_json(event)
            send = {"mode": "delta" if offset else "full", "reason": reason,
                    "input_items": len(items) - offset, "input_bytes": _array_size(items[offset:]),
                    "event_bytes": len(data), "status": "sending"}
            audit["attempts"].append(send)
            await self._socket.send_raw(data.decode("utf-8"))
            send["status"] = "sent"
            try:
                response = await self._receive(previous)
            except _Restart as rejection:
                reason = str(rejection)
                send.update(status="rejected", reason=reason)
                if attempt:
                    raise ModelResponseError("Responses WebSocket restart failed") from None
                await self._disconnect()
                continue
            send["status"] = response["status"]
            completion = self._responses_completion(response, request)
            self._cursor = _Cursor(response["id"], settings, items + fingerprints(response["output"]))
            return completion

    async def complete(self, request: ModelRequest) -> ModelCompletion:
        self.last_response_metadata = {}
        self.input_fingerprints = None
        params = self.request_parameters(request)
        messages = self.request_messages(request)
        audit = self.last_response_metadata["transport"] = {"logical_input_items": len(messages)}
        if self.websocket and request.purpose == "action":
            audit["attempts"] = []
            try:
                return await self._action(request, messages, params)
            except BaseException:
                await self._disconnect()
                raise
        # Summaries always use portable full context, independent of action lineage.
        audit.update(mode="full", input_bytes=len(compact_json(messages)))
        response = await self._client().responses.create(input=messages, **params)
        return self._responses_completion(response, request)


def _array_size(items: tuple[tuple[bytes, int], ...]) -> int:
    return 2 + max(0, len(items) - 1) + sum(size for _, size in items)
