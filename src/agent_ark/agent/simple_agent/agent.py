"""Stateful, bounded API agent for append-only AgentArk delta messages.

The runtime manages private conversation memory and optional host file tools.
Final environment actions still use APIAgent's existing extraction contract.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import threading
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Mapping, Optional
from urllib.parse import urlparse

from ..api_agent import APIAgent
from ..base_agent import BaseAgent
from .cache import CacheTrace, cache_counts, cache_totals
from .encoding import api_chat_messages, chat_messages, tool_declarations
from .models import ModelResponseError, SubmissionResponseError, SummaryResponseError
from .responses_model import OPENAI_BASE_URL, ResponsesModel, api_options, summary_cache_option
from .runtime import SimpleRuntime, SimpleRuntimeConfig
from .tools import FileWorkspace, RecordSnapshot, ToolLimits, ToolRegistry
from .transition_tools import TIMELINE_FILE, realtime_timeline_file
from .types import (
    AgentInputIdentity, AgentLimitError, AgentRequest, AgentReuseError, ImagePart, Message, ModelCompletion,
    ModelRequest, ModelUsage, NativeAssistantState, TextPart, ToolCall,
)
from .action_submission import (
    AlternateSubmission, SUBMISSION_NAME, native_choice_instructions, register_submission, translate_submission,
)
from .prompt_adapter import adapt_native_environment_pin

if TYPE_CHECKING:
    from .command import CommandProfile


_INSTRUCTIONS = (
    "Choose the next AgentArk environment action using only the supplied task "
    "instructions, observations, and visible interaction history. You may use "
    "the declared host function tools before answering, when they are available. "
    "Host function tool calls inspect only your own visible records or private "
    "notes; they do not operate the environment. Environment action API text "
    "such as <tool_call>...</tool_call> is different from host function calls: "
    "return that text in your final assistant answer when the task requests it. "
    "Preserve the task's specified final action format, including C# source for "
    "code actions. Do not wrap the final answer in a new harness JSON schema. "
    "Model notes and summaries are memory aids, not new environment facts."
)


def _mapping(value: Any, name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _response_field(value: Any, name: str) -> tuple[bool, Any]:
    """Read only an explicit response field, including SDK extra fields.

    SDK optional attributes can default to None without having appeared on the
    wire. Their field-set metadata distinguishes that case from explicit null.
    """
    if isinstance(value, Mapping):
        if name in value:
            return True, value[name]
    else:
        fields_set = getattr(value, "model_fields_set", None)
        if fields_set is None:
            fields_set = getattr(value, "__fields_set__", None)
        if isinstance(fields_set, (set, frozenset)):
            if name in fields_set:
                return True, getattr(value, name, None)
        else:
            missing = object()
            item = getattr(value, name, missing)
            if item is not missing:
                return True, item
    extra = _field(value, "model_extra")
    if isinstance(extra, Mapping) and name in extra:
        return True, extra[name]
    return False, None


def _usage_dict(usage: ModelUsage) -> dict:
    return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens}


def _total_usage(usages: list[ModelUsage]) -> dict:
    def total(name: str) -> Optional[int]:
        values = [getattr(usage, name) for usage in usages]
        return sum(values) if all(value is not None for value in values) else None
    return {name: total(name) for name in ("input_tokens", "output_tokens", "total_tokens")}


class _LoopOwner:
    """A single event loop owns all requests and the default HTTP client."""
    def __init__(self, *, cancel_pending_on_close: bool = False) -> None:
        self.loop = asyncio.new_event_loop()
        self.cancel_pending_on_close = cancel_pending_on_close
        self.thread = threading.Thread(target=self._run, name="agentark-simple-loop", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        if self.cancel_pending_on_close:
            # Optional SDKs may create background logging tasks on this private
            # loop. Cancel only these tasks, leaving shared SDK clients alone.
            async def drain() -> None:
                current = asyncio.current_task()
                pending = [task for task in asyncio.all_tasks(self.loop) if task is not current]
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.wait(pending, timeout=2.0)
                await self.loop.shutdown_asyncgens()
            self.loop.run_until_complete(drain())
        self.loop.close()

    def run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


class _OpenAIModel:
    def __init__(self, owner: "SimpleAgent") -> None:
        self.owner = owner
        self.client = None
        self.last_response_metadata: dict = {}

    @property
    def native_scope(self) -> str:
        identity = json.dumps([self.owner.base_url, self.owner.model], ensure_ascii=False, separators=(",", ":"))
        return "simple-api:" + sha256(identity.encode("utf-8")).hexdigest()

    def request_messages(self, request: ModelRequest) -> list[dict[str, object]]:
        if request.purpose == "summary":
            return chat_messages(request.messages)
        return api_chat_messages(request.messages, native_scope=self.native_scope)

    def _response_reasoning(self, message: Any) -> tuple[dict, str | None]:
        # Closed native field families. OpenRouter details retain precedence;
        # a Volcengine encrypted field identifies its original-name protocol.
        extra = _field(message, "model_extra", {})
        details = _field(message, "reasoning_details")
        if details is None:
            details = _field(extra, "reasoning_details")
        try:
            if details is not None and (not isinstance(details, list) or any(not isinstance(part, dict) for part in details)):
                raise ValueError("invalid reasoning details")
            encrypted_present, encrypted = (False, None) if details else _response_field(message, "encrypted_content")
            summary_present, summary = _response_field(message, "reasoning_content") if encrypted_present else (False, None)
            # Some OpenRouter responses carry an empty foreign encrypted field.
            # Preserve their existing plaintext reasoning when no native summary
            # field was actually supplied.
            plaintext = next((value for value in (_field(message, "reasoning"), _field(extra, "reasoning"))
                              if isinstance(value, str) and value), None)
            use_encrypted = encrypted_present and not (
                encrypted in (None, "") and not summary_present and plaintext is not None)
            reasoning = None
            if use_encrypted:
                audit = {"encrypted_content": encrypted}
                if summary_present:
                    audit["reasoning_content"] = summary
                if any(value is not None and not isinstance(value, str) for value in audit.values()):
                    raise ValueError("invalid encrypted reasoning")
                if details is not None:
                    audit["reasoning_details"] = details
            else:
                for value in (_field(message, "reasoning"), _field(message, "reasoning_content"),
                              _field(extra, "reasoning"), _field(extra, "reasoning_content")):
                    if value is not None and value != "":
                        reasoning = value
                        break
                if reasoning is not None and not isinstance(reasoning, str):
                    raise ValueError("invalid reasoning text")
                audit = {name: value for name, value in (("reasoning", reasoning), ("reasoning_details", details))
                         if value is not None}
            audit_json = json.dumps(audit, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if len(audit_json.encode("utf-8")) > 1024 * 1024:
                raise ValueError("native reasoning audit exceeds its bound")
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ModelResponseError("chat client returned invalid native assistant state") from None
        detached = json.loads(audit_json)
        self.last_response_metadata.update(detached)
        if detached.get("reasoning_details"):
            native = {"reasoning_details": detached["reasoning_details"]}
        elif use_encrypted:
            native = {name: detached[name] for name in ("reasoning_content", "encrypted_content") if name in detached}
        elif detached.get("reasoning"):
            native = {"reasoning": detached["reasoning"]}
        else:
            native = {}
        return native, detached.get("reasoning")

    def _native_assistant(self, message: Any, calls: Any, *, reasoning_fields: dict) -> NativeAssistantState | None:
        if not reasoning_fields:
            return None
        try:
            native = {"role": "assistant", "content": _field(message, "content")}
            if _field(message, "tool_calls") is not None:
                native["tool_calls"] = [{"id": _field(call, "id"), "type": _field(call, "type"), "function": {
                    "name": _field(_field(call, "function"), "name"),
                    "arguments": _field(_field(call, "function"), "arguments")}} for call in calls]
            native.update(reasoning_fields)
            state = NativeAssistantState(self.native_scope, json.dumps(
                native, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ModelResponseError("chat client returned invalid native assistant state") from None
        self.last_response_metadata["native_assistant"] = {"scope": state.scope, "message": state.message}
        return state

    def request_parameters(self, request: ModelRequest) -> dict:
        owner = self.owner
        kwargs = {"model": owner.model, "extra_body": dict(owner.extra_body),
                  owner.output_token_parameter: request.max_output_tokens}
        if request.purpose == "action" and owner.max_completion_tokens is not None:
            kwargs[owner.output_token_parameter] = min(request.max_output_tokens, owner.max_completion_tokens)
        if owner.temperature is not None:
            kwargs["temperature"] = owner.temperature
        if owner._request_reasoning_effort is not None:
            kwargs["reasoning_effort"] = owner._request_reasoning_effort
        if owner.timeout_s is not None:
            kwargs["timeout"] = owner.timeout_s
        if request.tools:
            kwargs["tools"] = tool_declarations(request.tools)
        if request.purpose == "action" and any(tool.name == SUBMISSION_NAME for tool in request.tools):
            kwargs["tool_choice"] = owner.tool_choice
        return kwargs

    async def complete(self, request: ModelRequest) -> ModelCompletion:
        self.last_response_metadata = {}
        messages = self.request_messages(request)
        if self.client is None:
            from openai import AsyncOpenAI
            kwargs = {"api_key": self.owner._api_key, "base_url": self.owner.base_url,
                      "max_retries": self.owner.max_retries}
            if self.owner.timeout_s is not None:
                kwargs["timeout"] = self.owner.timeout_s
            self.client = AsyncOpenAI(**kwargs)
        response = await self.client.chat.completions.create(
            messages=messages, **self.request_parameters(request))
        usage = _field(response, "usage")
        self.last_response_metadata = {"usage": APIAgent._usage_to_jsonable(usage)}
        if getattr(self.owner, "cache_diagnostics", False):
            self.last_response_metadata["cache_counts"] = cache_counts(usage)
        choices = _field(response, "choices")
        if not isinstance(choices, (list, tuple)) or len(choices) != 1:
            raise ModelResponseError("chat client must return exactly one completion")
        choice = choices[0]
        finish_reason = _field(choice, "finish_reason")
        self.last_response_metadata["finish_reason"] = finish_reason
        message = _field(choice, "message")
        content = APIAgent._coerce_response_text(_field(message, "content"))
        reasoning_fields, reasoning = self._response_reasoning(message)
        # assistant_raw is an audit convenience only, never working context.
        self.last_response_metadata["assistant_raw"] = APIAgent._combine_reasoning_and_content(
            reasoning=reasoning or "", content=content)
        self.last_response_metadata["refusal"] = _field(message, "refusal")
        calls = _field(message, "tool_calls")
        if calls is None:
            calls = ()
        if not isinstance(calls, (list, tuple)) or len(calls) > 32:
            raise ModelResponseError("chat client returned invalid tool calls")
        summary_incomplete = request.purpose == "summary" and finish_reason == "length"
        if finish_reason not in (None, "stop", "tool_calls") and not summary_incomplete:
            raise ModelResponseError("chat completion was not complete")
        if _field(message, "refusal"):
            raise ModelResponseError("chat client refused completion")
        if calls and (not request.tools or finish_reason not in (None, "tool_calls")):
            raise ModelResponseError("chat client requested unavailable tools")
        if not calls and finish_reason == "tool_calls":
            raise ModelResponseError("chat client returned no tool calls")
        native = self._native_assistant(message, calls, reasoning_fields=reasoning_fields)
        try:
            parsed = []
            for call in calls:
                if _field(call, "type") != "function":
                    raise ValueError("unsupported tool")
                function = _field(call, "function")
                parsed.append(ToolCall(_field(call, "id"), _field(function, "name"), _field(function, "arguments")))
            counts = ModelUsage(_field(usage, "prompt_tokens"), _field(usage, "completion_tokens"), _field(usage, "total_tokens"))
            completion = ModelCompletion(content, counts, tuple(parsed),
                native_assistant=native if request.purpose == "action" else None)
        except (ValueError, TypeError):
            raise ModelResponseError("chat client returned invalid tools or usage") from None
        if summary_incomplete:
            raise SummaryResponseError("incomplete", counts)
        if request.purpose == "summary" and not content:
            raise SummaryResponseError("empty_content", counts)
        if request.purpose == "action" and not content and not parsed:
            raise ModelResponseError("chat client returned no assistant content or tool calls")
        return completion

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None


class _TracedModel:
    def __init__(self, backend: Any, *, native_submission: bool = False, config=None, tool_choice: str = "required",
                 choices: tuple[AlternateSubmission, ...] = (), cache_diagnostics: bool = False) -> None:
        self.backend = backend
        self.cache = CacheTrace() if cache_diagnostics else None
        self.native_submission = native_submission
        self.config = config
        self.tool_choice = tool_choice
        self.choices = choices
        self.alternate_tool_names = tuple(choice.spec.name for choice in choices)
        self.calls: list[dict] = []
        self.usages: list[tuple[str, ModelUsage]] = []
        self.events: list[dict] = []

    def _failure_metadata(self, record: dict, request: ModelRequest, error: Exception | None = None, *, backend_called: bool = True) -> None:
        metadata = getattr(self.backend, "last_response_metadata", None) if backend_called else None
        raw_record_usage = record.get("usage") or {}
        usage = ModelUsage(raw_record_usage.get("input_tokens"), raw_record_usage.get("output_tokens"), raw_record_usage.get("total_tokens"))
        if isinstance(error, SummaryResponseError):
            usage = error.usage
        if metadata:
            record["response_metadata"] = dict(metadata)
            if metadata.get("native_assistant") is not None:
                record["native_assistant"] = metadata["native_assistant"]
            raw = metadata.get("usage") or {}
            try:
                if raw:
                    usage = ModelUsage(raw.get("prompt_tokens", raw.get("input_tokens")),
                                       raw.get("completion_tokens", raw.get("output_tokens")), raw.get("total_tokens"))
            except (ValueError, TypeError, AttributeError):
                pass
        record["usage"] = _usage_dict(usage)
        self.usages.append((request.purpose, usage))

    async def complete(self, request: ModelRequest) -> ModelCompletion:
        record = {"purpose": request.purpose,
                  "max_output_tokens": request.max_output_tokens, "input_tokens": request.input_tokens,
                  "token_count_is_estimate": request.token_count_is_estimate,
                  "tools": tool_declarations(request.tools), "status": "pending"}
        if getattr(request, "compaction_json", None) is not None:
            record["compaction"] = json.loads(request.compaction_json)
        record["request_images"] = [
            {"message_index": message_index, "part_index": part_index, "role": message.role,
             "sha256": sha256(part.data).hexdigest(), "bytes": len(part.data),
             "mime_type": part.mime_type, "width": part.width, "height": part.height}
            for message_index, message in enumerate(request.messages)
            for part_index, part in enumerate(message.parts) if isinstance(part, ImagePart)]
        parameters = getattr(self.backend, "request_parameters", None)
        if callable(parameters):
            record["parameters"] = parameters(request)
        self.calls.append(record)
        backend_called = False
        try:
            encoder = getattr(self.backend, "request_messages", None)
            record["request_messages"] = encoder(request) if callable(encoder) else chat_messages(request.messages)
            transport = getattr(self.backend, "request_transport", None)
            if callable(transport):
                record["request_transport"] = transport(request)
            backend_called = True
            completion = await self.backend.complete(request)
            if not isinstance(completion, ModelCompletion):
                raise ModelResponseError("model returned an invalid completion")
            record.update({"status": "completed", "completion": completion.text,
                           "tool_calls": [asdict(call) for call in completion.tool_calls],
                           "usage": _usage_dict(completion.usage)})
            metadata = getattr(self.backend, "last_response_metadata", None)
            if metadata:
                record["response_metadata"] = dict(metadata)
                if metadata.get("native_assistant") is not None:
                    record["native_assistant"] = metadata["native_assistant"]
            if completion.native_assistant is not None:
                native = completion.native_assistant
                record["native_assistant"] = {"scope": native.scope, "message": native.message}
            translated = completion
            if (self.native_submission and request.purpose == "action"
                and any(tool.name == SUBMISSION_NAME for tool in request.tools)):
                if self.tool_choice == "required" and not completion.tool_calls:
                    raise ModelResponseError("native tool_choice=required returned no native function call")
                try:
                    translated, event = translate_submission(completion,
                        max_bytes=self.config.max_action_output_bytes,
                        max_characters=self.config.max_action_output_characters,
                        alternate=self.choices)
                except ModelResponseError as error:
                    # A structurally valid provider reply with a bad action
                    # selection is correctable within this decision. Preserve
                    # every call and any opaque native state for runtime replay.
                    raise SubmissionResponseError(completion, str(error)) from None
                if event is not None:
                    self.events.append(event)
            self.usages.append((request.purpose, completion.usage))
            return translated
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            self._failure_metadata(record, request, backend_called=backend_called)
            raise
        except SubmissionResponseError as exc:
            if "tool_calls" not in record:
                # A transport can reject a batch before translation. Audit its original calls.
                record.update(completion=exc.completion.text,
                              tool_calls=[asdict(call) for call in exc.completion.tool_calls],
                              usage=_usage_dict(exc.completion.usage))
            record.update({"status": "rejected", "error_type": type(exc).__name__, "error": exc.reason})
            self._failure_metadata(record, request, exc, backend_called=backend_called)
            raise
        except Exception as exc:
            record.update({"status": "failed", "error_type": type(exc).__name__})
            self._failure_metadata(record, request, exc, backend_called=backend_called)
            raise
        finally:
            if backend_called:
                if isinstance(self.backend, ResponsesModel):
                    actual = record.get("response_metadata", {}).pop("transport", {})
                    record["request_transport"].update(actual)
                if self.cache is not None:
                    self.cache.record(record, self.backend.input_fingerprints if isinstance(self.backend, ResponsesModel) else None)


@dataclass
class _AgentState:
    runtime: SimpleRuntime
    model: _TracedModel
    workspace: Optional[FileWorkspace] = None
    directory: Any = None
    commands: Any = None
    command_scope: ExitStack | None = None
    resources: ExitStack | None = None
    pins: tuple[Message, ...] = ()
    env_pins: tuple[Message, ...] = ()
    initialized: bool = False
    turn: int = 0
    attempt: int = 1
    last_final: Optional[str] = None
    last_identity: Optional[AgentInputIdentity] = None
    published_records: int = 0
    published_bytes: int = 0


@dataclass(frozen=True)
class _TransitionRecord:
    source: AgentInputIdentity
    snapshot: RecordSnapshot
    index: Message


class SimpleAgent(BaseAgent):
    """Explicit opt-in alternative to APIAgent, consuming ``messages: delta``.

    ``simple_agent_config`` accepts ``context`` (SimpleRuntimeConfig fields),
    ``tools`` (``enabled``, ``workspace_parent``, ``limits``, optional ``command``), and
    ``output_token_parameter`` (``max_completion_tokens`` or ``max_tokens``).
    For native OpenAI, ``api`` selects Chat Completions (default), ``responses``
    or ``responses_websocket``. ``cache_diagnostics`` records API cache metrics.
    On supported native Responses models, ``summary_prompt_cache: disabled``
    skips prompt cache reads and writes for summaries only.
    ``backend: litellm`` opts into the optional SDK with a required qualified
    ``litellm.model`` and ``litellm.api`` (``chat_completions`` or ``responses``).
    An injected async ``model_backend`` is caller-owned and useful for tests.
    Configure ``tools.command.profile`` or pass a trusted ``command_profile``
    after opting in. Only a Python caller may inject an executor backend.
    """
    def __init__(
        self, name: str = "SimpleAgent", api_key: Optional[str] = None,
        base_url: Optional[str] = None, model: Optional[str] = None,
        temperature: Optional[float] = 0.2, provider: str = "auto",
        timeout_s: Optional[float] = 1800.0, max_retries: int = 0,
        thinking: Any = None, reasoning_effort: Optional[str] = None,
        max_completion_tokens: Optional[int] = 30000, *,
        simple_agent_config: Optional[Mapping] = None, env_message_mode: str = "delta",
        model_backend: Any = None, tool_setup: Any = None, codex_bin: Optional[str] = None,
        command_profile: CommandProfile | None = None,
    ) -> None:
        super().__init__(name)
        if env_message_mode != "delta":
            raise ValueError("SimpleAgent requires append-only env messages with return_mode: delta")
        self.env_message_mode = env_message_mode
        config = _mapping(simple_agent_config, "simple_agent")
        unknown = set(config) - {"context", "tools", "output_token_parameter", "tool_choice", "backend", "litellm",
                                 "api", "cache_diagnostics", "summary_prompt_cache"}
        if unknown:
            raise ValueError("unknown simple_agent settings: " + ", ".join(sorted(unknown)))
        self.backend = config.get("backend", "native")
        if self.backend not in ("native", "litellm"):
            raise ValueError("simple_agent.backend must be native or litellm")
        self.litellm_config = _mapping(config.get("litellm"), "simple_agent.litellm")
        if self.backend == "litellm":
            from .litellm_model import validate_litellm_config
            self.litellm_config = validate_litellm_config(self.litellm_config)
        elif self.litellm_config:
            raise ValueError("simple_agent.litellm requires backend: litellm")
        self.context_config = SimpleRuntimeConfig(**_mapping(config.get("context"), "simple_agent.context"))
        self.tools_config = _mapping(config.get("tools"), "simple_agent.tools")
        unknown_tools = set(self.tools_config) - {"enabled", "workspace_parent", "limits", "command"}
        if unknown_tools:
            raise ValueError("unknown simple_agent.tools settings: " + ", ".join(sorted(unknown_tools)))
        self.tools_enabled = self.tools_config.get("enabled", False)
        if type(self.tools_enabled) is not bool:
            raise ValueError("simple_agent.tools.enabled must be boolean")
        if self.tools_enabled and not self.tools_config.get("workspace_parent"):
            raise ValueError("enabled simple_agent tools require workspace_parent")
        self.command_config = None
        if "command" in self.tools_config:
            from .command import CommandConfig
            command = CommandConfig.from_mapping(self.tools_config["command"])
            if command.enabled:
                self.command_config = command
        if command_profile is not None:
            from .command import CommandProfile
            if not isinstance(command_profile, CommandProfile):
                raise ValueError("command_profile must be a CommandProfile instance")
            if self.command_config is None:
                raise ValueError("A CommandProfile requires explicit simple_agent.tools.command opt-in")
            if self.command_config.profile is not None:
                raise ValueError("Choose either tools.command.profile or the command_profile argument")
            self.command_config = replace(self.command_config, profile=command_profile)
        self._command_profile = self.command_config.profile if self.command_config else None
        self.tool_limits = ToolLimits(**{"max_records": 512,
            **_mapping(self.tools_config.get("limits"), "simple_agent.tools.limits")})
        self.output_token_parameter = config.get("output_token_parameter", "max_completion_tokens")
        if self.output_token_parameter not in ("max_completion_tokens", "max_tokens"):
            raise ValueError("output_token_parameter must be max_completion_tokens or max_tokens")
        self.tool_choice = config.get("tool_choice", "required")
        if self.tool_choice not in ("required", "auto"):
            raise ValueError("simple_agent.tool_choice must be required or auto")
        self.provider = str(provider or "auto").strip().lower()
        self.api, self.cache_diagnostics = api_options(config, provider=self.provider, model=model, thinking=thinking)
        self.summary_prompt_cache = summary_cache_option(config, api=self.api)
        if self.summary_prompt_cache == "disabled" and model_backend is not None:
            raise ValueError("simple_agent.summary_prompt_cache cannot disable caching on an injected model_backend")
        if self.api != "chat_completions":
            self.base_url = str(base_url or "").strip() or OPENAI_BASE_URL
        elif self.backend == "litellm":
            self.base_url = (str(base_url).strip() or None) if base_url is not None else None
        else:
            self.base_url = str(base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1")
        if self.backend == "litellm" and self.provider == "codex":
            raise ValueError("simple_agent.backend: litellm cannot be combined with provider: codex")
        self.model = str(model or ("gpt-6.1-sol" if self.provider == "codex" else "qwen3-vl-plus"))
        self.codex_bin = codex_bin or os.getenv("AGENTARK_CODEX_BIN") or None
        self.temperature = None if temperature is None else float(temperature)
        self.timeout_s = None if timeout_s is None else float(timeout_s)
        self.max_retries = int(max_retries)
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive or null")
        if self.max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        if self.backend == "litellm" and thinking is not None:
            raise ValueError("LiteLLM backend uses reasoning_effort; thinking must be null")
        self.thinking_type = APIAgent._normalize_thinking_type(thinking)
        if self.provider == "codex":
            from ..codex_agent import normalize_codex_reasoning_effort
            self.reasoning_effort = normalize_codex_reasoning_effort(reasoning_effort)
        else:
            self.reasoning_effort = APIAgent._normalize_reasoning_effort(reasoning_effort)
        if self.provider == "codex" and self.reasoning_effort is None:
            self.reasoning_effort = "medium"
        self.max_completion_tokens = APIAgent._normalize_max_completion_tokens(max_completion_tokens)
        if self.thinking_type == "disabled" and self.reasoning_effort is not None:
            raise ValueError("thinking.type=disabled conflicts with reasoning_effort")
        parameter_source = object.__new__(APIAgent)
        parameter_source.client = SimpleNamespace(provider=self.provider, base_url_host=(urlparse(self.base_url).hostname or "").lower())
        parameter_source.thinking_type = self.thinking_type
        parameter_source.reasoning_effort = self.reasoning_effort
        if self.backend == "litellm" or self.api != "chat_completions":
            self.extra_body, self._request_reasoning_effort = {}, self.reasoning_effort
        elif self.provider == "codex":
            if self.thinking_type is not None:
                raise ValueError("Codex backend uses reasoning_effort instead of thinking")
            self.extra_body, self._request_reasoning_effort = {}, None
        else:
            self.extra_body, self._request_reasoning_effort = parameter_source._request_parameters()
        if self.api != "chat_completions":
            self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        elif self.backend == "litellm":
            self._api_key = api_key
        else:
            self._api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if model_backend is not None and not callable(getattr(model_backend, "complete", None)):
            raise TypeError("model_backend must expose async complete")
        if tool_setup is not None and not callable(tool_setup):
            raise TypeError("tool_setup must be a trusted callable")
        self._tool_setup = tool_setup
        self._backend = model_backend if model_backend is not None else self._new_backend()
        self._owns_backend = model_backend is None
        self._loop: Optional[_LoopOwner] = None
        self._lock = threading.RLock()
        self._closed = False
        self._run_id = uuid.uuid4().hex
        self._case_id = uuid.uuid4().hex
        self._states: dict[Any, _AgentState] = {}
        self._choices: tuple[AlternateSubmission, ...] = ()
        self._application_root: Path | None = None
        self._application_env: dict[str, str] = {}
        self._review_only = False
        self._transition_tools_enabled = False
        self._realtime_transitions = False
        self._pending_transitions: dict[int, _TransitionRecord] = {}
        self._terminal_transitions: dict[int, _TransitionRecord] = {}
        self.last_trace_by_agent: dict = {}

    @property
    def _native_submission(self) -> bool:
        return self.tools_enabled or self._tool_setup is not None or bool(self._choices) or self.command_config is not None

    @property
    def command_workspace_parent(self) -> Path | None:
        """Parent for private, automatically cleaned command or application directories."""
        return self._command_profile.workspace_parent if self._command_profile else None

    @property
    def command_python_executable(self) -> Path | None:
        """Explicit operator selection for commands, independent of the model runtime."""
        return self._command_profile.python_executable if self._command_profile else None

    @property
    def _command_root(self) -> Path | None:
        return self._application_root or (self._command_profile.workspace if self._command_profile else None)

    @property
    def _application_bases(self) -> tuple[str, ...]:
        return tuple(name for name in self._application_env if name.startswith("AGENTARK_PYTHON_"))

    def _state(self, agent_idx: Any) -> _AgentState:
        if agent_idx in self._states:
            return self._states[agent_idx]
        if self._closed or self._review_only:
            raise RuntimeError("SimpleAgent is closed to new decisions")
        if self._command_root is not None and self._states:
            raise AgentReuseError("An application workspace belongs to a single agent")
        with ExitStack() as resources:
            directory = workspace = registry = commands = command_scope = None
            limits = self.tool_limits
            if self.command_config is not None and self.timeout_s is not None:
                limits = replace(limits, timeout_seconds=min(limits.timeout_seconds, self.timeout_s))
            if self.tools_enabled:
                parent = Path(self.tools_config["workspace_parent"])
                parent.mkdir(parents=True, exist_ok=True)
                directory = TemporaryDirectory(prefix="agentark-simple-case-", dir=parent)
                resources.callback(directory.cleanup)
                workspace = FileWorkspace(directory.name, limits=limits,
                                          transition_tools=self._transition_tools_enabled,
                                          realtime_transitions=self._realtime_transitions)
                registry = workspace
            elif self._native_submission:
                registry = ToolRegistry(limits=limits)
            if registry is not None:
                register_submission(registry, self._choices)
            if self.command_config is not None:
                from .command import CommandWorkspace
                # Keep file-tool records and the writable command directory separate.
                root = self._command_root
                if root is None:
                    root = Path(resources.enter_context(TemporaryDirectory(
                        prefix="simple-command-", dir=self.command_workspace_parent)))
                command_scope = resources.enter_context(ExitStack())
                command = self.command_config
                if command.profile is not None and self._application_env:
                    # Collision checks precede binding the application workspace.
                    env = {**command.profile.env, **self._application_env}
                    command = replace(command, profile=replace(command.profile, env=env))
                commands = command_scope.enter_context(CommandWorkspace(
                    root, command, env=self._application_env if command.profile is None else None))
                commands.register(registry, application_bases=self._application_bases)
            if self._tool_setup is not None:
                self._tool_setup(registry)
            backend = self._backend
            if self._owns_backend and self.api == "responses_websocket":
                # The owner-level HTTP backend remains stateless for review.
                # One action connection belongs to exactly one case and seat.
                backend = ResponsesModel(self, websocket=True)
                resources.callback(lambda: self._loop.run(backend.close()) if self._loop is not None else None)
            traced = _TracedModel(backend, native_submission=registry is not None, config=self.context_config,
                                  tool_choice=self.tool_choice, choices=self._choices,
                                  cache_diagnostics=self.cache_diagnostics)
            self._states[agent_idx] = _AgentState(
                SimpleRuntime(traced, self.context_config, tools=registry), traced, workspace, directory,
                commands=commands, command_scope=command_scope, resources=resources.pop_all())
        return self._states[agent_idx]

    def _image(self, url: str) -> ImagePart:
        match = re.fullmatch(r"data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\r\n]+)", url)
        if not match:
            raise ValueError("SimpleAgent accepts only inline observation image data URLs")
        encoded = match.group(2)
        if len(encoded) > ((self.context_config.max_archive_image_bytes + 2) // 3) * 4 + 1024:
            raise ValueError("observation image exceeds archive byte bound")
        try:
            data = base64.b64decode(encoded.replace("\r", "").replace("\n", ""), validate=True)
        except ValueError:
            raise ValueError("invalid inline observation image") from None
        return ImagePart(data, mime_type=match.group(1))

    def _messages(self, obs_dict: Any) -> tuple[Message, ...]:
        if not isinstance(obs_dict, dict) or not isinstance(obs_dict.get("messages"), list) or not obs_dict["messages"]:
            raise ValueError("SimpleAgent requires nonempty env delta messages; no raw observation fallback")
        if obs_dict.get("message_mode", obs_dict.get("messages_return_mode", "delta")) != "delta":
            raise ValueError("SimpleAgent received non-delta messages")
        result = []
        for value in obs_dict["messages"]:
            if not isinstance(value, dict) or value.get("tool_calls") or value.get("tool_call_id"):
                raise ValueError("environment messages cannot supply host tool interactions")
            role = value.get("role")
            if role not in ("system", "developer", "user", "assistant"):
                raise ValueError("unsupported environment message role")
            content = value.get("content", "")
            parts = []
            if isinstance(content, str):
                parts.append(TextPart(content))
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise ValueError("invalid observation message part")
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(TextPart(part["text"]))
                    elif part.get("type") == "image_url":
                        image_url = part.get("image_url")
                        url = image_url.get("url") if isinstance(image_url, dict) else image_url
                        parts.append(self._image(url if isinstance(url, str) else ""))
                    elif part.get("type") == "image" and isinstance(part.get("image_base64"), str):
                        parts.append(self._image("data:" + str(part.get("mime_type", "image/png")) + ";base64," + part["image_base64"]))
                    else:
                        raise ValueError("unsupported observation message part")
            else:
                raise ValueError("observation message content must be text or parts")
            result.append(Message(role, tuple(parts) or (TextPart(""),)))
        return tuple(result)

    def _native_pin(self, message: Message) -> Message:
        return adapt_native_environment_pin(message, application_tools=self.command_config is not None or len(self._choices) > 1)

    def _native_instructions(self) -> str:
        instructions = native_choice_instructions(self._choices)
        if self._command_profile is not None:
            return instructions + (
                "\n\nUse exec_command for workspace commands, write_stdin to send input or poll, "
                "cancel_command to stop a command, and view_workspace_image for images. "
                "Finish host calls before the final selection. "
                + self._command_profile.instructions(application_bases=self._application_bases)
            )
        if self.command_config is not None:
            instructions += (
                "\n\nUse the declared exec_command host tool in the private workspace to write and test "
                "programs. Use write_stdin to poll a running command, cancel_command to stop it, and "
                "view_workspace_image for workspace images. Finish host calls before making a final "
                "selection. Work only with your own files and supplied observations. Never inspect other "
                "directories, task source, hidden state, credentials, processes or network resources. "
                "These restrictions apply to your programs too. "
            )
            if self._application_env:
                instructions += (
                    "Use only the explicitly approved Python variables for interpreter selection. "
                    "Install packages only from the local wheelhouse into your own workspace venv."
                )
            else:
                instructions += "Use installed dependencies only. Do not inspect environment variables."
        return instructions

    def _prepare(self, agent_idx: Any, obs_dict: Any, *, preview: bool = False) -> tuple[_AgentState, AgentRequest, tuple[Message, ...], int, tuple[Message, ...]]:
        messages = self._messages(obs_dict)
        if self._closed:
            raise RuntimeError("SimpleAgent is closed")
        if preview and agent_idx not in self._states:
            traced = _TracedModel(self._backend)
            state = _AgentState(SimpleRuntime(traced, self.context_config), traced)
        else:
            state = self._state(agent_idx)
        env_pins = tuple(message for message in messages if message.role in ("system", "developer"))
        dynamic = tuple(message for message in messages if message.role not in ("system", "developer"))
        if not state.initialized:
            if self._native_submission:
                pins = (Message.text("system", self._native_instructions()),) + tuple(
                    Message("developer", (TextPart("Environment task instructions (task rules and available actions):\n"),)
                            + self._native_pin(message).parts)
                    for message in env_pins)
            else:
                pins = env_pins + (Message.text("developer", _INSTRUCTIONS),)
            # MessageContext merges the task and current observation into one
            # text part. Freeze only its documented task prefix, not reset images.
            if dynamic and dynamic[-1].role == "user":
                last = dynamic[-1]
                parts = list(last.parts)
                for index, part in enumerate(parts):
                    if isinstance(part, TextPart) and "Current observation (step_msg):" in part.text:
                        prompt, current = part.text.split("Current observation (step_msg):", 1)
                        if prompt.strip():
                            pins += (Message.text("developer", "Task instructions from the initial environment message:\n" + prompt.strip()),)
                            parts[index] = TextPart("Current observation (step_msg):" + current)
                            dynamic = dynamic[:-1] + (Message("user", tuple(parts)),)
                        break
                else:
                    # A valid MessageContext image-only reset has task text
                    # but no observation label. Keep its current-user text as
                    # the initial prompt; never pin the preceding history or
                    # the images themselves. Later user messages update state.
                    prompt = "\n".join(part.text for part in last.parts if isinstance(part, TextPart)).strip()
                    if prompt:
                        pins += (Message.text("developer", "Initial task text from the environment (later observations update state):\n" + prompt),)
        else:
            if env_pins and env_pins != state.env_pins:
                raise ValueError("environment instructions changed during a live SimpleAgent case")
            pins = state.pins
        # Remove exactly the immediate previous final-answer echo. Never use
        # whole-message overlap/digest deduplication: repeated feedback is real.
        if state.last_final is not None and dynamic and dynamic[0] == Message.text("assistant", state.last_final):
            dynamic = dynamic[1:]
        if not dynamic:
            raise ValueError("delta must contain a new visible observation or result")
        if not state.initialized:
            dynamic = tuple(Message.text("user", c.objective) for c in self._choices if c.objective) + dynamic
        attempt = state.attempt
        for message in dynamic:
            if message.role == "user":
                for part in message.parts:
                    if isinstance(part, TextPart):
                        matches = re.findall(r"Auto-reset started attempt ([1-9][0-9]*)\.", part.text)
                        if matches:
                            attempt = max(attempt, int(matches[-1]))
        identity = AgentInputIdentity(self._run_id, self._case_id, "attempt-" + str(attempt), str(agent_idx), 0, "turn-" + str(state.turn + 1))
        return state, AgentRequest(identity, pins + dynamic, "carry", obs_dict.get("decision_context", "")), dynamic, attempt, messages

    def build_request_messages(self, obs: dict) -> dict:
        """Preview pre-compaction context without accepting or consuming input.

        ``model_requests`` in forward_with_trace records every actual post-
        compaction request, including summaries and host tool continuations.
        """
        with self._lock:
            out = {}
            for agent_idx, obs_dict in (obs or {}).items():
                if isinstance(obs_dict, dict) and obs_dict.get("skip_infer"):
                    out[agent_idx] = None
                    continue
                state, request, dynamic, _, _ = self._prepare(agent_idx, obs_dict, preview=True)
                pins = tuple(message for message in request.messages if message.role in ("system", "developer"))
                # Only the stable leading instructions are already in pins.
                # Preserve any interleaved developer snapshots in working history.
                previous = state.runtime.working_snapshot[len(state.pins):]
                if self.context_config.decision_context_policy == "pinned_v1":
                    pins += request.decision_messages
                out[agent_idx] = chat_messages(pins + previous + dynamic + state.runtime.decision_context_tail(request))
            return out

    def enable_application_choices(self, choices) -> None:
        """Register case-scoped final declarations before any agent has started."""
        with self._lock:
            if self._states or self._closed or self._choices:
                raise AgentReuseError("enable an alternate submission before the first decision")
            declarations = tuple(AlternateSubmission.from_choice(c) for c in choices)
            names = {c.spec.name for c in declarations}
            if not declarations or len(names) != len(declarations) or SUBMISSION_NAME in names:
                raise ValueError("alternate action tools must have distinct names")
            self._choices = declarations

    def enable_alternate_submission(self, submission: AlternateSubmission) -> None:
        """Select an alternate final-action tool for the next live case."""
        self.enable_application_choices((submission,))

    @contextmanager
    def application_workspace(self, root: Path, *, base_executables=()):
        """Bind the caller's case directory only for an explicitly enabled command profile."""
        with self._lock:
            if self.command_config is None:
                raise ValueError("Application workspace requires explicit simple_agent.tools.command opt-in")
            if self._command_profile is not None and self._command_profile.workspace is not None:
                raise ValueError("Application workspace cannot override a fixed command profile workspace")
            if self._states or self._closed or self._application_root is not None or not self._choices:
                raise AgentReuseError("bind an application workspace after registration and before the first decision")
            application_root = Path(root).resolve(strict=True)
            application_env = {}
            if base_executables:
                application_env = {f"AGENTARK_PYTHON_{i}": str(path) for i, path in enumerate(base_executables, 1)}
                application_env["PIP_FIND_LINKS"] = (application_root / "wheelhouse").as_uri()
                if self._command_profile is None:
                    application_env["PIP_REQUIRE_VIRTUALENV"] = "1"
                elif self._command_profile.package_policy == "online":
                    raise ValueError("The offline application wheelhouse cannot use package_policy=online")
                elif any(key.upper() in application_env for key in self._command_profile.env):
                    raise ValueError("Command profile cannot override application environment variables")
            self._application_root = application_root
            self._application_env = application_env
        try:
            yield
        finally:
            with self._lock:
                if self._application_root is not None and self._transition_tools_enabled and self._states:
                    # Feedback still needs the immutable observation records, never the command directory.
                    self._review_only = True
                    self._application_root = None
                    self._application_env = {}
                    for state in self._states.values():
                        state.command_scope.close()
                        state.commands = None
                        state.runtime.tools.cancel_commands = None
                elif self._application_root is not None:
                    self.reset()

    def cancel_commands(self) -> None:
        """End live sessions at attempt boundaries without discarding case files."""
        with self._lock, ExitStack() as cleanup:
            for state in reversed(self._states.values()):
                if state.commands is not None:
                    cleanup.callback(state.commands.cancel_all)

    def enable_transition_tools(self, *, realtime: bool = False) -> None:
        """Enable batch process-frame tools before an on-demand case's first decision."""
        with self._lock:
            if self._states or self._closed:
                raise AgentReuseError("enable transition tools before the first decision")
            self._transition_tools_enabled = self.tools_enabled
            self._realtime_transitions = realtime and self.tools_enabled

    def queue_transition_frames(self, records: Mapping[int, Mapping[str, Any]]) -> None:
        """Stage the latest step's optional clips for the next real decisions."""
        with self._lock:
            self._pending_transitions.clear()
            if self._closed or not self.tools_enabled:
                return
            remaining = FileWorkspace.MAX_SUPPLEMENTAL_BYTES
            # A clip can only follow a decision by this case's existing agent.
            for agent_idx, state in self._states.items():
                record = records.get(agent_idx)
                if state.workspace is None or state.last_identity is None or not isinstance(record, Mapping):
                    continue
                bound = min(remaining, self.tool_limits.max_published_bytes, self.tool_limits.max_record_bytes)
                staged = self._transition_record(state.last_identity, record, bound)
                if staged is not None:
                    transition, size = staged
                    self._pending_transitions[agent_idx] = transition
                    remaining -= size

    def publish_transition_frames(self, records: Mapping[int, Mapping[str, Any]], *, terminal: bool = False) -> None:
        """Archive each window under its producing identity, including the last window."""
        with self._lock:
            self.queue_transition_frames(records)
            for agent_idx, transition in tuple(self._pending_transitions.items()):
                workspace = self._states[agent_idx].workspace
                try:
                    workspace.publish(transition.snapshot, transition.source, supplemental=True, terminal=terminal)
                except (AgentLimitError, AgentReuseError):
                    self._pending_transitions.pop(agent_idx)
                    continue
                if terminal:
                    self._terminal_transitions[agent_idx] = transition
                    self._pending_transitions.pop(agent_idx)

    def _transition_record(self, source: AgentInputIdentity, record: Mapping[str, Any], bound: int) -> tuple[_TransitionRecord, int] | None:
        attempt, step, cameras = record.get("attempt"), record.get("step"), record.get("cameras")
        if (any(type(number) is not int or not 0 < number < 2**63 for number in (attempt, step))
                or not isinstance(cameras, Mapping) or len(cameras) > 1024
                or any(type(camera) is not int or not 0 <= camera < 2**63 for camera in cameras)):
            return None
        files = []
        counts = []
        total = 0
        file_bound = min(1024, self.tool_limits.max_record_files)
        image_bound = min(self.tool_limits.max_record_file_bytes, self.tool_limits.max_image_bytes,
                          self.tool_limits.max_total_image_bytes)
        for camera, frames in sorted(cameras.items()):
            if not isinstance(frames, tuple) or len(files) + len(frames) > file_bound:
                return None
            if not frames:
                continue
            counts.append(f"{camera}={len(frames)}")
            for index, image in enumerate(frames, 1):
                if (not isinstance(image, bytes) or len(image) > image_bound
                        or not image.startswith(b"\x89PNG\r\n\x1a\n")):
                    return None
                total += len(image)
                if total > bound:
                    return None
                files.append((f"camera-{camera:04d}/{index:04d}.png", image))
        if not files:
            return None
        realtime = record.get("kind") == "realtime_window"
        description = f"Action transition frames from attempt {attempt}, step {step}. "
        if realtime:
            try:
                timeline = realtime_timeline_file(cameras, record.get("timeline"), record.get("history_truncated"))
            except ValueError:
                return None
            if (len(files) + 1 > file_bound or len(timeline) > self.tool_limits.max_record_file_bytes
                    or total + len(timeline) > bound):
                return None
            files.append((TIMELINE_FILE, timeline))
            total += len(timeline)
            description = (f"Realtime observation window reported at attempt {attempt}, step {step}. "
                           "Samples can show earlier commands and motion during inference. ")
            if record["history_truncated"]:
                description += "The window contains a limited sample of the elapsed interval. "
        record_id = f"transition-a{attempt:06d}-s{step:06d}"
        snapshot = RecordSnapshot(record_id, tuple(files))
        inspect = (f'Use view_transition with record_id "{record_id}" to sample multiple frames or cameras '
                   "in one contact sheet, or request selected original images. "
                   if self._transition_tools_enabled else
                   f'Use list_files with path "records/{record_id}", then view_image to inspect selected PNGs. ')
        index = Message.text("user", (
            description
            + inspect +
            f"Frame counts by camera ID: {', '.join(counts)}. "
            "Frame names start at 0001.png and follow chronological order within each camera. "
            "Older transition records may expire; list_files shows available paths."
        ))
        return _TransitionRecord(source, snapshot, index), total

    def _publish_transition(self, agent_idx: int, state: _AgentState, request: AgentRequest) -> AgentRequest:
        transition = self._pending_transitions.pop(agent_idx, None)
        if transition is None or state.workspace is None:
            return request
        try:
            state.workspace.publish(transition.snapshot, transition.source, supplemental=True)
        except (AgentLimitError, AgentReuseError):
            return request
        return replace(request, messages=request.messages + (transition.index,))

    def _publish(self, state: _AgentState, identity: AgentInputIdentity, messages: tuple[Message, ...], final: str, action: Optional[str]) -> dict:
        if state.workspace is None:
            return {"kind": "snapshot", "status": "disabled"}
        files, visible = [], []
        image_count = 0
        extensions = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}
        for message in messages:
            if self._native_submission:
                message = self._native_pin(message)
            parts = []
            for part in message.parts:
                if isinstance(part, TextPart):
                    # Pretty JSON is line-readable. Chunk long strings rather
                    # than putting a whole observation on a quota-sized line;
                    # joining chunks reproduces the exact original text.
                    chunk_size = min(1024, max(1, (self.tool_limits.max_text_bytes - 128) // 6))
                    if len(part.text) > chunk_size:
                        parts.append({"type": "text", "text_chunks": [part.text[offset:offset + chunk_size]
                            for offset in range(0, len(part.text), chunk_size)]})
                    else:
                        parts.append({"type": "text", "text": part.text})
                else:
                    name = f"images/{image_count:04d}" + extensions[part.mime_type]
                    image_count += 1
                    files.append((name, part.data))
                    parts.append({"type": "image", "path": name, "mime_type": part.mime_type})
            visible.append({"role": message.role, "content": parts})
        message_record = {"format": "visible-messages-v1", "text_chunks": "concatenate exactly without a separator",
                          "messages": visible}
        files.extend((("messages.json", json.dumps(message_record, ensure_ascii=False, indent=2).encode("utf-8")),
                      ("assistant.txt", final.encode("utf-8")), ("action.txt", (action or "").encode("utf-8"))))
        native_calls = [{"call_index": index, "purpose": call["purpose"], **call["native_assistant"]}
                        for index, call in enumerate(state.model.calls, start=1) if call.get("native_assistant") is not None]
        if native_calls:
            files.append(("native_assistants.json", json.dumps(
                {"format": "native-assistants-v1", "calls": native_calls},
                ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")))
        size = sum(len(data) for _, data in files)
        limits = self.tool_limits
        if (state.published_records >= limits.max_records or state.published_bytes + size > limits.max_published_bytes
            or len(files) > limits.max_record_files or size > limits.max_record_bytes
            or any(len(data) > limits.max_record_file_bytes for _, data in files)):
            raise AgentLimitError("visible record snapshot capacity exhausted")
        record_id = f"turn-{state.turn:06d}"
        snapshot = RecordSnapshot(record_id, tuple(files))
        state.workspace.publish(snapshot, identity)
        state.published_records += 1
        state.published_bytes += size
        return {"kind": "snapshot", "status": "published", "record_id": record_id,
                "digest": snapshot.digest, "file_count": len(files), "bytes": size}

    async def _complete(self, state: _AgentState, request: AgentRequest):
        if self.timeout_s is None:
            return await state.runtime.complete(request)
        return await asyncio.wait_for(state.runtime.complete(request), timeout=self.timeout_s)

    def configuration_summary(self) -> dict:
        """Reproducible bounds and policy, without credentials or local paths."""
        summary = {"context": asdict(self.context_config),
                "tools": {"enabled": self.tools_enabled, "limits": asdict(self.tool_limits)},
                "output_token_parameter": self.output_token_parameter,
                "tool_choice": self.tool_choice,
                "env_message_mode": "delta", "sdk_max_retries": self.max_retries,
                "custom_tools": self._tool_setup is not None, "tools_enabled": self.tools_enabled,
                "native_action_submission": self._native_submission}
        # Keep the historical trace shape when the new policies are inactive.
        context = summary["context"]
        if context.get("decision_context_policy") == "pinned_v1":
            context.pop("decision_context_policy")
        if context.get("context_budget_policy") == "legacy_v1":
            context.pop("context_budget_policy")
        if self.command_config is not None:
            summary["tools"]["command"] = self.command_config.summary()
            if self.provider == "codex":
                from .codex_model import COMMAND_TRANSPORT_VERSION
                summary["codex_command_transport_version"] = COMMAND_TRANSPORT_VERSION
        if self.backend == "litellm":
            summary.update({"backend": "litellm", "litellm": dict(self.litellm_config)})
        if self.api != "chat_completions":
            summary.update(api=self.api, cache_diagnostics=self.cache_diagnostics)
            if self.summary_prompt_cache != "default":
                summary["summary_prompt_cache"] = self.summary_prompt_cache
        elif self.cache_diagnostics:
            summary["cache_diagnostics"] = True
        return summary

    def _trace(self, state: _AgentState, archive_start: int, *, final=None, action=None, error=None, extra_events=()) -> dict:
        events = []
        for entry in state.runtime.history_snapshot[archive_start:]:
            if entry.kind in ("tool_exchange", "summary_completion", "event"):
                event = {"kind": entry.kind, "sequence": entry.sequence, "text": entry.text,
                         "messages": chat_messages(entry.messages), "usage": _usage_dict(entry.usage)}
                if getattr(entry, "compaction_json", None) is not None:
                    event["compaction"] = json.loads(entry.compaction_json)
                native_messages = [{"message_index": index, "scope": message.native_assistant.scope,
                                    "message": message.native_assistant.message}
                                   for index, message in enumerate(entry.messages) if message.native_assistant is not None]
                if native_messages:
                    event["native_assistants"] = native_messages
                events.append(event)
        events.extend(state.model.events)
        events.extend(extra_events)
        usages = state.model.usages
        action_usages = [usage for purpose, usage in usages if purpose == "action"]
        summary_usages = [usage for purpose, usage in usages if purpose == "summary"]
        raw_final = state.model.calls[-1].get("completion", final) if state.model.events else final
        trace = {"assistant_raw": raw_final, "action_extracted": action,
            "usage": _total_usage([usage for _, usage in usages]),
            "model_requests": state.model.calls, "agent_events": events,
            "agent_usage": {"action_calls": sum(call["purpose"] == "action" for call in state.model.calls),
                            "summary_calls": sum(call["purpose"] == "summary" for call in state.model.calls),
                            "action": _total_usage(action_usages), "summary": _total_usage(summary_usages)},
            "simple_agent": {**self.configuration_summary(), "turn": state.turn, "attempt": state.attempt}}
        if self.cache_diagnostics:
            trace["agent_usage"]["cache"] = cache_totals(state.model.calls)
        if error is not None:
            trace["error_type"] = type(error).__name__
        return trace

    @contextmanager
    def _decision_scope(self):
        with self._lock:
            try:
                yield
            except BaseException:
                if self.command_config is not None:
                    self.cancel_commands()
                raise

    def forward_with_trace(self, obs: dict) -> tuple[dict, dict]:
        with self._decision_scope():
            if self._review_only:
                raise AgentReuseError("Reset after application workspace cleanup before another decision")
            if self._command_root is not None and sum(
                not (isinstance(value, dict) and value.get("skip_infer")) for value in (obs or {}).values()
            ) > 1:
                raise AgentReuseError("An application workspace belongs to a single agent")
            responses, traces = {}, {}
            self.last_trace_by_agent = traces
            for agent_idx, obs_dict in (obs or {}).items():
                if isinstance(obs_dict, dict) and obs_dict.get("skip_infer"):
                    responses[agent_idx] = {"action": None, "assistant": None}
                    traces[agent_idx] = {"skipped": True, "assistant_raw": None, "action_extracted": None}
                    continue
                state, request, _, attempt, original_messages = self._prepare(agent_idx, obs_dict)
                request = self._publish_transition(agent_idx, state, request)
                if self._loop is None:
                    self._loop = _LoopOwner(cancel_pending_on_close=self.backend == "litellm")
                archive_start = len(state.runtime.history_snapshot)
                # Request traces belong to this decision, not to an additional
                # unbounded copy of every previous full model context.
                state.model.calls = []
                state.model.usages = []
                state.model.events = []
                # Commit the accepted input's identity even if model work fails:
                # the runtime forbids retrying an already attempted action input.
                state.turn += 1
                state.attempt = attempt
                state.pins = tuple(message for message in request.messages if message.role in ("system", "developer"))
                if not state.initialized:
                    state.env_pins = tuple(message for message in original_messages if message.role in ("system", "developer"))
                state.initialized = True
                try:
                    result = self._loop.run(self._complete(state, request))
                except Exception as exc:
                    traces[agent_idx] = self._trace(state, archive_start, error=exc)
                    raise
                selection_event = next((e for e in reversed(state.model.events) if "selection" in e), None)
                action = (selection_event["translated_action"] if selection_event is not None
                          else APIAgent._extract_action(result.text))
                state.last_final = result.text
                try:
                    provider_final = state.model.calls[-1].get("completion", result.text) if state.model.events else result.text
                    snapshot_event = self._publish(state, request.identity, original_messages, provider_final, action)
                except AgentLimitError as exc:
                    traces[agent_idx] = self._trace(state, archive_start, final=result.text, error=exc,
                        extra_events=({"kind": "snapshot", "status": "capacity_exhausted", "turn": state.turn},))
                    raise
                state.last_identity = request.identity
                traces[agent_idx] = self._trace(state, archive_start, final=result.text, action=action, extra_events=(snapshot_event,))
                responses[agent_idx] = {"action": action, "assistant": result.text}
                if selection_event is not None:
                    responses[agent_idx]["action_selection"] = selection_event["selection"]
                    if action is None:
                        responses[agent_idx]["assistant"] = provider_final
            return responses, traces

    def forward_with_details(self, obs: dict) -> dict:
        return self.forward_with_trace(obs)[0]

    def forward(self, obs: dict) -> dict:
        return {agent_idx: value["action"] for agent_idx, value in self.forward_with_details(obs).items()}

    def collect_transition_feedback(self, final_obs: dict, *, agent_idx: int) -> dict:
        """Optional read-only playtest reflection, with no environment action tools."""
        from ...interaction.serialization import serialize_images
        from ..codex_agent import CodexAgent

        with self._lock:
            state = self._states.get(agent_idx)
            if (not self._transition_tools_enabled or state is None or state.workspace is None
                    or state.last_identity is None or self._loop is None):
                return {"status": "error", "error_type": "TransitionFeedbackUnavailable",
                        "error": "an experienced on-demand player with read-only tools is required"}
            if final_obs.get("messages"):
                _, _, terminal, _, _ = self._prepare(agent_idx, final_obs, preview=True)
            else:
                # A terminal script error may deliberately suppress another decision.
                # Its public step message and fresh camera views still support review.
                step_message = final_obs.get("step_msg")
                parts = (TextPart(step_message if isinstance(step_message, str) else "The rollout ended."),)
                terminal = (Message("user", parts + tuple(
                    self._image(image["url"]) for image in serialize_images(final_obs.get("vis")))),)
            transition = self._terminal_transitions.get(agent_idx)
            review_frames = ("You may use them here, including the last realtime observation window when indexed. "
                             if self._realtime_transitions else
                             "You may use them here, including the final action's process frames when indexed. ")
            instructions = Message.text("system", (
                CodexAgent._PLAYER_FEEDBACK_PROMPT + "\n\n"
                "The declared read-only tools provide access solely to your own public interaction images. "
                + review_frames +
                "There is no action or reset tool. Read the motion if it helps explain the result, "
                "and distinguish observed evidence from any inference."
            ))
            recent = state.runtime.review_snapshot
            ending = terminal
            if transition is not None:
                ending += (transition.index,)
            ending += (instructions,)
            last_view = next((message for message in reversed(recent) if message.role == "user"
                              and any(isinstance(part, ImagePart) for part in message.parts)), None)
            concise = state.pins + ((last_view,) if last_view else ()) + (
                Message.text("assistant", state.last_final or ""),) + ending
            workspace = state.workspace
            allowed = tuple(spec for spec in workspace.specs
                            if spec.name in ("list_files", "view_image", "view_transition"))
            session = workspace.begin(AgentRequest(state.last_identity, ending, "carry"))

            async def review():
                context = recent + ending
                reads, usages, exchange = [], [], ()
                names = {spec.name for spec in allowed}
                rounds = min(4, self.tool_limits.max_model_rounds)
                for index in range(rounds):
                    if not state.runtime._fits(context):
                        context = concise + exchange
                    if not state.runtime._fits(context):
                        return {"status": "context_limit", "report": None, "record_reads": reads}
                    tools = allowed if index + 1 < rounds else ()
                    purpose = "action" if tools else "summary"
                    completion = await self._backend.complete(ModelRequest(
                        context, purpose=purpose, tools=tools, max_output_tokens=4096))
                    usages.append(completion.usage)
                    if not completion.tool_calls:
                        report, error = CodexAgent._parse_player_feedback(completion.text)
                        result = {"status": "ok" if report is not None else "unparsed", "report": report,
                                  "assistant_raw": completion.text, "usage": _total_usage(usages),
                                  "method": "simple_read_only_transition_feedback", "record_reads": reads,
                                  "terminal_record_id": transition.snapshot.record_id if transition else None}
                        if error:
                            result["parse_error"] = error
                        return result
                    if not tools or any(call.name not in names for call in completion.tool_calls):
                        raise ModelResponseError("feedback requested an unavailable read-only tool")
                    reply = (Message("assistant", (TextPart(completion.text),), completion.tool_calls,
                                     native_assistant=completion.native_assistant),)
                    for call in completion.tool_calls:
                        result = workspace.execute(call, session)
                        reads.append({"name": call.name, "success": result.success,
                                      "images": [sha256(part.data).hexdigest() for part in result.parts
                                                 if isinstance(part, ImagePart)]})
                        reply += (Message("tool", result.parts, tool_call_id=call.call_id),)
                    exchange += reply
                    context += reply
                raise ModelResponseError("transition feedback did not finish")

            try:
                return self._loop.run(asyncio.wait_for(review(), timeout=min(300, self.timeout_s or 300)))
            finally:
                session.close()

    def reset(self, obs: Any = None) -> None:
        """Start a fresh case; no observation is consumed until forward()."""
        with self._lock, ExitStack() as cleanup:
            if self._closed:
                # Serial evaluation closes each case but reuses its agent
                # factory object. Explicit reset starts a new owned client/loop.
                self._closed = False
                if self._owns_backend:
                    self._backend = self._new_backend()
            # Unwind every state even when one injected backend cannot cancel.
            # Runtime cancellation precedes release of that state's resources.
            for state in reversed(self._states.values()):
                cleanup.callback(state.resources.close)
                cleanup.callback(state.runtime.close)
            self._states.clear()
            self._choices = ()
            self._application_root = None
            self._application_env = {}
            self._review_only = False
            self._transition_tools_enabled = False
            self._realtime_transitions = False
            self._pending_transitions.clear()
            self._terminal_transitions.clear()
            self._case_id = uuid.uuid4().hex
            self.last_trace_by_agent = {}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                with ExitStack() as cleanup:
                    if self._loop is not None:
                        cleanup.callback(self._loop.close)
                        if self._owns_backend:
                            cleanup.callback(lambda: self._loop.run(self._backend.close()))
                    self.reset()
            finally:
                self._loop = None
                self._closed = True

    def _new_backend(self):
        if self.api != "chat_completions":
            return ResponsesModel(self)
        if self.backend == "litellm":
            from .litellm_model import LiteLLMModel
            return LiteLLMModel(self)
        if self.provider == "codex":
            from .codex_model import CodexModel
            return CodexModel(model=self.model, reasoning_effort=self.reasoning_effort or "medium",
                              timeout_s=self.timeout_s, codex_bin=self.codex_bin,
                              command_tools=self.command_config is not None)
        return _OpenAIModel(self)
