"""Codex SDK backed AgentArk evaluation agent.

The Codex SDK is not an OpenAI-compatible HTTP endpoint. This agent adapts the
OpenAI-style message payloads produced by AgentArk into Codex text and image
inputs and runs them through local Codex SDK threads.
By default, one Codex thread is kept per AgentArk agent for the duration of an
evaluation case; use thread_mode="per_turn" for stateless, fresh-thread calls.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import queue
import re
import secrets
import sys
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .api_agent import APIAgent
from .base_agent import BaseAgent
from ..interaction.application import ApplicationChoice, decode_application_choice, selected_func


def normalize_codex_reasoning_effort(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    normalized = str(value).strip().lower()
    allowed = {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
    if normalized not in allowed:
        raise ValueError(
            "Codex reasoning_effort must be one of: "
            "none, minimal, low, medium, high, xhigh, max, ultra"
        )
    return normalized


@dataclass
class CodexAgentConfig:
    model: str = "gpt-6.1-sol"
    sandbox: str = "read_only"
    timeout_s: Optional[float] = 600.0
    reasoning_effort: Optional[str] = "medium"
    codex_bin: Optional[str] = None
    cwd: Optional[str] = None
    thread_mode: str = "per_agent"
    context_mode: str = "default"
    lean_disabled_mcp_servers: Tuple[str, ...] = ("node_repl", "unityMCP")
    black_box_playtest: bool = False
    isolated_cwd: bool = False
    action_transport: str = "native"
    model_provider: Optional[str] = None
    interaction_mode: str = "continuous"
    windows_sandbox: Optional[str] = None


@dataclass
class CodexRenderedPrompt:
    prompt: str
    image_urls: List[str]


@dataclass
class CodexRunOutput:
    text: str
    usage: Any = None
    commands: tuple[dict, ...] = ()
    status: str = "completed"
    thread: Any = field(default=None, repr=False, compare=False)
    native_selection: Any = None
    native_audit: Optional[dict] = None
    native_error: Optional[str] = None


class CodexAgent(BaseAgent):
    """Run AgentArk actions through the local Codex Python SDK."""

    PYTHON_WORKSPACE_TRANSPORT_VERSION = 3
    NATIVE_ACTION_TRANSPORT_VERSION = 1
    CONTINUOUS_ACTION_TRANSPORT_VERSION = 2
    _CONTINUOUS_NO_ACTION_LIMIT = 2
    _CONTINUOUS_TERMINAL_GRACE_S = 15.0
    _NATIVE_CORRECTION = (
        "The previous decision was rejected. No environment action was dispatched. "
        "Resubmit the intended action exactly once using a registered native action tool, "
        "with its declared arguments. Do not repeat any shell work or other tool calls. "
        "End the turn after receiving the provisional acknowledgement."
    )
    _PLAYER_FLAGS = ("agents.enabled", "features.multi_agent", "features.multi_agent_v2")
    _APPLICATION_CORRECTION = (
        "Your previous application selection was rejected before submission. No environment action "
        "was dispatched. Use this one correction to resubmit the same intended choice, using its "
        "declared name and arguments. Do not repeat any work, execute commands or use tools. "
        'Reply only with <agentark>{"name":"CHOICE_NAME","arguments":{...}}</agentark> '
        "using valid JSON, with no other text or control characters."
    )
    _MIXED_CORRECTION = (
        "Your previous reply contained mixed action tags and was rejected before submission. No environment "
        "action was dispatched. Resubmit exactly one action using the action format declared for this "
        "decision. Do not repeat any work, execute commands or use tools. Reply with only the complete "
        "action block, with no other text, examples or control characters."
    )
    _ACTION_MARKER = re.compile(r"<\s*(/?)\s*(agentark|tool_call|params|code)\b", re.I)
    _ACTION_BLOCK = re.compile(r"<(agentark|tool_call|params|code)>(.*?)</\1>", re.I | re.S)

    # Frozen parsed bodies of the English, brief-rationale and Chinese Func
    # wrappers. Never rewrite task-specific instructions or user observations.
    _FUNC_WRAPPERS = {
        "8dfb42953800b03c380dc1c66b9aa78f222c186cd7784714ed986751e2770c9d": "\nOutput Format:",
        "fa1ba3f05659c76c998c00639255df58701dbd9cfc708f6bb1903ff0ff8491fe": "\nOutput Format:",
        "f3ba12b65eae2cc31131e4865039da4ed2ed2b98b83219ae6f327f54ab689159": "\n输出格式：",
    }
    _WORKSPACE_TRANSPORT = (
        "Use the workspace shell to write and test Python programs. Finish each decision with one short "
        'JSON submission block. Use <tool_call>{"name":"FUNC_NAME","arguments":{...}}</tool_call> '
        'for an ordinary Unity Func or <agentark>{"name":"CHOICE_NAME","arguments":{...}}</agentark> '
        "for an application choice. Omit reasoning, scripts and commentary."
    )
    _LEAN_DISABLED_FEATURES = (
        "apps",
        "browser_use",
        "computer_use",
        "goals",
        "image_generation",
        "in_app_browser",
        "multi_agent",
        "plugins",
        "shell_tool",
        "skill_mcp_dependency_install",
        "tool_suggest",
        "unified_exec",
    )
    _DEFAULT_LEAN_DISABLED_MCP_SERVERS = ("node_repl", "unityMCP")

    _PLAYER_FEEDBACK_PROMPT = """
The environment rollout is now over. Do not output another action.

Act as a black-box playtest participant reporting only problems that were
directly observable while playing from the task prompt, image observations,
visible/history messages, and action responses. Do not inspect files, source
code, prefabs, configs, hidden state, oracle trajectories, or validation
artifacts, and do not use shell or other tools to obtain task internals.

Not completing the task is not itself a defect. Do not report difficulty,
player mistakes, the need to explore, or the absence of an immediately obvious
solution as task problems. Report a candidate defect only when the play
experience provides concrete evidence such as a prompt/observation
contradiction, missing or misleading visual information, an apparently ignored
or incorrectly applied valid action, broken interaction feedback, impossible
to read state, or an inconsistent visible state transition.

Some tasks intentionally reveal information through interaction, later steps,
or later attempts. Initial uncertainty or incomplete information can therefore
be the intended exploration/learning loop rather than a defect. Judge this from
the player-visible prompt, progression, attempt transitions, and history across
all attempts you actually experienced. Treat it as a defect only when visible
evidence shows that promised/necessary information never becomes discoverable,
or the observed reveal behavior contradicts the player-facing contract.

Return exactly one <player_feedback>...</player_feedback> block containing
valid JSON with this shape:
{
  "summary": "short overall play-experience summary",
  "information_reveal_assessment": {
    "classification": "complete_initially",
    "evidence": "why the information flow appears complete, intentionally exploratory, defective, or still unclear",
    "attempts_considered": [1]
  },
  "task_defects": [
    {
      "category": "action_execution",
      "severity": "major",
      "confidence": "high",
      "attempt": 1,
      "first_observed_turn": 0,
      "action": "exact action payload or concise action issued on that turn",
      "evidence": "what was directly observed before/after which action",
      "expected": "what the prompt or visible affordance led the player to expect",
      "observed": "what visibly happened instead"
    }
  ],
  "non_defect_observations": ["difficulty, exploration, or player-error notes kept separate"],
  "uncertainties": ["anything that needs another black-box run before calling it a defect"]
}
Allowed category values are: description_observation_conflict,
visual_observability, action_execution, interaction_feedback,
visible_state_transition, and other. Allowed severity values are: blocking,
major, and minor. Allowed confidence values are: high, medium, and low.
Allowed information_reveal_assessment.classification values are:
complete_initially, intentional_exploration,
suspected_missing_information_defect, and unclear. When classification is
intentional_exploration, keep it in non_defect_observations. When it is
suspected_missing_information_defect, include a task_defects entry with concrete
player-visible evidence. When it is unclear, use uncertainties rather than
asserting a defect.
Use an empty task_defects list when no concrete task problem was observed.
""".strip()

    def __init__(
        self,
        name: str = "CodexAgent",
        model: str = "gpt-6.1-sol",
        sandbox: str = "read_only",
        timeout_s: Optional[float] = 600.0,
        reasoning_effort: Optional[str] = "medium",
        codex_bin: Optional[str] = None,
        cwd: Optional[str] = None,
        thread_mode: str = "per_agent",
        context_mode: str = "default",
        lean_disabled_mcp_servers: Optional[Sequence[str]] = None,
        black_box_playtest: bool = False,
        isolated_cwd: bool = False,
        action_transport: str = "native",
        model_provider: Optional[str] = None,
        interaction_mode: str | None = None,
        windows_sandbox: str | None = None,
    ) -> None:
        super().__init__(name)
        normalized_context_mode = (context_mode or "default").strip().lower() or "default"
        if normalized_context_mode not in ("default", "lean"):
            raise ValueError("CodexAgent context_mode must be 'default' or 'lean'")
        effective_isolated_cwd = bool(isolated_cwd or normalized_context_mode == "lean")
        if cwd and effective_isolated_cwd:
            raise ValueError(
                "CodexAgent explicit cwd cannot be combined with isolated_cwd or lean context"
            )
        disabled_mcp_servers = self._normalize_disabled_mcp_servers(
            lean_disabled_mcp_servers
        )
        if action_transport not in ("legacy", "native"):
            raise ValueError("CodexAgent action_transport must be 'legacy' or 'native'")
        normalized_thread_mode = (thread_mode or "per_agent").strip().lower() or "per_agent"
        if normalized_thread_mode not in ("per_turn", "per_agent"):
            raise ValueError("CodexAgent thread_mode must be 'per_turn' or 'per_agent'")
        if interaction_mode is None:
            interaction_mode = ("continuous" if action_transport == "native" and normalized_thread_mode == "per_agent"
                                else "single_step")
        if interaction_mode not in ("continuous", "single_step"):
            raise ValueError("CodexAgent interaction_mode must be 'continuous' or 'single_step'")
        if interaction_mode == "continuous" and (action_transport != "native" or normalized_thread_mode != "per_agent"):
            raise ValueError("Continuous Codex interaction requires native transport and thread_mode=per_agent")
        if model_provider is not None and (not isinstance(model_provider, str) or not model_provider.strip()):
            raise ValueError("CodexAgent model_provider must be a nonempty provider ID")
        if windows_sandbox is not None:
            if os.name != "nt" or windows_sandbox not in ("mxc", "elevated", "unelevated"):
                raise ValueError("CodexAgent windows_sandbox requires Windows and mxc, elevated or unelevated")
        self.config = CodexAgentConfig(
            model=model,
            sandbox=sandbox,
            timeout_s=timeout_s,
            reasoning_effort=self._normalize_reasoning_effort(reasoning_effort),
            codex_bin=(codex_bin or None),
            cwd=(cwd or None),
            thread_mode=normalized_thread_mode,
            context_mode=normalized_context_mode,
            lean_disabled_mcp_servers=disabled_mcp_servers,
            black_box_playtest=bool(black_box_playtest),
            isolated_cwd=effective_isolated_cwd,
            action_transport=action_transport,
            model_provider=model_provider,
            interaction_mode=interaction_mode,
            windows_sandbox=windows_sandbox,
        )
        self._codex_cm: Any = None
        self._codex: Any = None
        self._sandbox_cls: Any = None
        self._approval_mode_cls: Any = None
        self._text_input_cls: Any = None
        self._image_input_cls: Any = None
        self._threads: Dict[int, Any] = {}
        self._turn_index = 0
        self._isolated_cwd_cm: Optional[TemporaryDirectory[str]] = None
        self._application_root: Path | None = None
        self._application_pythons: tuple[str, ...] = ()
        self._verified_player_flags: dict | None = None
        self._configured_mcp_servers: frozenset[str] | None = None
        self._choices: tuple[ApplicationChoice, ...] = ()
        self._native_unusable = False
        self._native_worker: Optional[threading.Thread] = None
        self._native_lifecycle_lock = threading.Lock()
        # The evaluator owns env.step. While that owner settles a decision,
        # the SDK reader is waiting for the result of the native tool call.
        self._continuous_enabled = False
        self._continuous_session: Any = None
        self._continuous_agent_idx: int | None = None
        self._continuous_observation_id: int | None = None
        self._continuous_observation_ids: set[int] = set()
        self._continuous_pending_call_id: str | None = None
        self._continuous_terminal_delivered = False
        self.last_trace_by_agent: dict = {}

    def reset(self, obs: Any = None) -> None:
        if self.config.action_transport == "native":
            self.close()
            if self._native_worker is not None and self._native_worker.is_alive():
                self._native_worker.join(timeout=2)
                if self._native_worker.is_alive():
                    raise RuntimeError("Cannot reset while a timed-out native Codex turn is still running")
            self._native_worker = None
            self._native_unusable = False
        self._threads.clear()
        self._choices = ()
        self.last_trace_by_agent = {}
        self._continuous_enabled = False
        self._continuous_agent_idx = None
        self._continuous_observation_id = None
        self._continuous_observation_ids.clear()
        self._continuous_pending_call_id = None
        self._continuous_terminal_delivered = False

    def enable_continuous_interaction(self) -> None:
        """Bind the native tool protocol to an evaluator that returns each env step.

        Standalone forward() callers retain the v1 selection-only interface; an
        owner must provide the next observation (or finish/abort) in v2.
        """
        if self.config.action_transport != "native" or self.config.interaction_mode != "continuous":
            raise ValueError("Continuous interaction requires native Codex transport and interaction_mode=continuous")
        if self.config.thread_mode != "per_agent":
            raise ValueError("Continuous interaction requires thread_mode=per_agent")
        if self._codex_cm is not None or self._threads or self._continuous_enabled:
            raise RuntimeError("Enable continuous interaction once before the first decision")
        self._continuous_enabled = True
        self._continuous_observation_id = self._new_continuous_observation_id()

    def _new_continuous_observation_id(self) -> int:
        # Integers fit the exact IEEE-754 range of the server's JSON clients.
        # A random ID prevents parallel calls from predicting the next observation.
        while True:
            value = secrets.randbits(52)
            if value not in self._continuous_observation_ids:
                self._continuous_observation_ids.add(value)
                return value

    def enable_application_choices(self, choices: Sequence[ApplicationChoice]) -> None:
        """Register final selections for this case. Execution belongs to the caller."""
        if self._threads or self._choices:
            raise RuntimeError("Register application choices before the first decision")
        if not choices or len({choice.spec.name for choice in choices}) != len(choices):
            raise ValueError("Expected distinct application choices")
        self._choices = tuple(choices)

    @contextmanager
    def application_workspace(self, root: Path, *, base_executables: Sequence[str] = ()):
        """Use one evaluator-provided, disposable directory for an explicit shell case."""
        if (self.config.context_mode != "default" or self.config.thread_mode != "per_agent"
                or self.config.sandbox.strip().lower().replace("-", "_") != "workspace_write"
                or self.config.black_box_playtest or self.config.cwd or self.config.isolated_cwd):
            raise ValueError("Application workspace requires sandbox=workspace_write, codex_context_mode=default, "
                             "thread_mode=per_agent, no explicit cwd and no player_feedback")
        if self._application_root is not None or self._threads or not self._choices:
            raise RuntimeError("Open an application workspace after registration and before the first decision")
        if self._codex_cm is not None:
            self.close()
        self._application_root = root.resolve(strict=True)
        self._application_pythons = tuple(base_executables)
        try:
            yield
        finally:
            try:
                self.close()
            finally:
                self._application_root = None
                self._application_pythons = ()
                self._choices = ()

    @classmethod
    def _workspace_pin(cls, message: dict) -> dict:
        if message.get("role") not in ("system", "developer"):
            return message
        content = message.get("content")
        if isinstance(content, list):
            if len(content) != 1 or not isinstance(content[0], dict) or content[0].get("type") != "text":
                return message
            content = content[0].get("text")
        if not isinstance(content, str):
            return message
        text = content.replace("\r\n", "\n")
        heading = cls._FUNC_WRAPPERS.get(hashlib.sha256(text.encode("utf-8")).hexdigest())
        if heading is None:
            return message
        return {**message, "content": text.partition(heading)[0] + "\n" + cls._WORKSPACE_TRANSPORT + "\n"
                "Follow the task's advertised Func names and argument types. Use JSON numbers and booleans."}

    def _action_messages(self, obs_dict: dict, agent_idx: int) -> List[dict]:
        messages = APIAgent._obs_to_messages(self, obs_dict)
        if self.config.action_transport == "native":
            return self._native_action_messages(messages, obs_dict, agent_idx)
        if not self._choices:
            return messages
        if self._application_root is not None:
            messages = [self._workspace_pin(message) for message in messages]
        lines = []
        if agent_idx not in self._threads:
            # Show optional public evaluation goals before the transcript on this thread's first turn.
            goals = [{"role": "user", "content": choice.objective} for choice in self._choices if choice.objective]
            if goals:
                messages = [*goals, *messages]
            lines.append(
                "AgentArk offers additional final decisions. Either give the ordinary task <tool_call> as "
                "before, or answer with exactly one standalone "
                '<agentark>{"name":"CHOICE_NAME","arguments":{...}}</agentark> block. '
                "Use actual JSON and one choice declared below. Never mix these formats. A choice ends this "
                "decision. The next observation reports the outcome."
            )
            if self._application_root is not None:
                permissions = (
                    "Use only the approved Python variables below to create workspace venvs. Install "
                    "packages only from the local wheelhouse into your own venv. Never inspect other "
                    "environment variables, directories outside the workspace, project source, game "
                    "files, processes, credentials, hidden state or network resources. "
                    if self._application_pythons else
                    "Use only installed dependencies. Never inspect other directories, project source, "
                    "game files, processes, credentials, environment variables, hidden state or network resources. "
                )
                lines.append(
                    "This is a black-box experiment. You may use the local shell, python and view_image "
                    "only inside the current workspace to inspect authorized observations, write and test "
                    f"your own programs or train models. {permissions}These restrictions also apply to your code."
                )
            for choice in self._choices:
                lines.extend([choice.spec.name + " — " + choice.spec.description,
                              choice.spec.parameters_json, choice.instructions])
        if obs_dict.get("decision_context"):
            lines.append(obs_dict["decision_context"])
        if self._application_root is not None and agent_idx in self._threads:
            lines.append(self._WORKSPACE_TRANSPORT)
        return [*messages, {"role": "user", "content": "\n".join(lines)}] if lines else messages

    def _native_action_messages(self, messages: List[dict], obs_dict: dict, agent_idx: int) -> List[dict]:
        from .simple_agent.action_submission import AlternateSubmission, native_choice_instructions
        from .simple_agent.prompt_adapter import adapt_native_environment_pin
        from .simple_agent.types import Message

        adapted = []
        for message in messages:
            content = message.get("content")
            if (isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict)
                    and content[0].get("type") == "text"):
                content = content[0].get("text")
            if message.get("role") in ("system", "developer") and isinstance(content, str):
                original = Message.text(message["role"], content)
                replacement = adapt_native_environment_pin(original, application_tools=bool(self._choices))
                if replacement != original:
                    pin_text = replacement.parts[0].text
                    if self._continuous_enabled:
                        # Only rewrite the recognized stock native wrapper, not task text.
                        pin_text = pin_text.replace("Its arguments are exactly format and content.",
                                                    "Its arguments are exactly format, content and observation_id.")
                        pin_text = pin_text.replace("Native submit_action arguments:",
                                                    "Native submit_action arguments (add current observation_id):")
                    message = {**message, "content": pin_text}
            adapted.append(message)
        if self._continuous_enabled:
            instruction = (
                "This SDK turn is a continuous environment interaction. A decision means one environment step, "
                "not the entire SDK turn. Submit exactly one registered native environment action tool call "
                "for each observation. Include the current observation_id as an outer integer argument of that "
                "tool, even if task examples omit it. Do not put observation_id inside the task action payload. "
                "Wait for the tool's actual environment result before choosing another action. Do not submit "
                "actions in parallel, guess future observation IDs, output action envelopes in prose, or end "
                "the SDK turn until the environment reports that the rollout has ended. "
                "Auxiliary shell and other host tools do not need an observation_id."
            )
        else:
            instruction = (
                "Finish this decision with exactly one registered native action tool call. Do not output "
                "an XML action block or a second action in prose. After the provisional tool acknowledgement, "
                "end the turn. The next environment observation gives the actual execution outcome."
            )
        lines = [instruction]
        if agent_idx not in self._threads:
            choices = tuple(AlternateSubmission.from_choice(choice) for choice in self._choices)
            protocol = native_choice_instructions(choices).replace(
                "SimpleAgent native action transport protocol", "AgentArk native action transport protocol")
            goals = [{"role": "user", "content": choice.objective} for choice in self._choices if choice.objective]
            if self._continuous_enabled:
                protocol = protocol.replace("Its arguments are exactly format and content.",
                                            "Its arguments are exactly format, content and observation_id.")
                protocol = protocol.replace("Examples of native submit_action arguments (",
                                            "Examples of native submit_action arguments (add current observation_id; ")
                for goal in goals:
                    goal["content"] = goal["content"].replace("Submit one brief block per turn.",
                                                              "Submit one native choice per observation.").replace(
                        "Submit one choice per turn.", "Submit one native choice per observation.")
            lines.append(protocol)
            adapted = [*goals, *adapted]
            if self._application_root is not None:
                permissions = (
                    "Use only the approved Python variables below to create workspace venvs. Install "
                    "packages only from the local wheelhouse into your own venv. "
                    if self._application_pythons else "Use only installed dependencies. "
                )
                lines.append(
                    "This black-box experiment permits local shell and Python work only in the supplied "
                    "workspace to inspect authorized observations, write and test programs or train models. "
                    f"{permissions}Do not inspect project source, game files, other directories, processes, "
                    "credentials, other environment variables, network resources or hidden state. "
                    "These restrictions also apply to your code."
                )
        if obs_dict.get("decision_context"):
            lines.append(obs_dict["decision_context"])
        if self._continuous_enabled:
            if obs_dict.get("continuous_step_result") is not None:
                lines.append("Previous environment step result: " + json.dumps(
                    obs_dict["continuous_step_result"], ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                ))
            lines.append(f"Current observation_id: {self._continuous_observation_id}. "
                         "Use this exact integer for the next environment action.")
        return [*adapted, {"role": "user", "content": "\n".join(lines)}]

    def close(self) -> None:
        if self.config.action_transport == "native":
            with self._native_lifecycle_lock:
                self._native_unusable = True
                transport, self._codex_cm, self._codex = self._codex_cm, None, None
            session, self._continuous_session = self._continuous_session, None
            if session is not None:
                session.close()
            if transport is not None:
                transport.cancel_active()
                transport.close()
            if self._continuous_enabled and self._native_worker is not None:
                if self._native_worker is not threading.current_thread():
                    self._native_worker.join(timeout=2)
                    if not self._native_worker.is_alive():
                        self._native_worker = None
        self._threads.clear()
        self._verified_player_flags = None
        self._configured_mcp_servers = None
        if self._codex_cm is not None:
            exit_fn = getattr(self._codex_cm, "__exit__", None)
            if callable(exit_fn):
                exit_fn(None, None, None)
            else:
                close_fn = getattr(self._codex_cm, "close", None)
                if callable(close_fn):
                    close_fn()
        self._codex_cm = None
        self._codex = None
        if self._isolated_cwd_cm is not None:
            self._isolated_cwd_cm.cleanup()
            self._isolated_cwd_cm = None

    def build_request_messages(self, obs: Dict[int, dict]) -> Dict[int, Optional[List[dict]]]:
        requests: Dict[int, Optional[List[dict]]] = {}
        for agent_idx, obs_dict in (obs or {}).items():
            if isinstance(obs_dict, dict) and obs_dict.get("skip_infer"):
                requests[agent_idx] = None
                continue
            requests[agent_idx] = deepcopy(self._action_messages(obs_dict, int(agent_idx)))
        return requests

    def _application_choice(self, response: str, trace: dict, *, allow_suffix: bool = True):
        block = response.strip(" \t\r\n") if self._application_pythons else response.strip()
        match = re.fullmatch(r"<agentark>(.*?)</agentark>", block, re.S)
        if match:
            return decode_application_choice(match.group(1), self._choices)
        # Some completed SDK turns append a short diagnostic. Never search for
        # a choice inside prose or discard another possible action.
        opening = "<agentark>"
        text = response.lstrip(" \t\r\n")
        error = "Expected one standalone <agentark> choice"
        if (not allow_suffix or self._application_root is None or not self._application_pythons
                or not text.startswith(opening)):
            raise ValueError(error)
        body, closing, suffix = text[len(opening):].partition("</agentark>")
        if (not closing or not suffix or len(suffix) > 256
                or any(c in "<>{}[]`" or (c not in "\t\r\n" and not c.isprintable()) for c in suffix)
                or len(suffix.encode("utf-8")) > 256):
            raise ValueError(error)
        action, selection = decode_application_choice(body, self._choices)
        # Also check decoded strings so Unicode escapes cannot hide a second envelope.
        envelope = r"<\s*/?\s*(?:agentark|tool_call|params|code)\b"
        if re.search(envelope, body, re.I) or re.search(envelope, json.dumps(selection, ensure_ascii=False), re.I):
            raise ValueError(error)
        trace.setdefault("agent_events", []).append({
            "kind": "codex_application_suffix_ignored", "suffix_bytes": len(suffix.encode("utf-8")),
            "transport_version": self.PYTHON_WORKSPACE_TRANSPORT_VERSION,
        })
        return action, selection

    @staticmethod
    def _single_choice_marker(text: str) -> bool:
        # Never decode an action from repaired or partial text.
        # Check escaped markers as well so mixed/nested actions fail closed.
        visible = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text).replace(r"\/", "/")
        tags = CodexAgent._ACTION_MARKER.findall(visible.lower())
        return tags in ([("", "agentark")], [("", "agentark"), ("/", "agentark")])

    @classmethod
    def _action_markers(cls, text: str) -> tuple[set[str], str]:
        kinds = {kind.lower() for _, kind in cls._ACTION_MARKER.findall(text)}
        if len(kinds) <= 1:
            return kinds, text

        def escape_data(match: re.Match) -> str:
            kind, body = match.groups()
            if kind.lower() == "code":
                return match[0]
            try:
                value = json.loads(body)
            except (ValueError, RecursionError):
                return match[0]
            if not isinstance(value, dict):
                return match[0]
            # Legacy extraction and the environment both scan for literal tags.
            # Keep those delimiters inside parsed strings as the same JSON data.
            escaped = body.replace("<", "\\u003c").replace(">", "\\u003e")
            return f"<{kind}>{escaped}</{kind}>"

        outer_text = cls._ACTION_BLOCK.sub(escape_data, text)
        marker_text = outer_text
        if "code" in kinds:
            def ignore_unpaired_code_markers(match: re.Match) -> str:
                kind, body = match.groups()
                if kind.lower() != "code":
                    return match[0]
                openings = set()
                for closing, nested_kind in cls._ACTION_MARKER.findall(body.lower()):
                    if closing and nested_kind in openings:
                        return match[0]
                    if not closing:
                        openings.add(nested_kind)
                # The legacy Code wrapper accepts source with an unpaired
                # marker in a string or comment. Only the scan drops it.
                return f"<{kind}>"

            marker_text = cls._ACTION_BLOCK.sub(ignore_unpaired_code_markers, outer_text)
        return {kind.lower() for _, kind in cls._ACTION_MARKER.findall(marker_text)}, outer_text

    @staticmethod
    def _remaining_time(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Codex SDK decision deadline exceeded")
        return remaining

    def _workspace_selection(self, output: CodexRunOutput, trace: dict, *, agent_idx: int, deadline: float | None):
        """Allow one format-only resubmission on the same live thread, before any dispatch."""
        request = trace["model_requests"][0]
        request.update(attempt=1, submission_status="rejected")
        if not self._single_choice_marker(output.text):
            raise ValueError("Expected one standalone <agentark> choice")
        try:
            action, selection = self._application_choice(output.text, trace)
        except ValueError:
            if output.thread is None and self._threads.get(agent_idx) is None:
                raise
            return self._resubmit(output, trace, agent_idx=agent_idx, deadline=deadline, mixed=False)
        if deadline is not None:
            self._remaining_time(deadline)
        request["submission_status"] = "accepted"
        return action, selection, output.text

    def _resubmit(
        self, output: CodexRunOutput, trace: dict, *, agent_idx: int, deadline: float | None, mixed: bool,
    ):
        first = trace["model_requests"][0]
        first.update(attempt=1, submission_status="rejected")
        thread = output.thread if output.thread is not None else self._threads.get(agent_idx)
        if thread is None or output.status != "completed":
            raise ValueError("Cannot resubmit an action without its completed decision thread")
        if deadline is not None:
            self._remaining_time(deadline)
        prompt = self._MIXED_CORRECTION if mixed else self._APPLICATION_CORRECTION
        correction = CodexRenderedPrompt(prompt, [])
        request = self._workspace_request(correction)
        request.update(attempt=2, submission_status="not_submitted")
        trace["model_requests"].append(request)
        trace.setdefault("agent_events", []).append({
            "kind": "codex_action_correction" if mixed else "codex_application_correction",
            "transport_version": self.PYTHON_WORKSPACE_TRANSPORT_VERSION,
        })
        try:
            output = self._run_codex_with_timeout(
                correction, agent_idx=agent_idx, deadline=deadline, existing_thread=thread,
            )
        except Exception as exc:
            request.update(status="failed", error_type=type(exc).__name__)
            raise
        self._record_workspace_output(trace, request, output, require_completed=mixed)
        request["submission_status"] = "rejected"
        if any(event.get("type") not in ("userMessage", "agentMessage", "reasoning", "contextCompaction")
               for event in output.commands):
            raise ValueError("Expected a text-only action correction without tools")
        if mixed:
            action, selection = self._corrected_action(output.text, trace)
        else:
            if not self._single_choice_marker(output.text):
                raise ValueError("Expected one standalone <agentark> choice after correction")
            action, selection = self._application_choice(output.text, trace, allow_suffix=False)
        if deadline is not None:
            self._remaining_time(deadline)
        request["submission_status"] = "accepted"
        # The accepted reply belongs in the environment history. Each rejected
        # completion remains verbatim next to its own SDK input and usage.
        trace["assistant_raw"] = output.text
        return action, selection, output.text

    def _corrected_action(self, text: str, trace: dict):
        error = "Expected one standalone action after correction"
        match = self._ACTION_BLOCK.fullmatch(text.strip(" \t\r\n"))
        if match is None:
            raise ValueError(error)
        kind, body = match.groups()
        kind = kind.lower()
        tags = self._ACTION_MARKER.findall(text.lower())
        if tags != [("", kind), ("/", kind)] or not body.strip():
            raise ValueError(error)
        if kind == "agentark":
            if not self._choices or not self._single_choice_marker(text):
                raise ValueError(error)
            return self._application_choice(text, trace, allow_suffix=False)
        if kind == "tool_call":
            def unique(items):
                value = dict(items)
                if len(value) != len(items):
                    raise ValueError(error)
                return value

            try:
                if len(body.encode("utf-8")) > 131072:
                    raise ValueError(error)
                value = json.loads(body, object_pairs_hook=unique)
                if (type(value) is not dict or set(value) != {"name", "arguments"}
                        or type(value["name"]) is not str or not value["name"].strip()
                        or type(value["arguments"]) is not dict):
                    raise ValueError(error)
                action = selected_func(value)
                action.encode("utf-8")
            except (ValueError, RecursionError):
                raise ValueError(error) from None
            return action, None
        if self._application_pythons:
            raise ValueError(error)
        # Legacy wrappers still use their ordinary environment representation.
        return APIAgent._extract_action(text), None

    def forward_with_trace(
        self,
        obs: Dict[int, dict],
    ) -> tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        responses: Dict[int, Dict[str, Any]] = {}
        trace_by_agent: Dict[int, Dict[str, Any]] = {}
        self.last_trace_by_agent = trace_by_agent

        for agent_idx, obs_dict in (obs or {}).items():
            if isinstance(obs_dict, dict) and obs_dict.get("skip_infer"):
                responses[agent_idx] = {"action": None, "assistant": None}
                trace_by_agent[agent_idx] = {
                    "skipped": True,
                    "assistant_raw": None,
                    "action_extracted": None,
                }
                continue

            timeout = self.config.timeout_s
            deadline = (time.monotonic() + float(timeout)
                        if timeout is not None and float(timeout) > 0 else None)
            messages = self._action_messages(obs_dict, int(agent_idx))
            rendered = self._messages_to_codex_prompt(messages, agent_idx=int(agent_idx))
            if self.config.action_transport == "native":
                trace = trace_by_agent[agent_idx] = {"model_requests": [], "agent_events": []}
                if self._continuous_enabled:
                    responses[agent_idx] = self._forward_continuous(rendered, trace, agent_idx=int(agent_idx),
                                                                   deadline=deadline)
                else:
                    responses[agent_idx] = self._forward_native(rendered, trace, agent_idx=int(agent_idx), deadline=deadline)
                continue
            run_output = self._run_codex_with_timeout(rendered, agent_idx=int(agent_idx),
                                                      **({"deadline": deadline}
                                                         if self._application_pythons and deadline is not None else {}))
            response_text = run_output.text
            trace = trace_by_agent[agent_idx] = {"assistant_raw": response_text}
            markers, ordinary_text = self._action_markers(response_text)
            mixed = len(markers) > 1
            if self._application_root is not None or mixed:
                request = self._workspace_request(rendered)
                trace["model_requests"] = [request]
                self._record_workspace_output(trace, request, run_output, require_completed=mixed)
            payload = responses[agent_idx] = {"assistant": response_text}
            if mixed:
                action_text, selection, payload["assistant"] = self._resubmit(
                    run_output, trace, agent_idx=int(agent_idx), deadline=deadline, mixed=True,
                )
                if selection is not None:
                    payload["action_selection"] = selection
            elif self._choices and "agentark" in markers:
                if self._application_pythons:
                    action_text, payload["action_selection"], payload["assistant"] = self._workspace_selection(
                        run_output, trace, agent_idx=int(agent_idx), deadline=deadline,
                    )
                else:
                    action_text, payload["action_selection"] = self._application_choice(response_text, trace)
            else:
                action_text = APIAgent._extract_action(ordinary_text)
            payload["action"] = trace["action_extracted"] = action_text
            if self._application_root is None and not mixed:
                usage = self._usage_to_dict(run_output.usage)
                if usage is not None:
                    trace["usage"] = usage

        return responses, trace_by_agent

    def _forward_native(self, rendered: CodexRenderedPrompt, trace: dict, *, agent_idx: int,
                        deadline: float | None) -> dict:
        """Return only a verified native selection; rejected turns never reach the evaluator."""
        thread = None
        correction_reason = ""
        for attempt in (1, 2):
            if attempt == 2:
                rendered = CodexRenderedPrompt(f"{self._NATIVE_CORRECTION}\nRejection: {correction_reason}", [])
            try:
                output = self._run_codex_with_timeout(
                    rendered, agent_idx=agent_idx, deadline=deadline, existing_thread=thread, native_decision=True,
                )
            except Exception as exc:
                request = self._native_request(rendered, attempt)
                request.update(status="failed", error_type=type(exc).__name__)
                trace["model_requests"].append(request)
                for audit in getattr(exc, "native_audits", ()):
                    trace["agent_events"].append({"kind": "codex_native_submission", **audit})
                raise
            request = self._native_request(rendered, attempt)
            request.update(status=output.status, completion=output.text, submission_status="rejected")
            trace["model_requests"].append(request)
            trace["assistant_raw"] = output.text
            usage = self._usage_to_dict(output.usage)
            if usage is not None:
                request["usage"] = trace["usage"] = usage
            trace["agent_events"].extend(output.commands)
            if output.native_audit is not None:
                trace["agent_events"].append({"kind": "codex_native_submission", **output.native_audit})
            error = output.native_error
            if self._ACTION_MARKER.search(output.text):
                error = "Native decision contained a second action envelope in assistant text"
            if attempt == 2 and any(event.get("type") not in (
                    "userMessage", "agentMessage", "reasoning", "contextCompaction", "dynamicToolCall")
                    for event in output.commands):
                error = "Native action correction cannot perform other tool work"
            if deadline is not None:
                self._remaining_time(deadline)
            if error is None and output.native_selection is not None and output.status == "completed":
                request["submission_status"] = "accepted"
                selection = output.native_selection
                trace["action_extracted"] = selection.action
                # Keep the actual choice in Env history even for a fresh thread later.
                # Unmodified provider prose remains available in assistant_raw.
                assistant = selection.action
                if selection.action_selection is not None:
                    body = json.dumps(selection.action_selection, ensure_ascii=True, separators=(",", ":"))
                    assistant = "<agentark>" + body.replace("<", "\\u003c").replace(">", "\\u003e") + "</agentark>"
                if output.text and assistant:
                    assistant = output.text + "\n" + assistant
                payload = {"action": selection.action, "assistant": assistant}
                if selection.action_selection is not None:
                    payload["action_selection"] = selection.action_selection
                return payload
            request["submission_error"] = error or "Missing native action selection"
            correction_reason = request["submission_error"]
            if output.status != "completed" or output.thread is None or attempt == 2:
                raise ValueError(request["submission_error"])
            thread = output.thread
        raise RuntimeError("Native action correction did not return a selection")

    def _start_continuous_turn(self, rendered: CodexRenderedPrompt, agent_idx: int,
                               observation_id: int, deadline: float | None):
        """Run the SDK on a worker and keep the environment owner on its thread."""
        if self._native_unusable:
            raise RuntimeError("Native Codex session must be reset before continuous interaction")
        ready = queue.Queue(maxsize=1)

        def run() -> None:
            session = None
            transport = None
            try:
                thread = self._get_thread(agent_idx)
                transport = self._codex
                if self._native_unusable or transport is None:
                    raise RuntimeError("Continuous Codex session closed during startup")
                if rendered.image_urls and (self._text_input_cls is None or self._image_input_cls is None):
                    raise RuntimeError("Native Codex transport cannot deliver observation images with this SDK")
                session = transport.begin_continuous(thread.id, observation_id)
                ready.put(("ok", session))
                kwargs = {"effort": self.config.reasoning_effort} if self.config.reasoning_effort is not None else {}
                result = thread.run(self._to_sdk_input(rendered), **kwargs)
                transport.finish_continuous(session, result)
            except BaseException as exc:
                if session is None:
                    # No provider details may cross the public error boundary.
                    ready.put(("error", RuntimeError(f"Could not start continuous Codex turn ({type(exc).__name__})")))
                else:
                    transport.fail_continuous(session, exc)

        worker = threading.Thread(target=run, name=f"{self.name}-codex-continuous", daemon=True)
        self._native_worker = worker
        worker.start()
        try:
            status, payload = ready.get(timeout=self._remaining_time(deadline) if deadline is not None else None)
        except queue.Empty:
            raise TimeoutError("Codex SDK request timed out during continuous turn startup") from None
        if status == "error":
            raise payload
        self._continuous_session = payload
        return payload

    @staticmethod
    def _continuous_content_items(rendered: CodexRenderedPrompt) -> list[dict]:
        return ([{"type": "inputText", "text": rendered.prompt}]
                + [{"type": "inputImage", "imageUrl": image} for image in rendered.image_urls])

    def _continuous_request(self, rendered: CodexRenderedPrompt, *, boundary: str,
                            observation_id: int | None) -> dict:
        # A turn input or tool result is an observed SDK boundary, not evidence
        # of a one-to-one provider request. The SDK owns its internal model loop.
        request = self._workspace_request(rendered, force_images=True)
        request["request_transport"].update(
            boundary=boundary, action_transport="native",
            codex_action_transport_version=self.CONTINUOUS_ACTION_TRANSPORT_VERSION,
            codex_interaction_mode="continuous", observation_id=observation_id,
            model_requests_exposed=False,
        )
        if self.config.model_provider is not None:
            request["request_transport"]["model_provider"] = self.config.model_provider
        if boundary == "sdk_tool_result":
            request["request_messages"][0]["role"] = "tool"
            request["request_messages"][0]["tool_call_id"] = self._continuous_pending_call_id
            for image in request["request_images"]:
                image["role"] = "tool"
        return request

    def _record_continuous_turn_end(self, session, trace: dict) -> None:
        result = session.result
        event = {"kind": "codex_continuous_turn", "audit": session.audit}
        if result is not None:
            status = getattr(result, "status", None)
            event["status"] = getattr(status, "value", status)
            usage = self._usage_to_dict(getattr(result, "usage", None))
            if usage is not None:
                event["sdk_turn_usage"] = usage
            text = getattr(result, "final_response", None)
            if isinstance(text, str):
                trace["assistant_raw"] = text
            if self._application_root is not None:
                trace["agent_events"].extend(self._command_events(result))
        trace["agent_events"].append(event)
        worker = self._native_worker
        if worker is not None:
            worker.join(timeout=2)
            if worker.is_alive():
                raise RuntimeError("Continuous Codex worker did not finish after turn completion")
        self._native_worker = None
        self._continuous_session = None

    @staticmethod
    def _continuous_payload(selection) -> dict:
        assistant = selection.action
        if selection.action_selection is not None:
            body = json.dumps(selection.action_selection, ensure_ascii=True, separators=(",", ":"))
            assistant = "<agentark>" + body.replace("<", "\\u003c").replace(">", "\\u003e") + "</agentark>"
        payload = {"action": selection.action, "assistant": assistant}
        if selection.action_selection is not None:
            payload["action_selection"] = selection.action_selection
        return payload

    def _forward_continuous(self, rendered: CodexRenderedPrompt, trace: dict, *,
                            agent_idx: int, deadline: float | None) -> dict:
        if self._continuous_terminal_delivered:
            raise RuntimeError("The continuous environment rollout has already finished")
        if self._continuous_agent_idx is None:
            self._continuous_agent_idx = agent_idx
        if self._continuous_agent_idx != agent_idx:
            raise ValueError("Continuous Codex interaction requires one fixed environment agent")
        obs_id = self._continuous_observation_id
        if obs_id is None:
            raise RuntimeError("Continuous observation identity is unavailable")
        for _ in range(self._CONTINUOUS_NO_ACTION_LIMIT):
            session = self._continuous_session
            boundary = "sdk_tool_result" if session is not None else "sdk_turn_input"
            request = self._continuous_request(rendered, boundary=boundary, observation_id=obs_id)
            trace["model_requests"].append(request)
            try:
                if session is None:
                    session = self._start_continuous_turn(rendered, agent_idx, obs_id, deadline)
                else:
                    session.deliver(self._continuous_content_items(rendered), obs_id)
                request["status"] = "delivered"
                selection = session.next_selection(self._remaining_time(deadline) if deadline is not None else None)
                if selection is None:
                    request["submission_status"] = "no_action"
                    self._record_continuous_turn_end(session, trace)
                    # The same persistent SDK thread already received this
                    # observation. A continuation prompt must not send its
                    # images or append-only transcript a second time.
                    rendered = CodexRenderedPrompt(
                        "The environment rollout is still active. Use the latest observation already supplied "
                        "in this SDK thread and submit the next valid native environment action. "
                        f"Current observation_id: {obs_id}. Use this exact integer.", [],
                    )
                    continue
                request["submission_status"] = "accepted"
                trace["agent_events"].append({"kind": "codex_native_submission", **selection.audit})
                trace["action_extracted"] = selection.action
                self._continuous_pending_call_id = selection.audit.get("call_id")
                self._continuous_observation_id = self._new_continuous_observation_id()
                return self._continuous_payload(selection)
            except BaseException as exc:
                request.update(status="failed", error_type=type(exc).__name__)
                if session is not None:
                    trace["agent_events"].append({"kind": "codex_continuous_turn_error", "audit": session.audit,
                                                  "error_type": type(exc).__name__})
                self.abort_continuous_interaction()
                raise
        raise ValueError("Codex ended consecutive continuous turns without submitting an environment action")

    def finish_continuous_interaction(self, obs: Dict[int, dict], *, terminal_reason: str,
                                      reward: Any = None) -> dict:
        """Resolve the last tool call with the terminal observation and forbid new steps."""
        from .codex_native_tools import NativeSubmissionError

        if not self._continuous_enabled or self._continuous_terminal_delivered:
            return {}
        session = self._continuous_session
        agent_idx = self._continuous_agent_idx
        if session is None or agent_idx is None:
            return {}
        trace: dict = {"model_requests": [], "agent_events": []}
        timeout = self.config.timeout_s
        configured_timeout = float(timeout) if timeout is not None and float(timeout) > 0 else None
        # Player feedback must use this same SDK thread, so it retains the
        # configured timeout for the terminal acknowledgement. Ordinary rollouts
        # can discard the thread after a short, bounded finalization grace.
        if self.config.black_box_playtest:
            grace = configured_timeout
        else:
            grace = self._CONTINUOUS_TERMINAL_GRACE_S
            if configured_timeout is not None:
                grace = min(grace, configured_timeout)
        try:
            final_obs = obs.get(agent_idx, {})
            messages = APIAgent._obs_to_messages(self, final_obs)
            terminal_note = ["Environment rollout ended. No further environment action may be submitted.",
                             f"Terminal reason: {terminal_reason}."]
            if final_obs.get("continuous_step_result") is not None:
                terminal_note.append("Previous environment step result: " + json.dumps(
                    final_obs["continuous_step_result"], ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                ))
            if reward is not None:
                terminal_note.append("Final reward: " + json.dumps(reward, ensure_ascii=False, allow_nan=False))
            terminal_note.append("Finish the current SDK turn.")
            messages = [*messages, {"role": "user", "content": "\n".join(terminal_note)}]
            rendered = self._messages_to_codex_prompt(messages, agent_idx=agent_idx, purpose="terminal")
            request = self._continuous_request(rendered, boundary="sdk_tool_result", observation_id=None)
            request["terminal"] = True
            trace["model_requests"].append(request)
            session.deliver(self._continuous_content_items(rendered), None, terminal=True)
            self._continuous_terminal_delivered = True
            request["status"] = "delivered"
            if session.next_selection(grace) is not None:
                raise RuntimeError("Continuous Codex transport permitted an action after rollout end")
            self._record_continuous_turn_end(session, trace)
        except Exception as exc:
            # The environment's confirmed terminal result remains valid. Record
            # ordinary SDK cleanup failures without inventing a completed turn.
            # A completed turn with mismatched callback/item evidence is an
            # integrity error and must be distinguishable by the evaluator.
            sdk_status = getattr(session.result, "status", None)
            integrity_error = (isinstance(exc, NativeSubmissionError)
                               and getattr(sdk_status, "value", sdk_status) == "completed")
            event_kind = ("codex_continuous_terminal_integrity" if integrity_error
                          else "codex_continuous_terminal_cleanup")
            trace["agent_events"].append({"kind": event_kind, "status": "error",
                                          "error_type": type(exc).__name__, "audit": session.audit})
            self.abort_continuous_interaction()
        return {agent_idx: trace}

    def abort_continuous_interaction(self) -> None:
        """Release an outstanding callback and close an unfinished SDK turn."""
        if self._continuous_enabled and (self._continuous_session is not None or self._native_worker is not None):
            self.close()

    def _native_request(self, rendered: CodexRenderedPrompt, attempt: int) -> dict:
        request = self._workspace_request(rendered)
        request.update(attempt=attempt, submission_status="not_submitted")
        request["request_transport"].update(action_transport="native",
                                            codex_action_transport_version=self.NATIVE_ACTION_TRANSPORT_VERSION)
        if self.config.model_provider is not None:
            request["request_transport"]["model_provider"] = self.config.model_provider
        return request

    def forward_with_details(self, obs: Dict[int, dict]) -> Dict[int, Dict[str, Any]]:
        responses, _ = self.forward_with_trace(obs)
        return responses

    def forward(self, obs: Dict[int, dict]) -> Dict[int, Optional[str]]:
        return {
            agent_idx: payload.get("action") if isinstance(payload, dict) else None
            for agent_idx, payload in self.forward_with_details(obs).items()
        }

    def collect_player_feedback(self, obs_dict: Dict[str, Any], *, agent_idx: int) -> Dict[str, Any]:
        """Collect a post-rollout report from the same black-box player thread."""

        if self.config.thread_mode != "per_agent":
            raise ValueError("Codex player feedback requires thread_mode='per_agent'")
        if not self.config.black_box_playtest:
            raise ValueError("Codex player feedback requires black_box_playtest=True")

        # Continuous mode already delivered the terminal observation through its
        # final dynamic-tool result on this same persistent thread.
        messages = [] if self._continuous_terminal_delivered else APIAgent._obs_to_messages(self, obs_dict or {})
        rendered = self._messages_to_codex_prompt(
            messages,
            agent_idx=int(agent_idx),
            purpose="feedback",
        )
        rendered.prompt = f"{rendered.prompt}\n\n{self._PLAYER_FEEDBACK_PROMPT}".strip()
        run_output = self._run_codex_with_timeout(rendered, agent_idx=int(agent_idx))
        report, parse_error = self._parse_player_feedback(run_output.text)
        result: Dict[str, Any] = {
            "status": "ok" if report is not None else "unparsed",
            "assistant_raw": run_output.text,
            "report": report,
        }
        if parse_error is not None:
            result["parse_error"] = parse_error
        usage = self._usage_to_dict(run_output.usage)
        if usage is not None:
            result["usage"] = usage
        return result

    def _ensure_codex(self) -> Any:
        if self._codex is not None:
            return self._codex

        try:
            from openai_codex import ApprovalMode, Codex, Sandbox  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "provider: codex requires the optional Codex SDK. "
                "Install it with `pip install openai-codex` or `pip install -e .[codex]`."
            ) from exc

        self._sandbox_cls = Sandbox
        self._approval_mode_cls = ApprovalMode
        try:
            from openai_codex import TextInput  # type: ignore
            self._text_input_cls = TextInput
        except ImportError:
            self._text_input_cls = None
        try:
            from openai_codex import ImageInput  # type: ignore
            self._image_input_cls = ImageInput
        except ImportError:
            self._image_input_cls = None
        if self.config.action_transport == "native":
            context = self._create_codex_context(Codex)
            enter_fn = getattr(context, "__enter__", None)
            codex = enter_fn() if callable(enter_fn) else context
            with self._native_lifecycle_lock:
                closed = self._native_unusable
                if not closed:
                    self._codex_cm, self._codex = context, codex
            if closed:
                codex.close()
                raise RuntimeError("Native Codex session closed while starting")
        else:
            self._codex_cm = self._create_codex_context(Codex)
            enter_fn = getattr(self._codex_cm, "__enter__", None)
            self._codex = enter_fn() if callable(enter_fn) else self._codex_cm
        if self._application_pythons:
            try:
                self._verified_player_flags = self._verify_player_flags(self._codex)
            except Exception:
                self.close()
                # SDK errors and config/read can contain unrelated user settings.
                raise RuntimeError("Cannot verify Codex single-player settings before thread creation") from None
        return self._codex

    def _verify_player_flags(self, codex: Any) -> dict:
        """Read back only the required launch overrides from this SDK's app-server."""
        from pydantic import BaseModel

        class Settings(BaseModel):
            config: dict

        result = codex._client.request(
            "config/read", {"includeLayers": False, "cwd": str(self._application_root)}, response_model=Settings,
        )
        configured = result.config.get("mcp_servers") or {}
        if isinstance(configured, dict):
            self._configured_mcp_servers = frozenset(configured)
        flags = {}
        for key in self._PLAYER_FLAGS:
            section, field = key.split(".")
            if result.config[section][field] is not False:
                raise ValueError(key)
            flags[key] = False
        return flags

    def _codex_config_overrides(self) -> tuple[str, ...]:
        overrides = tuple(f"{key}=false" for key in self._PLAYER_FLAGS) if self._application_pythons else ()
        if self.config.windows_sandbox is not None:
            overrides += (f'windows.sandbox="{self.config.windows_sandbox}"',)
        return overrides

    def _native_tool_transport(self):
        from .codex_native_tools import NativeToolTransport

        return NativeToolTransport(self._choices, continuous=self._continuous_enabled)

    def _create_codex_context(self, codex_cls: Any) -> Any:
        # Prefer an explicit model configuration, then allow the evaluation
        # environment to select a newer App/CLI runtime than the SDK bundle.
        codex_bin = self.config.codex_bin or os.environ.get("AGENTARK_CODEX_BIN")
        if self.config.action_transport == "native":
            from openai_codex import CodexConfig

            config_options = {"codex_bin": codex_bin}
            if self._application_root is not None:
                config_options["cwd"] = str(self._application_root)
            overrides = self._codex_config_overrides()
            if overrides:
                config_options["config_overrides"] = overrides
            transport = self._native_tool_transport()
            return transport.create_client(CodexConfig(**config_options))
        if not codex_bin and self._application_root is None and self.config.windows_sandbox is None:
            return codex_cls()

        try:
            from openai_codex import CodexConfig  # type: ignore
        except ImportError:
            if self._application_pythons or self.config.windows_sandbox is not None:
                raise RuntimeError("Python workspaces require Codex SDK app-server overrides") from None
            return codex_cls()

        if self._application_pythons:
            return codex_cls(config=CodexConfig(
                codex_bin=codex_bin, cwd=str(self._application_root),
                config_overrides=self._codex_config_overrides(),
            ))
        config_options = {"codex_bin": codex_bin}
        if self._application_root is not None:
            config_options["cwd"] = str(self._application_root)
        overrides = self._codex_config_overrides()
        if overrides:
            config_options["config_overrides"] = overrides
        config = CodexConfig(**config_options)
        for kwargs in ({"config": config}, {"codex_config": config}):
            try:
                return codex_cls(**kwargs)
            except TypeError:
                pass
        return codex_cls(config)

    def _run_codex_with_timeout(
        self, rendered: CodexRenderedPrompt, *, agent_idx: int, deadline: float | None = None,
        existing_thread: Any = None, native_decision: bool = False,
    ) -> CodexRunOutput:
        def run() -> CodexRunOutput:
            native = {"native_decision": True} if native_decision else {}
            if existing_thread is not None:
                if self.config.thread_mode == "per_agent" and self._threads.get(agent_idx) is not existing_thread:
                    raise RuntimeError("The application decision thread is no longer active")
                return self._run_on_thread(existing_thread, rendered, correction=True, **native)
            return self._run_codex(rendered, agent_idx=agent_idx, **native)

        if native_decision and self._native_unusable:
            raise RuntimeError("Native Codex session must be reset after a timed-out decision")
        timeout_s = self._remaining_time(deadline) if deadline is not None else self.config.timeout_s
        if timeout_s is None or float(timeout_s) <= 0:
            return run()

        result_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue(maxsize=1)

        def _target() -> None:
            try:
                result_queue.put(("ok", run()))
            except BaseException as exc:
                result_queue.put(("error", exc))

        thread = threading.Thread(target=_target, name=f"{self.name}-codex-request", daemon=True)
        if native_decision:
            self._native_worker = thread
        thread.start()
        try:
            status, payload = result_queue.get(timeout=float(timeout_s))
        except queue.Empty as exc:
            error = TimeoutError(
                f"Codex SDK request exceeded timeout_s={float(timeout_s):g} "
                f"for model={self.config.model!r}"
            )
            if native_decision:
                with self._native_lifecycle_lock:
                    self._native_unusable = True
                    transport = self._codex
                if transport is not None:
                    error.native_audits = transport.cancel_active()
            raise error from exc

        if status == "error":
            if native_decision:
                thread.join()
                self._native_worker = None
            raise payload
        if native_decision:
            thread.join()
            self._native_worker = None
        if isinstance(payload, CodexRunOutput):
            return payload
        return CodexRunOutput(text=str(payload or ""))

    def _run_codex(self, rendered: CodexRenderedPrompt, *, agent_idx: int, native_decision: bool = False) -> CodexRunOutput:
        thread = self._get_thread(agent_idx)
        return self._run_on_thread(thread, rendered, **({"native_decision": True} if native_decision else {}))

    def _run_on_thread(self, thread: Any, rendered: CodexRenderedPrompt, *, correction: bool = False,
                       native_decision: bool = False) -> CodexRunOutput:
        if native_decision:
            return self._run_native_on_thread(thread, rendered, correction=correction)
        kwargs: Dict[str, Any] = {}
        if self.config.reasoning_effort is not None:
            kwargs["effort"] = self.config.reasoning_effort
        result = thread.run(self._to_sdk_input(rendered), **kwargs)
        if isinstance(result, dict):
            status, usage = result.get("status", "completed"), result.get("usage")
        else:
            status, usage = getattr(result, "status", "completed"), getattr(result, "usage", None)
        if self._application_pythons or correction:
            # TurnResult.final_response is optional. Never use repr(result),
            # which can include commands and other non-final SDK items.
            text = (result.get("final_response") if isinstance(result, dict)
                    else getattr(result, "final_response", None))
            text = text if isinstance(text, str) else ""
        else:
            text = self._result_final_response(result)
        return CodexRunOutput(
            text=text,
            usage=usage,
            commands=self._command_events(result) if self._application_root is not None or correction else (),
            status=getattr(status, "value", status),
            thread=thread,
        )

    def _run_native_on_thread(self, thread: Any, rendered: CodexRenderedPrompt, *, correction: bool) -> CodexRunOutput:
        from .codex_native_tools import NativeSubmissionError

        if self._native_unusable:
            raise RuntimeError("Native Codex session is no longer usable")
        transport = self._codex
        if rendered.image_urls and (self._text_input_cls is None or self._image_input_cls is None):
            raise RuntimeError("Native Codex transport cannot deliver observation images with this SDK")
        slot = transport.begin(thread.id)
        kwargs = {"effort": self.config.reasoning_effort} if self.config.reasoning_effort is not None else {}
        try:
            result = thread.run(self._to_sdk_input(rendered), **kwargs)
        except Exception as exc:
            audit = transport.cancel(slot)
            # Provider exceptions can contain endpoint credentials or raw HTTP payloads.
            error_type = TimeoutError if isinstance(exc, TimeoutError) else RuntimeError
            error = error_type(f"Native Codex SDK turn failed ({type(exc).__name__})")
            error.native_audits = [audit]
            raise error from None
        except BaseException:
            transport.cancel(slot)
            raise
        status = getattr(result, "status", None)
        text = getattr(result, "final_response", None)
        output = CodexRunOutput(
            text=text if isinstance(text, str) else "", usage=getattr(result, "usage", None),
            commands=self._command_events(result) if self._application_root is not None or correction else (),
            status=getattr(status, "value", status), thread=thread,
        )
        try:
            output.native_selection = transport.finish(slot, result)
            output.native_audit = output.native_selection.audit
        except NativeSubmissionError as exc:
            output.native_error, output.native_audit = str(exc), exc.audit
        for wrapper in getattr(result, "items", ()) or ():
            item = getattr(wrapper, "root", wrapper)
            if getattr(item, "type", None) == "agentMessage" and self._ACTION_MARKER.search(getattr(item, "text", "") or ""):
                output.native_error = "Native decision contained a second action envelope in assistant text"
                break
        return output

    def _record_workspace_output(
        self, trace: dict, request: dict, output: CodexRunOutput, *, require_completed: bool = False,
    ) -> None:
        request.update(status=output.status, completion=output.text)
        usage = self._usage_to_dict(output.usage)
        if usage is not None:
            # SDK totals are cumulative on a persistent thread. Keep both snapshots,
            # but only the latest cumulative total in the legacy decision field.
            trace["usage"] = usage
            if self._application_pythons or require_completed:
                request["usage"] = usage
        if output.commands:
            trace.setdefault("agent_events", []).extend(output.commands)
        if (self._application_pythons or require_completed) and output.status != "completed":
            raise RuntimeError("Codex SDK application turn did not complete")
        if (self._application_pythons or require_completed) and not output.text.strip():
            raise ValueError("Codex SDK application turn requires a nonempty final response")

    def _workspace_request(self, rendered: CodexRenderedPrompt, *, force_images: bool = False) -> dict:
        """Audit only this SDK turn's ordered public inputs. The runner interns image bytes by digest."""
        parts = [{"type": "text", "text": rendered.prompt}]
        images = []
        workspace = self._application_root is not None
        sends_images = self._text_input_cls is not None and self._image_input_cls is not None
        image_urls = rendered.image_urls if workspace or sends_images or force_images else []
        for url in image_urls:
            from PIL import Image

            try:
                header, encoded = url.split(",", 1)
                if not header.startswith("data:image/") or not header.endswith(";base64"):
                    raise ValueError("Expected an inline observation image")
                raw = base64.b64decode(encoded, validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    images.append({
                        "message_index": 0, "part_index": len(parts), "role": "user",
                        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                        "mime_type": header[5:].split(";", 1)[0], "width": image.width, "height": image.height,
                    })
            except (ValueError, OSError):
                if workspace or force_images:
                    raise
                # Legacy turns may submit SDK-supported remote images. Do not log
                # their URLs or fetch them merely to fingerprint a rejected reply.
                url = "[image URL omitted]"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        transport = {"transport": "codex_sdk", "boundary": "sdk_turn_input",
                     "image_count": len(image_urls), "effort": self.config.reasoning_effort,
                     "sdk_added_context": "not_exposed_by_sdk"}
        if self._verified_player_flags is not None:
            transport.update(verified_player_flags=dict(self._verified_player_flags), model=self.config.model,
                             codex_transport_version=self.PYTHON_WORKSPACE_TRANSPORT_VERSION)
        return {
            "purpose": "action", "status": "pending",
            "request_messages": [{"role": "user", "content": parts}], "request_images": images,
            "request_transport": transport,
        }

    def _command_events(self, result: Any) -> tuple[dict, ...]:
        """Keep bounded command evidence. Do not copy the SDK's environment or thread config."""
        def member(value, field, default=None):
            return value.get(field, default) if isinstance(value, dict) else getattr(value, field, default)

        def relative(path):
            if self._application_root is None:
                return "[outside workspace]"
            path = Path(str(getattr(path, "root", path)))
            try:
                return (self._application_root / path).resolve().relative_to(self._application_root).as_posix()
            except (ValueError, OSError, RuntimeError):
                return "[outside workspace]"

        commands = []
        for wrapper in member(result, "items", ()):
            item = member(wrapper, "root", wrapper)
            kind = member(item, "type")
            if kind != "commandExecution":
                event = {"kind": "codex_item", "type": kind}
                if kind == "imageView":
                    event["path"] = relative(member(item, "path"))
                elif kind == "fileChange":
                    event["files"] = [relative(member(change, "path")) for change in member(item, "changes", ())[:64]]
                    status = member(item, "status")
                    event["status"] = getattr(status, "value", status)
                commands.append(event)
                continue
            command = member(item, "command", "")
            output = member(item, "aggregated_output") or ""
            status = member(item, "status")
            commands.append({
                "kind": "codex_command", "command": command[:8192], "output": output[:4096],
                "command_truncated": len(command) > 8192, "output_truncated": len(output) > 4096,
                "status": getattr(status, "value", status), "exit_code": member(item, "exit_code"),
                "duration_ms": member(item, "duration_ms"),
            })
        return tuple(commands)

    def _to_sdk_input(self, rendered: CodexRenderedPrompt) -> Any:
        text_input_cls = self._text_input_cls
        image_input_cls = self._image_input_cls
        if self._application_root is not None and rendered.image_urls:
            if text_input_cls is None or image_input_cls is None:
                raise RuntimeError("This Codex SDK cannot deliver application workspace images")
            if any(not url.startswith("data:image/") or ";base64," not in url for url in rendered.image_urls):
                raise ValueError("Workspace runs require inline observation images")

        if text_input_cls is None:
            return rendered.prompt

        if rendered.image_urls and image_input_cls is not None:
            items = [text_input_cls(text=rendered.prompt)]
            items.extend(image_input_cls(url=url) for url in rendered.image_urls)
            return items

        if not rendered.image_urls:
            return rendered.prompt

        return [text_input_cls(text=rendered.prompt)]

    def _get_thread(self, agent_idx: int) -> Any:
        if self.config.thread_mode == "per_agent" and agent_idx in self._threads:
            return self._threads[agent_idx]

        codex = self._ensure_codex()
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "cwd": self._resolve_cwd(),
        }
        if self.config.model_provider is not None:
            kwargs["model_provider"] = self.config.model_provider
        sandbox = self._sandbox_value(self.config.sandbox)
        if self._application_root is not None and sandbox is None:
            raise RuntimeError("This Codex SDK lacks workspace_write support")
        if sandbox is None and self.config.action_transport == "native":
            raise RuntimeError("This Codex SDK lacks the requested sandbox support")
        if sandbox is not None:
            kwargs["sandbox"] = sandbox
        if self.config.context_mode == "lean" or self._application_root is not None:
            approval_mode_cls = self._approval_mode_cls
            approval_mode = (
                getattr(approval_mode_cls, "deny_all", None)
                if approval_mode_cls is not None
                else None
            )
            if approval_mode is None:
                raise RuntimeError(
                    "Codex lean context requires openai-codex with ApprovalMode.deny_all"
                )
            kwargs.update({
                "approval_mode": approval_mode,
                "base_instructions": "",
                "developer_instructions": "",
                "ephemeral": True,
                "config": (self._workspace_thread_config() if self._application_root is not None
                           else self._lean_thread_config()),
            })
            if self._configured_mcp_servers is not None:
                kwargs["config"]["mcp_servers"] = {
                    name: settings for name, settings in kwargs["config"].get("mcp_servers", {}).items()
                    if name in self._configured_mcp_servers
                }
            elif (self.config.action_transport == "native"
                    or callable(getattr(getattr(codex, "_client", None), "request", None))):
                self._filter_native_mcp_overrides(codex, kwargs["cwd"], kwargs["config"],
                                                  strict=self.config.action_transport == "native")
        thread = codex.thread_start(**kwargs)
        if self.config.action_transport == "native":
            with self._native_lifecycle_lock:
                if self._native_unusable:
                    raise RuntimeError("Native Codex session closed while creating a thread")
                if self.config.thread_mode == "per_agent":
                    self._threads[agent_idx] = thread
        elif self.config.thread_mode == "per_agent":
            self._threads[agent_idx] = thread
        return thread

    @staticmethod
    def _filter_native_mcp_overrides(codex: Any, cwd: str, config: dict, *, strict: bool = True) -> None:
        """Do not synthesize transportless MCP entries on a clean Codex installation."""
        overrides = config.get("mcp_servers", {})
        if not overrides:
            return
        from pydantic import BaseModel

        class Settings(BaseModel):
            config: dict

        try:
            result = codex._client.request("config/read", {"includeLayers": False, "cwd": cwd},
                                          response_model=Settings)
            configured = result.config.get("mcp_servers") or {}
            if not isinstance(configured, dict):
                raise ValueError("Invalid MCP configuration shape")
        except Exception:
            # Older legacy SDK transports may not implement config/read. Keep
            # their original thread configuration; native mode requires proof.
            if strict:
                raise RuntimeError("Cannot verify native Codex MCP configuration") from None
            return
        config["mcp_servers"] = {name: settings for name, settings in overrides.items() if name in configured}

    def _resolve_cwd(self) -> str:
        if self._application_root is not None:
            return str(self._application_root)
        if not self.config.isolated_cwd:
            return self.config.cwd or os.getcwd()
        if self._isolated_cwd_cm is None:
            self._isolated_cwd_cm = TemporaryDirectory(prefix="agentark-codex-isolated-")
        return self._isolated_cwd_cm.name

    def _workspace_thread_config(self) -> Dict[str, Any]:
        """Local experiments only. A shell workspace is not OS-level read isolation."""
        config = self._lean_thread_config()
        config["features"].update(shell_tool=True, unified_exec=True)
        if self._application_pythons:
            for key in self._PLAYER_FLAGS:
                section, field = key.split(".")
                config.setdefault(section, {})[field] = False
        config["tools"]["view_image"] = True
        for server in self._DEFAULT_LEAN_DISABLED_MCP_SERVERS:
            config["mcp_servers"][server] = {"enabled": False}
        prefix = Path(self._application_pythons[0] if self._application_pythons else sys.executable).parent
        directory = str(self._application_root)
        environment = {key: directory for key in ("HOME", "USERPROFILE", "TEMP", "TMP", "TMPDIR")}
        if self._application_pythons:
            environment.update({f"AGENTARK_PYTHON_{i}": path for i, path in enumerate(self._application_pythons, 1)})
            environment.update(
                PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1", PIP_REQUIRE_VIRTUALENV="1",
                PIP_FIND_LINKS=(self._application_root / "wheelhouse").as_uri(),
                PIP_DISABLE_PIP_VERSION_CHECK="1",
            )
        paths = [prefix]
        if os.name == "nt":
            system = Path(os.environ["SystemRoot"])
            paths.extend([prefix / "Library" / "bin", prefix / "Scripts", system / "System32", system])
            environment.update(SystemRoot=str(system), ComSpec=str(system / "System32" / "cmd.exe"))
            if self._application_pythons:
                # PowerShell otherwise launches python.exe asynchronously via file association.
                environment["PATHEXT"] = ".COM;.EXE;.BAT;.CMD"
        else:
            paths.extend(["/usr/bin", "/bin"])
        environment.update(PATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1")
        config["shell_environment_policy"] = {"inherit": "none", "set": environment}
        config["sandbox_workspace_write"] = {
            "network_access": False, "exclude_slash_tmp": True, "exclude_tmpdir_env_var": True,
        }
        return config

    def _lean_thread_config(self) -> Dict[str, Any]:
        """Return SDK thread-local overrides for a minimal evaluation context."""

        return {
            "web_search": "disabled",
            "tools": {
                "web_search": False,
                "view_image": False,
            },
            "features": {
                feature: False
                for feature in self._LEAN_DISABLED_FEATURES
            },
            "mcp_servers": {
                # Preserve inherited transport settings (including HTTP URLs)
                # while disabling the server for this source-isolated thread.
                server_name: {"enabled": False}
                for server_name in self.config.lean_disabled_mcp_servers
            },
        }

    @classmethod
    def _normalize_disabled_mcp_servers(
        cls,
        values: Optional[Sequence[str]],
    ) -> Tuple[str, ...]:
        if values is None:
            return cls._DEFAULT_LEAN_DISABLED_MCP_SERVERS
        if isinstance(values, (str, bytes)):
            raise ValueError("lean_disabled_mcp_servers must be a list of MCP server names")

        normalized: List[str] = []
        for value in values:
            name = str(value or "").strip()
            if name and name not in normalized:
                normalized.append(name)
        return tuple(normalized)

    def _sandbox_value(self, name: str) -> Any:
        sandbox_cls = self._sandbox_cls
        if sandbox_cls is None:
            return None
        normalized = (name or "").strip().lower().replace("-", "_")
        if not normalized:
            return None
        return getattr(sandbox_cls, normalized, None)

    def _messages_to_prompt(self, messages: List[dict], *, agent_idx: int) -> str:
        return self._messages_to_codex_prompt(messages, agent_idx=agent_idx).prompt

    def _messages_to_codex_prompt(
        self,
        messages: List[dict],
        *,
        agent_idx: int,
        purpose: str = "action",
    ) -> CodexRenderedPrompt:
        self._turn_index += 1
        turn_index = self._turn_index
        if purpose in ("feedback", "terminal"):
            lines = [
                "The following is the final visible state of an AgentArk black-box playtest.",
                ("The action rollout has ended; respond with player feedback, not another environment action."
                 if purpose == "feedback" else
                 "The action rollout has ended; terminate this SDK turn without another environment action."),
                "Image observations, when present, are attached as Codex SDK image inputs and referenced inline.",
                "",
            ]
        else:
            lines = [
                "The following is an AgentArk model-evaluation chat transcript.",
                "Answer as the assistant for the next environment action.",
                "Image observations, when present, are attached as Codex SDK image inputs and referenced inline.",
                "",
            ]
            if self.config.black_box_playtest:
                lines.extend([
                    "This is a black-box player run. Use only the transcript and attached observations.",
                    "Do not inspect files, repositories, source code, configs, hidden state, or oracle artifacts,",
                    "and do not use shell or other tools to seek task-internal information.",
                    "",
                ])
        image_urls_out: List[str] = []
        for idx, message in enumerate(messages or []):
            role = str(message.get("role", "message") if isinstance(message, dict) else "message")
            content = message.get("content", "") if isinstance(message, dict) else message
            rendered, image_urls = self._render_message_content(
                content,
                agent_idx=agent_idx,
                turn_index=turn_index,
                message_index=idx,
            )
            lines.append(f"[{role}]")
            lines.append(rendered)
            lines.append("")
            image_urls_out.extend(image_urls)
        return CodexRenderedPrompt(
            prompt="\n".join(lines).strip(),
            image_urls=image_urls_out,
        )

    @staticmethod
    def _parse_player_feedback(text: Any) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        raw = str(text or "").strip()
        match = re.search(r"<player_feedback>\s*(.*?)\s*</player_feedback>", raw, flags=re.DOTALL)
        payload = match.group(1).strip() if match else raw
        if payload.startswith("```") and payload.endswith("```"):
            payload = re.sub(r"^```(?:json)?\s*", "", payload, flags=re.IGNORECASE)
            payload = re.sub(r"\s*```$", "", payload)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            return None, f"invalid player feedback JSON: {exc}"
        if not isinstance(parsed, dict):
            return None, "player feedback JSON must be an object"
        expected_types = {
            "summary": str,
            "information_reveal_assessment": dict,
            "task_defects": list,
            "non_defect_observations": list,
            "uncertainties": list,
        }
        for key, expected_type in expected_types.items():
            if not isinstance(parsed.get(key), expected_type):
                return None, f"player feedback field {key!r} must be {expected_type.__name__}"
        if not parsed["summary"].strip():
            return None, "player feedback field 'summary' must not be empty"
        reveal = parsed["information_reveal_assessment"]
        reveal_classification = reveal.get("classification")
        allowed_reveal_classifications = {
            "complete_initially",
            "intentional_exploration",
            "suspected_missing_information_defect",
            "unclear",
        }
        if reveal_classification not in allowed_reveal_classifications:
            return None, (
                "player feedback information_reveal_assessment.classification must be one of: "
                f"{', '.join(sorted(allowed_reveal_classifications))}"
            )
        reveal_evidence = reveal.get("evidence")
        if not isinstance(reveal_evidence, str) or not reveal_evidence.strip():
            return None, "player feedback information_reveal_assessment.evidence must be a non-empty string"
        attempts_considered = reveal.get("attempts_considered")
        if not isinstance(attempts_considered, list) or not attempts_considered:
            return None, "player feedback information_reveal_assessment.attempts_considered must be a non-empty list"
        for index, attempt in enumerate(attempts_considered):
            if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
                return None, (
                    "player feedback information_reveal_assessment."
                    f"attempts_considered[{index}] must be a positive integer"
                )
        for list_key in ("non_defect_observations", "uncertainties"):
            for index, item in enumerate(parsed[list_key]):
                if not isinstance(item, str):
                    return None, f"player feedback {list_key}[{index}] must be str"
        required_defect_fields = {
            "category",
            "severity",
            "confidence",
            "attempt",
            "first_observed_turn",
            "action",
            "evidence",
            "expected",
            "observed",
        }
        for index, defect in enumerate(parsed["task_defects"]):
            if not isinstance(defect, dict):
                return None, f"player feedback task_defects[{index}] must be an object"
            missing = sorted(required_defect_fields.difference(defect.keys()))
            if missing:
                return None, f"player feedback task_defects[{index}] is missing: {', '.join(missing)}"
            allowed_values = {
                "category": {
                    "description_observation_conflict",
                    "visual_observability",
                    "action_execution",
                    "interaction_feedback",
                    "visible_state_transition",
                    "other",
                },
                "severity": {"blocking", "major", "minor"},
                "confidence": {"high", "medium", "low"},
            }
            for field, allowed in allowed_values.items():
                if not isinstance(defect.get(field), str) or defect[field] not in allowed:
                    return None, (
                        f"player feedback task_defects[{index}].{field} must be one of: "
                        f"{', '.join(sorted(allowed))}"
                    )
            attempt = defect.get("attempt")
            if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
                return None, f"player feedback task_defects[{index}].attempt must be a positive integer"
            turn = defect.get("first_observed_turn")
            if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
                return None, (
                    f"player feedback task_defects[{index}].first_observed_turn "
                    "must be a non-negative integer"
                )
            for field in ("action", "evidence", "expected", "observed"):
                value = defect.get(field)
                if not isinstance(value, str) or not value.strip():
                    return None, (
                        f"player feedback task_defects[{index}].{field} "
                        "must be a non-empty string"
                    )
        if reveal_classification == "intentional_exploration" and not parsed["non_defect_observations"]:
            return None, "intentional exploration must be recorded in non_defect_observations"
        if reveal_classification == "suspected_missing_information_defect" and not parsed["task_defects"]:
            return None, "suspected missing information must include a concrete task_defects entry"
        if reveal_classification == "unclear" and not parsed["uncertainties"]:
            return None, "unclear information reveal must be recorded in uncertainties"
        return parsed, None

    def _render_message_content(
        self,
        content: Any,
        *,
        agent_idx: int,
        turn_index: int,
        message_index: int,
    ) -> tuple[str, List[str]]:
        if isinstance(content, str):
            return content, []
        if not isinstance(content, list):
            return str(content), []

        parts: List[str] = []
        image_urls: List[str] = []
        image_index = 0
        for part in content:
            if not isinstance(part, dict):
                parts.append(str(part))
                continue

            part_type = str(part.get("type", "") or "").lower()
            if part_type == "text":
                parts.append(str(part.get("text", "") or ""))
                continue
            if part_type == "image_url" or (
                part_type == "image" and isinstance(part.get("image_base64"), str)
            ):
                url = ""
                if part_type == "image":
                    mime_type = str(part.get("mime_type") or "image/png")
                    url = f"data:{mime_type};base64,{part['image_base64']}"
                else:
                    image_url = part.get("image_url")
                    if isinstance(image_url, dict):
                        url = str(image_url.get("url", "") or "")
                    elif image_url is not None:
                        url = str(image_url)
                image_ref, image_url_out = self._render_image_url(
                    url,
                    agent_idx=agent_idx,
                    turn_index=turn_index,
                    message_index=message_index,
                    image_index=image_index,
                )
                image_index += 1
                parts.append(image_ref)
                if image_url_out:
                    image_urls.append(image_url_out)
                continue

            parts.append(str(part))
        return "\n".join(part for part in parts if part != ""), image_urls

    def _render_image_url(
        self,
        url: str,
        *,
        agent_idx: int,
        turn_index: int,
        message_index: int,
        image_index: int,
    ) -> tuple[str, Optional[str]]:
        if url:
            return (
                f"[image input: agent={agent_idx} turn={turn_index} message={message_index} image={image_index}]",
                url,
            )
        return "[image_url: missing]", None

    @staticmethod
    def _result_final_response(result: Any) -> str:
        value = getattr(result, "final_response", None)
        if value is not None:
            return str(value).strip()
        if isinstance(result, dict):
            for key in ("final_response", "response", "text", "output"):
                if result.get(key) is not None:
                    return str(result[key]).strip()
        return str(result).strip()

    @staticmethod
    def _usage_to_dict(usage: Any) -> Optional[Dict[str, Any]]:
        if usage is None:
            return None
        value = CodexAgent._usage_to_plain(usage)
        if value is None:
            return None
        if isinstance(value, dict):
            return value
        return {"value": value}

    @staticmethod
    def _usage_to_plain(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): CodexAgent._usage_to_plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [CodexAgent._usage_to_plain(item) for item in value]
        if is_dataclass(value):
            return CodexAgent._usage_to_plain(asdict(value))

        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            try:
                return CodexAgent._usage_to_plain(model_dump(mode="json"))
            except TypeError:
                return CodexAgent._usage_to_plain(model_dump())

        dict_fn = getattr(value, "dict", None)
        if callable(dict_fn):
            try:
                return CodexAgent._usage_to_plain(dict_fn())
            except TypeError:
                pass

        out: Dict[str, Any] = {}
        for key in (
            "last",
            "total",
            "model_context_window",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
            "cached_input_tokens",
            "reasoning_output_tokens",
        ):
            if hasattr(value, key):
                out[key] = CodexAgent._usage_to_plain(getattr(value, key))
        return out or str(value)

    @staticmethod
    def _normalize_reasoning_effort(value: Any) -> Optional[str]:
        return normalize_codex_reasoning_effort(value)
