"""Stable, credential-free harness identities for evaluation resumption.

Old API/Codex records have no fingerprint. They may resume the same legacy
harness, but cannot satisfy an evaluation using native Codex tools or
SimpleAgent. A fingerprinted record always requires the same fingerprint;
never downgrade that comparison.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit


_DEFAULT_HTTP_ENDPOINT = 'https://dashscope.aliyuncs.com/compatible-mode/v1'


def canonical_endpoint(value: Any) -> str:
    """Compare protocol endpoints without credentials or URL query secrets."""
    try:
        url = urlsplit(str(value))
        host = url.hostname or ''
        if ':' in host:
            host = '[' + host + ']'
        if url.port is not None:
            host += ':' + str(url.port)
        return urlunsplit((url.scheme, host, url.path.rstrip('/'), '', ''))
    except ValueError:
        return 'invalid-endpoint'


def effective_http_endpoint(value: Any, *, agent_type: str = 'api') -> str:
    # APIAgent's LLMClient strips whitespace before applying this historical
    # default. SimpleAgent uses ``base_url or default`` without that stripping.
    endpoint = str(value or '').strip() if agent_type == 'api' else value
    return canonical_endpoint(endpoint or _DEFAULT_HTTP_ENDPOINT)


def _thinking_type(value: Any) -> Any:
    if isinstance(value, Mapping):
        value = value.get('type')
    if isinstance(value, bool):
        return 'enabled' if value else 'disabled'
    return str(value).strip().lower() if value not in (None, '') else None


def resolved_agent_name(config: Mapping[str, Any]) -> str:
    if config.get('provider') in ('human', 'replay'):
        return str(config['provider'])
    # Reading an unrelated historical record must not import/validate its
    # harness plugin. Live construction still uses the registry's validation.
    explicit = config.get('agent_type')
    if explicit is not None:
        return str(explicit).strip().lower()
    provider = str(config.get('provider', 'auto') or 'auto').strip().lower()
    return 'codex' if provider == 'codex' else 'api'


CODEX_ACTION_METADATA_KEYS = (
    'codex_action_transport', 'codex_action_transport_version', 'codex_interaction_mode',
    'codex_model_provider', 'codex_windows_sandbox',
)


def codex_action_metadata(config: Mapping[str, Any], *, materialized: bool = False) -> dict[str, Any]:
    """Normalize the optional CodexAgent settings shared by both evaluators.

    A live CodexAgent config defaults to continuous native tools. A
    materialized runtime or result declares its transport and protocol version,
    so missing metadata there denotes the original legacy or single-step
    native protocol. Preserve the historical record shape in those cases.
    """
    agent_type = resolved_agent_name(config)
    transport = config.get('codex_action_transport')
    if transport is None:
        transport = 'native' if agent_type == 'codex' and not materialized else 'legacy'
    if transport not in ('legacy', 'native'):
        raise ValueError("codex_action_transport must be 'legacy' or 'native'")
    interaction_mode = config.get('codex_interaction_mode')
    if interaction_mode is not None and interaction_mode not in ('continuous', 'single_step'):
        raise ValueError("codex_interaction_mode must be 'continuous' or 'single_step'")
    model_provider = config.get('codex_model_provider')
    windows_sandbox = config.get('codex_windows_sandbox')
    if windows_sandbox is not None and (
        agent_type != 'codex' or windows_sandbox not in ('mxc', 'elevated', 'unelevated')
    ):
        raise ValueError('codex_windows_sandbox requires agent_type: codex and mxc, elevated or unelevated')
    if model_provider is not None:
        if not isinstance(model_provider, str) or not model_provider.strip():
            raise ValueError("codex_model_provider must be a nonempty Codex provider ID")
        model_provider = model_provider.strip()
    if transport == 'native' or model_provider is not None or interaction_mode is not None:
        if agent_type != 'codex':
            raise ValueError('codex_action_transport, codex_interaction_mode and codex_model_provider require agent_type: codex')
    if interaction_mode == 'continuous' and transport != 'native':
        raise ValueError('codex_interaction_mode: continuous requires codex_action_transport: native')
    metadata = {}
    if transport == 'native':
        version = config.get('codex_action_transport_version')
        if version is not None and (type(version) is not int or version not in (1, 2)):
            raise ValueError('codex_action_transport_version must be 1 or 2')
        per_turn = str(config.get('thread_mode') or 'per_agent').strip().lower() == 'per_turn'
        if interaction_mode is None:
            if version == 1 or per_turn or (materialized and version is None):
                interaction_mode = 'single_step'
            else:
                interaction_mode = 'continuous'
        if interaction_mode == 'continuous' and per_turn:
            raise ValueError('codex_interaction_mode: continuous requires thread_mode: per_agent')
        effective_version = 2 if interaction_mode == 'continuous' else 1
        if version is not None and version != effective_version:
            raise ValueError('codex_action_transport_version conflicts with codex_interaction_mode')
        metadata['codex_action_transport'] = transport
        metadata['codex_action_transport_version'] = effective_version
        if not materialized or 'codex_interaction_mode' in config or effective_version == 2:
            metadata['codex_interaction_mode'] = interaction_mode
    if model_provider is not None:
        metadata['codex_model_provider'] = model_provider
    if windows_sandbox is not None:
        metadata['codex_windows_sandbox'] = windows_sandbox
    return metadata


def build_evaluation_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Hash behavior settings, excluding credentials and local storage paths.

    Called on the original model configuration in both evaluators so workers
    and pre-launch resume checks calculate exactly the same identity.
    """
    agent_type = resolved_agent_name(config)
    provider = str(config.get('provider', 'auto') or 'auto').strip().lower()
    codex_metadata = codex_action_metadata(config)
    options = config.get('simple_agent', {})
    if agent_type != 'simple' and isinstance(options, Mapping):
        tools = options.get('tools')
        command = tools.get('command') if isinstance(tools, Mapping) else None
        if isinstance(command, Mapping) and 'profile' in command:
            raise ValueError('simple_agent.tools.command.profile requires agent_type: simple')
    if (isinstance(options, Mapping) and agent_type != 'simple'
            and any(key in options for key in ('api', 'cache_diagnostics', 'summary_prompt_cache'))):
        raise ValueError('simple_agent API options require agent_type: simple')
    if isinstance(options, Mapping) and options.get('backend') == 'litellm':
        # Validate this new opt-in before parallel resume filtering can match
        # an unrelated legacy result. Historical native identities stay intact.
        if agent_type != 'simple':
            raise ValueError('simple_agent.backend: litellm requires agent_type: simple')
        if provider == 'codex':
            raise ValueError('simple_agent.backend: litellm cannot be combined with provider: codex')
    codex = provider == 'codex' or agent_type == 'codex'
    fields = {
        'agent_type': agent_type,
        'provider': provider,
        'model': str(config.get('model', 'gpt-6.1-sol' if codex else '') or ''),
        'temperature': None if codex else config.get('temperature', 0.2),
        'max_completion_tokens': config.get('max_completion_tokens', 30000),
        'timeout_s': config.get('timeout_s', config.get('request_timeout_s', 600.0 if codex else 180.0)),
        'max_retries': 0 if codex else config.get('max_retries', 0 if agent_type == 'simple' else 2),
        'reasoning_effort': config.get('reasoning_effort', config.get('effort', 'medium' if codex else None)),
    }
    fields['thinking'] = _thinking_type(config.get('thinking'))
    if not codex and agent_type not in ('human', 'replay'):
        # Userinfo and URL queries can carry credentials. They do not identify
        # the endpoint's model protocol and are intentionally excluded.
        fields['endpoint'] = effective_http_endpoint(config.get('base_url'), agent_type=agent_type)
    if agent_type == 'simple':
        from agent_ark.agent.simple_agent.runtime import SimpleRuntimeConfig
        from agent_ark.agent.simple_agent.tools import ToolLimits

        feedback = config.get('player_feedback')
        if provider == 'codex' and isinstance(feedback, Mapping) and feedback.get('transition_review') is True:
            fields['transition_review'] = True

        options = config.get('simple_agent', {})
        options = options if isinstance(options, Mapping) else {}
        context = options.get('context', {})
        context = context if isinstance(context, Mapping) else {}
        defaults = asdict(SimpleRuntimeConfig())
        fields['context'] = {key: context.get(key, value) for key, value in defaults.items()}
        # Explicit legacy policy must keep the exact identity of pre-policy
        # SimpleAgent records. New policies identify different evaluation
        # conditions and must never reuse those completed results.
        if fields['context'].get('compaction_policy') == 'whole_turn_v1':
            fields['context'].pop('compaction_policy')
        # The legacy output policy executes the pre-separation checks exactly;
        # these new, inactive fields must not invalidate its historical hashes.
        # New output accounting remains a distinct live evaluation condition.
        if fields['context'].get('output_budget_policy') == 'legacy_v1':
            fields['context'].pop('output_budget_policy')
            fields['context'].pop('max_protocol_output_bytes')
        # Explicitly disabling runtime budget notices reproduces the prior
        # prompt contract, including output-separation-era fingerprints.
        # Keep the selected new policy even when built-in tools are disabled:
        # a trusted Python tool_setup callback may still create a registry.
        if fields['context'].get('round_budget_policy') == 'legacy_v1':
            fields['context'].pop('round_budget_policy')
        # These optional policies change the live context/prefix and must
        # identify a distinct evaluation only when actually enabled.
        if fields['context'].get('decision_context_policy') == 'pinned_v1':
            fields['context'].pop('decision_context_policy')
        if fields['context'].get('context_budget_policy') == 'legacy_v1':
            fields['context'].pop('context_budget_policy')
        tools = options.get('tools', {})
        tools = tools if isinstance(tools, Mapping) else {}
        limits = tools.get('limits', {})
        limits = limits if isinstance(limits, Mapping) else {}
        defaults = asdict(ToolLimits(max_records=512))
        fields['tools'] = {
            'enabled': tools.get('enabled', False),
            'limits': {key: limits.get(key, value) for key, value in defaults.items()},
        }
        if 'command' in tools:
            from agent_ark.agent.simple_agent.command import CommandConfig
            command = CommandConfig.from_mapping(tools['command'])
            if command.enabled:
                # A configured profile contributes its normalized digest. The
                # no-profile form keeps the original command identity intact.
                fields['tools']['command'] = command.summary()
                if provider == 'codex':
                    from agent_ark.agent.simple_agent.codex_model import COMMAND_TRANSPORT_VERSION
                    fields['codex_command_transport_version'] = COMMAND_TRANSPORT_VERSION
        fields['tool_choice'] = options.get('tool_choice', 'required')
        fields['output_token_parameter'] = options.get('output_token_parameter', 'max_completion_tokens')
        if any(key in options for key in ('api', 'cache_diagnostics', 'summary_prompt_cache')):
            from agent_ark.agent.simple_agent.responses_model import OPENAI_BASE_URL, api_options, summary_cache_option

            api, _ = api_options(options, provider=provider, model=config.get('model'), thinking=config.get('thinking'))
            summary_cache = summary_cache_option(options, api=api)
            # Cache diagnostics are observer-only. Preserve every historical
            # native Chat and LiteLLM fingerprint, even with tracing enabled.
            if api != 'chat_completions':
                fields['api'] = api
                fields['endpoint'] = canonical_endpoint(str(config.get('base_url') or '').strip() or OPENAI_BASE_URL)
            if summary_cache != 'default':
                fields['summary_prompt_cache'] = summary_cache
        if options.get('backend', 'native') == 'litellm':
            from agent_ark.agent.simple_agent.litellm_model import validate_litellm_config

            fields['model_backend'] = 'litellm'
            fields['litellm'] = validate_litellm_config(options.get('litellm', {}))
            fields['litellm_contract_version'] = 1
            # An omitted LiteLLM URL selects that SDK provider's default; it
            # must not inherit the historical native DashScope endpoint.
            endpoint = str(config.get('base_url') or '').strip()
            fields['endpoint'] = canonical_endpoint(endpoint) if endpoint else None
    elif agent_type == 'codex':
        if str(config.get('codex_context_mode', '')).strip().lower() == 'auto':
            raise ValueError('Codex codex_context_mode=auto requires planned evaluation cases')
        fields.update({
            'thread_mode': config.get('thread_mode') or 'per_agent',
            'codex_context_mode': config.get('codex_context_mode') or 'lean',
            'sandbox': config.get('sandbox', config.get('codex_sandbox', 'read_only')) or 'read_only',
            'codex_disabled_mcp_servers': config.get('codex_disabled_mcp_servers', ['node_repl', 'unityMCP']),
        })
        feedback = config.get('player_feedback', False)
        fields['player_feedback_enabled'] = feedback.get('enabled', False) if isinstance(feedback, Mapping) else bool(feedback)
        fields.update(codex_metadata)
        # Version 1 already identified the single-step native protocol. An
        # explicit compatibility selection must keep its original fingerprint.
        if fields.get('codex_action_transport_version') == 1:
            fields.pop('codex_interaction_mode', None)
    material = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return {'version': 1, 'agent_type': agent_type,
            'config_sha256': sha256(material.encode('utf-8')).hexdigest()}


def identity_suffix(value: Mapping[str, Any]) -> tuple[str, ...]:
    identity = value.get('evaluation_identity')
    if isinstance(identity, Mapping):
        fingerprint = identity.get('config_sha256')
        agent_type = identity.get('agent_type')
        if (identity.get('version') == 1 and isinstance(agent_type, str)
                and isinstance(fingerprint, str) and len(fingerprint) == 64
                and all(char in '0123456789abcdef' for char in fingerprint)):
            return (agent_type, fingerprint)
        return (resolved_agent_name(value), 'invalid-identity')
    # Preserve the original four-part key for old implicit API/human records.
    # Explicit SimpleAgent and Codex records must never share that key.
    agent_type = resolved_agent_name(value)
    return (agent_type, 'legacy') if agent_type not in ('api', 'human', 'replay') else ()


def legacy_result_matches(record: Mapping[str, Any], runtime: Mapping[str, Any]) -> bool:
    """Permit old API/Codex records only when their known identity agrees."""
    if isinstance(record.get('evaluation_identity'), Mapping):
        return False
    expected = resolved_agent_name(runtime)
    actual = resolved_agent_name(record)
    # Historical human rows often omitted provider as well as agent_type.
    if expected == 'human' and not record.get('provider') and not record.get('agent_type'):
        actual = 'human'
    if actual != expected or expected not in ('api', 'codex', 'human'):
        return False
    if expected == 'codex':
        # A pre-fingerprint row cannot establish native transport or an
        # explicit provider selection. Both require a matching fingerprint.
        try:
            if codex_action_metadata(runtime, materialized=True) or codex_action_metadata(record, materialized=True):
                return False
        except (TypeError, ValueError):
            return False
    if record.get('model') is not None and runtime.get('model') is not None:
        if str(record['model']) != str(runtime['model']):
            return False
    if record.get('provider') is not None and runtime.get('provider') is not None:
        if str(record['provider']) != str(runtime['provider']):
            return False
    # An explicit null/blank URL in an old API record means the known default,
    # not an unknown endpoint. Only an entirely absent historical key is unknown.
    # Legacy CodexAgent does not use this HTTP URL at all.
    if expected == 'api' and 'base_url' in record:
        if effective_http_endpoint(record['base_url']) != effective_http_endpoint(runtime.get('base_url')):
            return False
    for key in ('thinking', 'reasoning_effort', 'max_completion_tokens', 'temperature',
                'thread_mode', 'codex_context_mode', 'codex_disabled_mcp_servers'):
        if key in record and key in runtime:
            old, new = record[key], runtime[key]
            if key == 'thinking':
                old, new = _thinking_type(old), _thinking_type(new)
            if old != new:
                return False
    return True


def matching_resume_key(
    record: Mapping[str, Any], key: tuple[str, ...] | None,
    expected: Mapping[tuple[str, ...], Mapping[str, Any]],
) -> tuple[str, ...] | None:
    if key is None:
        return None
    if key in expected:
        return key
    matches = [candidate for candidate, runtime in expected.items()
               if key[:4] == candidate[:4] and legacy_result_matches(record, runtime)]
    # A historical row cannot disambiguate two new configurations sharing a
    # display name. Rerun those jobs instead of arbitrarily assigning the row.
    return matches[0] if len(matches) == 1 else None
