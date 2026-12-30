from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import time
import traceback
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import gettempdir
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except Exception:
    yaml = None

from agent_ark.agent.api_agent import APIAgent
from agent_ark.agent.codex_agent import CodexAgent, normalize_codex_reasoning_effort
from agent_ark.agent.agent_registry import (
    agent_constructor_options, configure_agent_environment, resolve_agent_type,
)
from agent_ark.ark_env import ArkEnv, ensure_runtime_pool_range, require_rollout_step_budget, resolve_runtime_sandbox_cfg
from agent_ark.ark_env.ark_sub_env import _normalize_optional_path, _resolve_cli_mod_path
from agent_ark.ark_env.direct_env import EnvInfoManager, EnvWrapper
from agent_ark.ark_env.realtime import execution_mode
from agent_ark.interaction import HookManager, HumanActionBroker, HumanInteractiveAgent, LocalViewerHook
from agent_ark.interaction.serialization import observation_event_metadata, serialize_action_details, serialize_obs_map
from .background_control import PersistentBackground
from .fast_policy import (START_BACKGROUND, build_application_choices, case_with_transport,
                          eval_fast_policy_options, eval_task_resume_name,
                          fast_policy_scope_context, program_step_audit, realtime_replay_request,
                          resolve_vision_publication_limit, step_fast_policy, task_fast_policy_options,
                          vision_publication_budget_basis, vision_workspace)
from .model_trace import capture_image_reference, referenced_image_assets
from .evaluation_identity import (
    CODEX_ACTION_METADATA_KEYS, build_evaluation_identity, codex_action_metadata,
    identity_suffix, matching_resume_key, resolved_agent_name,
)


_trajectory_io = importlib.import_module('agent_ark.ark_eval.trajectory_io')
TrajectoryJsonlWriter = _trajectory_io.TrajectoryJsonlWriter
build_eval_trajectory_record = _trajectory_io.build_eval_trajectory_record
count_history_prefix_attempts = _trajectory_io.count_history_prefix_attempts
history_snapshot_from_record = _trajectory_io.history_snapshot_from_record
load_trajectory_record = _trajectory_io.load_trajectory_record
target_attempt_index_from_record = _trajectory_io.target_attempt_index_from_record


_MAX_GROUP_SEED = 2**31 - 2
_DEFAULT_CODEX_DISABLED_MCP_SERVERS = ('node_repl', 'unityMCP')
ResumeKey = Tuple[str, ...]


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ('1', 'true', 'yes', 'y', 'on'):
            return True
        if lowered in ('0', 'false', 'no', 'n', 'off'):
            return False
    return bool(default)


def _normalize_codex_reasoning_effort(value: Any) -> Optional[str]:
    return normalize_codex_reasoning_effort(value)


def _normalize_codex_thread_mode(value: Any) -> str:
    if value in (None, ''):
        return 'per_agent'
    normalized = str(value).strip().lower()
    allowed = {'per_agent', 'per_turn'}
    if normalized not in allowed:
        raise ValueError("Codex thread_mode must be 'per_agent' or 'per_turn'")
    return normalized


def _normalize_codex_context_mode(value: Any) -> str:
    if value in (None, ''):
        return 'lean'
    normalized = str(value).strip().lower()
    allowed = {'default', 'lean'}
    if normalized == 'auto':
        raise ValueError('Codex codex_context_mode=auto requires planned evaluation cases')
    if normalized not in allowed:
        raise ValueError("Codex codex_context_mode must be 'default' or 'lean'")
    return normalized


def resolve_eval_model_contexts(
    model_cfgs: List[Dict[str, Any]], cases: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve an explicitly automatic Codex context before runtime and resume planning."""
    resolved = []
    for model_cfg in model_cfgs:
        if (not isinstance(model_cfg, dict)
                or str(model_cfg.get('codex_context_mode', '')).strip().lower() != 'auto'):
            resolved.append(model_cfg)
            continue
        if resolved_agent_name(model_cfg) != 'codex':
            raise ValueError('codex_context_mode=auto requires CodexAgent')
        if any(key in model_cfg for key in ('sandbox', 'codex_sandbox', 'cwd')):
            raise ValueError('codex_context_mode=auto selects the sandbox and workspace; omit sandbox, codex_sandbox and cwd')
        programs = []
        for case in cases:
            policy = case.get('fast_policy_eval', {})
            if not isinstance(policy, dict):
                raise ValueError('codex_context_mode=auto requires planned fast_policy_eval mappings')
            program = policy.get('vision_program')
            if program is not None and not isinstance(program, dict):
                raise ValueError('codex_context_mode=auto requires planned vision_program mappings')
            programs.append(program)
        program_flags = {bool(program) for program in programs}
        if len(program_flags) != 1:
            raise ValueError('codex_context_mode=auto requires planned cases with the same vision_program enablement')
        program = program_flags.pop()
        if program:
            if any(config.get('execution_profile') != 'local_experimental' for config in programs):
                raise ValueError('codex_context_mode=auto requires authorized local_experimental vision_program cases')
            if (_normalize_codex_thread_mode(model_cfg.get('thread_mode')) != 'per_agent'
                    or _normalize_player_feedback_cfg(model_cfg.get('player_feedback'))['enabled']):
                raise ValueError('codex_context_mode=auto with vision_program requires thread_mode=per_agent and no player_feedback')
        resolved.append(dict(model_cfg, codex_context_mode='default' if program else 'lean',
                             sandbox='workspace_write' if program else 'read_only'))
    return resolved


def _normalize_codex_disabled_mcp_servers(value: Any) -> List[str]:
    if value is None:
        return list(_DEFAULT_CODEX_DISABLED_MCP_SERVERS)
    if not isinstance(value, (list, tuple)):
        raise ValueError('Codex codex_disabled_mcp_servers must be a list')
    out: List[str] = []
    for raw_name in value:
        name = str(raw_name or '').strip()
        if name and name not in out:
            out.append(name)
    return out


def _normalize_player_feedback_cfg(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        out = dict(value)
        out['enabled'] = _coerce_bool(out.get('enabled', False), default=False)
        return out
    return {'enabled': _coerce_bool(value, default=False)}


def _validate_transition_review(model_cfg: Dict[str, Any], feedback_cfg: Dict[str, Any]) -> None:
    review = feedback_cfg.get('transition_review', False)
    if type(review) is not bool:
        raise ValueError('player_feedback.transition_review must be boolean')
    if not review:
        return
    if not feedback_cfg['enabled']:
        raise ValueError('player_feedback.transition_review requires player_feedback.enabled=true')
    provider = str(model_cfg.get('provider', 'auto') or 'auto').strip().lower()
    agent_type = str(model_cfg.get('agent_type', '') or '').strip().lower()
    if provider != 'codex' or agent_type != 'simple':
        raise ValueError('player_feedback.transition_review requires provider: codex and agent_type: simple')
    simple_cfg = model_cfg.get('simple_agent', {})
    tools = simple_cfg.get('tools', {}) if isinstance(simple_cfg, dict) else {}
    if not isinstance(tools, dict) or tools.get('enabled') is not True:
        raise ValueError('player_feedback.transition_review requires simple_agent.tools.enabled=true')


def validate_player_feedback_eval_contract(
    model_cfgs: List[Dict[str, Any]],
    eval_cfg: Dict[str, Any],
    hooks_cfg: Dict[str, Any] | None = None,
) -> None:
    feedback_cfgs = []
    for model_cfg in model_cfgs or []:
        if isinstance(model_cfg, dict):
            feedback_cfg = _normalize_player_feedback_cfg(model_cfg.get('player_feedback'))
            _validate_transition_review(model_cfg, feedback_cfg)
            feedback_cfgs.append(feedback_cfg)
    if not any(feedback_cfg['enabled'] for feedback_cfg in feedback_cfgs):
        return

    hooks_cfg = dict(hooks_cfg or {})
    human_cfg = hooks_cfg.get('human_interaction', {}) if isinstance(hooks_cfg.get('human_interaction', {}), dict) else {}
    if _coerce_bool(human_cfg.get('enabled', False), default=False):
        raise ValueError('Codex player_feedback cannot run while hooks.human_interaction.enabled=true')

    save_cfg = eval_cfg.get('trajectory_save', {}) if isinstance(eval_cfg.get('trajectory_save', {}), dict) else {}
    if not _coerce_bool(save_cfg.get('enabled', False), default=False):
        raise ValueError('Codex player_feedback requires eval.trajectory_save.enabled=true')
    condition = str(save_cfg.get('condition', '') or '').strip().lower()
    if condition not in ('all', 'always'):
        raise ValueError('Codex player_feedback requires eval.trajectory_save.condition: all')
    observation_modality = str(
        eval_cfg.get('player_observation_modality', 'multimodal') or 'multimodal'
    ).strip().lower()
    if observation_modality not in ('multimodal', 'text'):
        raise ValueError(
            'Codex player_feedback requires eval.player_observation_modality '
            'to be multimodal or text'
        )
    if observation_modality != 'multimodal' and any(cfg.get('transition_review') for cfg in feedback_cfgs):
        raise ValueError('player_feedback.transition_review requires eval.player_observation_modality: multimodal')
    if (
        observation_modality == 'multimodal'
        and not _coerce_bool(save_cfg.get('include_images', True), default=True)
    ):
        raise ValueError(
            'Codex multimodal player_feedback requires '
            'eval.trajectory_save.include_images=true'
        )
    if not str(save_cfg.get('output_path', '') or '').strip():
        raise ValueError('Codex player_feedback requires eval.trajectory_save.output_path')


def validate_command_workspaces(cases: List[Dict[str, Any]], model_cfgs: List[Dict[str, Any]]) -> set[int]:
    """Check the full job matrix before resume filtering. Return configured profile indices."""
    fixed = []
    parents = []
    profiled = set()
    for index, model in enumerate(model_cfgs):
        if not isinstance(model, dict) or resolved_agent_name(model) != 'simple':
            continue
        simple = model.get('simple_agent')
        tools = simple.get('tools') if isinstance(simple, dict) else None
        if not isinstance(tools, dict):
            continue
        if tools.get('enabled') and tools.get('workspace_parent'):
            parents.append(tools['workspace_parent'])
        command = tools.get('command')
        if not isinstance(command, dict) or command.get('enabled') is not True:
            continue
        if 'profile' not in command:
            parents.append(None)
            continue
        from agent_ark.agent.simple_agent.command import CommandConfig

        profile = CommandConfig.from_mapping(command).profile
        profiled.add(index)
        if profile.package_policy == 'online' and any(
                ((case.get('fast_policy_eval') or {}).get('vision_program') or {}).get('python_environment')
                for case in cases):
            raise ValueError('vision_program.python_environment requires offline packages. Remove the online policy.')
        if profile.workspace is not None:
            fixed.append(profile.workspace.resolve(strict=True))
        else:
            parents.append(profile.workspace_parent)

    if not fixed:
        return profiled
    if len(cases) != 1:
        raise ValueError('A fixed command profile.workspace requires a single case. Use workspace_parent for batches.')
    if (cases[0].get('fast_policy_eval') or {}).get('vision_program'):
        raise ValueError('vision_program requires a private case workspace. Use profile.workspace_parent instead.')
    # A fresh child of a common parent is fine, but never create one inside
    # another job's writable directory or nest two caller-owned directories.
    private_parents = [Path(parent or gettempdir()).resolve() for parent in parents]
    for index, root in enumerate(fixed):
        if (any(root.is_relative_to(other) or other.is_relative_to(root) for other in fixed[:index])
                or any(parent.is_relative_to(root) for parent in private_parents)):
            raise ValueError('Command workspaces must be disjoint. Do not share or nest workspaces across jobs.')
    return profiled


def _expand_env_vars(value: str) -> str:
    expanded = str(value)
    for _ in range(3):
        next_value = os.path.expandvars(expanded)
        if next_value == expanded:
            break
        expanded = next_value
    return os.path.expanduser(expanded)


def _expand_env_vars_in_obj(value: Any) -> Any:
    if isinstance(value, str):
        return _expand_env_vars(value)
    if isinstance(value, dict):
        return {key: _expand_env_vars_in_obj(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars_in_obj(item) for item in value]
    return value


def normalize_eval_env_paths(env_cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(_expand_env_vars_in_obj(env_cfg or {}))
    out['env_path'] = _normalize_optional_path(out.get('env_path', None))

    mod_path = _normalize_optional_path(out.get('mod_path', None))
    sandbox_cfg = out.get('runtime_sandbox', {}) if isinstance(out, dict) else {}
    sandbox_enabled = _coerce_bool(
        sandbox_cfg.get('enabled', False) if isinstance(sandbox_cfg, dict) else False,
        default=False,
    )

    if sandbox_enabled:
        out['mod_path'] = mod_path
    else:
        out['mod_path'] = _resolve_cli_mod_path(mod_path, out.get('env_path', None))
    return out


def load_eval_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f'Config not found: {config_path}')

    suffix = path.suffix.lower()
    if suffix in ('.yaml', '.yml'):
        if yaml is None:
            raise RuntimeError('PyYAML is required for .yaml config files')
        with path.open('r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
    elif suffix == '.json':
        with path.open('r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        raise ValueError('Config must be .yaml/.yml/.json')

    if not isinstance(data, dict):
        raise ValueError('Evaluation config root must be a mapping/object')

    cfg = dict(data)

    env_cfg = dict(cfg.get('env_cfg', {}) or {})
    env_cfg_overrides = dict(env_cfg.get('env_config_overrides', {}) or {})
    env_cfg_overrides.setdefault('num_parallel_envs', 1)
    env_cfg['env_config_overrides'] = env_cfg_overrides
    env_cfg = normalize_eval_env_paths(env_cfg)
    cfg['env_cfg'] = env_cfg

    eval_cfg = dict(cfg.get('eval', {}) or {})
    if 'max_turns' in eval_cfg:
        raise ValueError(
            'eval.max_turns has been removed. Rollout step budget is now derived from '
            'env_cfg.env_config_overrides.max_attempts and the task runtime max_steps_per_attempt '
            'and no legacy step-limit aliases are accepted.'
        )
    return cfg


def _to_jsonable(value: Any):
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(type(value).__name__)


def _truncate_text(text: Any, max_len: int = 500) -> str:
    if not isinstance(text, str):
        text = '' if text is None else str(text)
    if len(text) <= max_len:
        return text
    return text[:max_len] + '...[truncated]'


def _message_text_preview(content: Any, max_len: int = 2000) -> str:
    if isinstance(content, str):
        return _truncate_text(content, max_len=max_len)
    if isinstance(content, list):
        text_parts: List[str] = []
        image_count = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get('type') == 'text' and part.get('text'):
                text_parts.append(str(part.get('text')))
            elif part.get('type') in ('image', 'image_url'):
                image_count += 1
        merged = '\n'.join(text_parts)
        if image_count > 0:
            suffix = f'\n[image_parts={image_count}]'
            merged = merged + suffix if merged else suffix.lstrip()
        return _truncate_text(merged, max_len=max_len)
    return _truncate_text(content, max_len=max_len)


def summarize_obs(unity_id: int, obs_dict: Dict[str, Any]) -> Dict[str, Any]:
    history = obs_dict.get('history', []) if isinstance(obs_dict, dict) else []
    messages = obs_dict.get('messages', []) if isinstance(obs_dict, dict) else []
    history_attempt_count = len(history) if isinstance(history, list) else 0
    history_attempt_step_counts = [
        len(ep) if isinstance(ep, list) else 0
        for ep in (history[:5] if isinstance(history, list) else [])
    ]

    summary: Dict[str, Any] = {
        'unity_id': int(unity_id),
        'step_msg': _truncate_text(obs_dict.get('step_msg', '') if isinstance(obs_dict, dict) else '', max_len=2000),
        'history_attempt_count': history_attempt_count,
        'history_attempt_step_counts': history_attempt_step_counts,
        'history_episode_count': history_attempt_count,
        'history_step_counts': history_attempt_step_counts,
    }

    if isinstance(messages, list):
        preview_msgs = list(messages[:2])
        if len(messages) > 2:
            tail = messages[-2:]
            for msg in tail:
                if msg not in preview_msgs:
                    preview_msgs.append(msg)
        summary['message_count'] = len(messages)
        summary['message_roles'] = [msg.get('role') for msg in messages if isinstance(msg, dict)]
        summary['messages'] = [
            {
                'role': msg.get('role'),
                'text_preview': _message_text_preview(msg.get('content'), max_len=2000),
            }
            for msg in preview_msgs
            if isinstance(msg, dict)
        ]
    else:
        summary['message_count'] = 0
        summary['message_roles'] = []
        summary['messages'] = []

    return summary


def summarize_seed_fields(
    initial_env_cfg: Dict[str, Any] | None,
    final_env_cfg: Dict[str, Any] | None,
    requested_group_seed: int,
) -> Dict[str, Any]:
    initial_cfg = dict(initial_env_cfg or {})
    final_cfg = dict(final_env_cfg or {})

    rollout_group_seed = final_cfg.get(
        'rollout_group_seed',
        initial_cfg.get('rollout_group_seed', requested_group_seed),
    )
    initial_attempt_group_seed = initial_cfg.get(
        'attempt_group_seed',
        initial_cfg.get('group_seed', rollout_group_seed),
    )
    final_attempt_group_seed = final_cfg.get(
        'attempt_group_seed',
        final_cfg.get('group_seed', initial_attempt_group_seed),
    )

    attempt_group_seed_history = final_cfg.get(
        'attempt_group_seed_history',
        initial_cfg.get('attempt_group_seed_history', []),
    )
    if not isinstance(attempt_group_seed_history, list):
        attempt_group_seed_history = []

    return {
        'actual_group_seed': rollout_group_seed,
        'actual_rollout_group_seed': rollout_group_seed,
        'initial_attempt_group_seed': initial_attempt_group_seed,
        'final_attempt_group_seed': final_attempt_group_seed,
        'attempt_group_seed_history': attempt_group_seed_history,
        'reroll_group_seed_on_same_task': bool(
            final_cfg.get(
                'reroll_group_seed_on_same_task',
                initial_cfg.get('reroll_group_seed_on_same_task', False),
            )
        ),
    }


def _resolve_eval_env_config(env_cfg: Dict[str, Any]) -> Dict[str, Any]:
    info_mgr = EnvInfoManager(dict(env_cfg or {}))
    base_env_config = info_mgr._read_base_env_config()
    if not isinstance(base_env_config, dict):
        base_env_config = {}

    overrides = (env_cfg or {}).get('env_config_overrides', None)
    if isinstance(overrides, dict) and overrides:
        base_env_config = EnvInfoManager._apply_env_config_overrides(base_env_config, overrides)
    return base_env_config


def _eval_env_uses_task_store(env_cfg: Dict[str, Any]) -> bool:
    return EnvInfoManager._uses_task_store(_resolve_eval_env_config(env_cfg))


def _default_prefab_task_name(env_cfg: Dict[str, Any]) -> str:
    resolved_env_config = _resolve_eval_env_config(env_cfg)
    return str(resolved_env_config.get('task_name') or 'prefab').strip() or 'prefab'


def _coerce_eval_group_seed(value: Any, *, context: str) -> int:
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{context} must be an integer group_seed') from exc

    if seed < 1 or seed > _MAX_GROUP_SEED:
        raise ValueError(f'{context} must be in [1, {_MAX_GROUP_SEED}], got {seed}')
    return seed


def _expand_group_seed_mapping(seed_cfg: Dict[str, Any], *, context: str) -> List[int]:
    start_value = seed_cfg.get('start', seed_cfg.get('from', None))
    end_value = seed_cfg.get('end', seed_cfg.get('to', None))
    if start_value is None or end_value is None:
        raise ValueError(f'{context} must include start/end')

    start = _coerce_eval_group_seed(start_value, context=f'{context}.start')
    end = _coerce_eval_group_seed(end_value, context=f'{context}.end')
    try:
        step = int(seed_cfg.get('step', 1))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{context}.step must be an integer') from exc

    if step == 0:
        raise ValueError(f'{context}.step must not be 0')
    if start < end and step < 0:
        raise ValueError(f'{context}.step must be positive when start < end')
    if start > end and step > 0:
        raise ValueError(f'{context}.step must be negative when start > end')

    stop = end + (1 if step > 0 else -1)
    return [
        _coerce_eval_group_seed(seed, context=f'{context} range')
        for seed in range(start, stop, step)
    ]


def expand_eval_group_seeds(eval_cfg: Dict[str, Any]) -> List[int]:
    if 'group_seeds' not in (eval_cfg or {}):
        return []

    raw_group_seeds = eval_cfg.get('group_seeds', None)
    if raw_group_seeds is None or raw_group_seeds == '':
        return []

    if isinstance(raw_group_seeds, dict):
        return _expand_group_seed_mapping(raw_group_seeds, context='eval.group_seeds')

    if isinstance(raw_group_seeds, (list, tuple)):
        seeds: List[int] = []
        for index, seed_item in enumerate(raw_group_seeds):
            context = f'eval.group_seeds[{index}]'
            if isinstance(seed_item, dict):
                seeds.extend(_expand_group_seed_mapping(seed_item, context=context))
            else:
                seeds.append(_coerce_eval_group_seed(seed_item, context=context))
        return seeds

    return [_coerce_eval_group_seed(raw_group_seeds, context='eval.group_seeds')]


def _case_id_task_slug(task_name: str) -> str:
    slug = ''.join(
        char if char.isalnum() or char in ('-', '_') else '-'
        for char in str(task_name or '').strip()
    ).strip('-')
    return slug or 'task'


def _task_info_available_names(task_infos: List[Dict[str, Any]]) -> List[str]:
    names: List[str] = []
    for info in task_infos:
        folder_name = str(info.get('folder_name') or '').strip()
        if folder_name:
            names.append(folder_name)
        for alias in info.get('aliases') or []:
            alias_text = str(alias or '').strip()
            if alias_text:
                names.append(alias_text)
    return sorted(set(names))


def _selected_task_fast_policy_options(
    env_cfg: Dict[str, Any], eval_cfg: Dict[str, Any], task_name: str,
    task_infos: List[Dict[str, Any]], *, uses_task_store: bool,
) -> Dict[str, Any]:
    """Resolve an opt-in task default without resetting or writing the environment."""
    sandbox = env_cfg.get('runtime_sandbox') or {}
    sandbox_has_template = (
        isinstance(sandbox, dict)
        and _coerce_bool(sandbox.get('enabled', False), default=False)
        and (env_cfg.get('env_path') or sandbox.get('template_root') or sandbox.get('template_env_path'))
    )
    if not env_cfg.get('mod_path') and not sandbox_has_template:
        return eval_fast_policy_options(eval_cfg, env_cfg)

    manager = EnvInfoManager(dict(env_cfg))
    if uses_task_store:
        manager.task_list = task_infos
        folder = manager._resolve_task_info(task_name)['folder_name']
        task_path = os.path.join(manager.task_store_path, folder, 'cfg')
        task_config = manager._read_yaml(task_path, 'task_config.yaml')
        if task_config is None:
            task_config = manager._read_config(task_path, 'task_config.json') or {}
    else:
        _, task_config = manager._find_prefab_task_config(task_name)

    task_eval = task_config.get('eval') if isinstance(task_config, dict) else None
    has_task_default = isinstance(task_eval, dict) and 'fast_policy' in task_eval
    if not has_task_default:
        # Tasks without a declaration keep their existing options and identity.
        options = eval_fast_policy_options(eval_cfg, env_cfg)
        program = options.get('fast_policy_eval', {}).get('vision_program', {})
        if program.get('max_unique_publications') != 'auto':
            return options

    active = manager._read_base_env_config()
    runtime = manager._read_clean_base_env_config(active)
    if not uses_task_store or runtime.get('override_by_task', True):
        runtime = manager._overlay_env_with_task_config(runtime, task_config)
    runtime = manager._merge_python_only_task_config(runtime, task_config)
    overrides = env_cfg.get('env_config_overrides')
    if isinstance(overrides, dict):
        runtime = manager._apply_env_config_overrides(runtime, overrides)

    if has_task_default:
        options = task_fast_policy_options(eval_cfg, task_eval, runtime, task_name=task_name)
    program = options.get('fast_policy_eval', {}).get('vision_program', {})
    if program.get('max_unique_publications') == 'auto':
        options['fast_policy_eval']['publication_budget_basis'] = vision_publication_budget_basis(
            runtime, env_cfg, resolved=True)
    return options


def build_eval_cases(env_cfg: Dict[str, Any], eval_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    replay_options = {}
    if 'record_realtime_replay' in eval_cfg:
        if not isinstance(eval_cfg['record_realtime_replay'], bool):
            raise ValueError('eval.record_realtime_replay must be boolean')
        replay_options['record_realtime_replay'] = eval_cfg['record_realtime_replay']
    uses_task_store = _eval_env_uses_task_store(env_cfg)
    task_infos = []
    available_task_names: List[str] = []
    if uses_task_store:
        task_infos = EnvInfoManager.get_task_list(env_cfg['mod_path'])
        available_task_names = _task_info_available_names(task_infos)

    rng = random.Random(int(eval_cfg.get('global_seed', 12345)))
    fixed_env_id = eval_cfg.get('fixed_env_id', 0)
    cases_cfg = eval_cfg.get('cases', []) or []

    cases: List[Dict[str, Any]] = []
    if cases_cfg:
        task_names_in_cases = set()
        for idx, case_cfg in enumerate(cases_cfg):
            if not isinstance(case_cfg, dict):
                raise ValueError(f'eval.cases[{idx}] must be an object')

            task_name = str(case_cfg.get('task_name', '')).strip()
            if not task_name:
                raise ValueError(f'eval.cases[{idx}] is missing task_name')
            if uses_task_store and task_name not in available_task_names:
                raise ValueError(
                    f"Unknown task_name={task_name!r} in eval.cases[{idx}]. "
                    f"Available tasks: {available_task_names}"
                )
            task_names_in_cases.add(task_name)

            group_seed = case_cfg.get('group_seed', None)
            if group_seed is None:
                group_seed = int(rng.randint(1, _MAX_GROUP_SEED))
            group_seed = _coerce_eval_group_seed(group_seed, context=f'eval.cases[{idx}].group_seed')

            env_id = case_cfg.get('env_id', fixed_env_id)
            case_id = str(case_cfg.get('case_id', f'case-{idx:04d}'))

            case = {
                'case_id': case_id,
                'task_name': task_name,
                'group_seed': group_seed,
                **replay_options,
            }
            if env_id is not None:
                case['env_id'] = int(env_id)
            for optional_field in (
                'trajectory_ref',
                'trajectory_path',
                'trajectory_id',
                'trajectory_index',
                'trajectory_prefix_attempts',
                'history_snapshot',
                'start_attempt_index',
                'max_attempts',
            ):
                if optional_field in case_cfg:
                    case[optional_field] = deepcopy(case_cfg[optional_field])
            if 'record_realtime_replay' in case_cfg:
                enabled = case_cfg['record_realtime_replay']
                if not isinstance(enabled, bool):
                    raise ValueError(f'eval.cases[{idx}].record_realtime_replay must be boolean')
                case['record_realtime_replay'] = enabled
            cases.append(case)

        if len(task_names_in_cases) > 1:
            raise ValueError(
                'Evaluation now expects exactly one task per run. '
                f'Got multiple task_names in eval.cases: {sorted(task_names_in_cases)}'
            )
        fast_policy_options = _selected_task_fast_policy_options(
            env_cfg, eval_cfg, cases[0]['task_name'], task_infos, uses_task_store=uses_task_store,
        )
        return [dict(case, **fast_policy_options) for case in cases]

    requested_task_names = [str(t).strip() for t in (eval_cfg.get('task_names', []) or []) if str(t).strip()]
    if not requested_task_names:
        if uses_task_store:
            raise ValueError(
                'Evaluation now expects exactly one task per run. '
                'Set eval.task_names to a single task_name, or provide eval.cases for one task.'
            )
        requested_task_names = [_default_prefab_task_name(env_cfg)]

    invalid = sorted(set(requested_task_names) - set(available_task_names)) if uses_task_store else []
    if invalid:
        raise ValueError(f'Unknown task_names in eval.task_names: {invalid}')

    candidate_task_names = list(dict.fromkeys(requested_task_names))
    if len(candidate_task_names) != 1:
        raise ValueError(
            'Evaluation now expects exactly one task per run. '
            f'Got eval.task_names={candidate_task_names}'
        )

    task_name = candidate_task_names[0]
    fast_policy_options = _selected_task_fast_policy_options(
        env_cfg, eval_cfg, task_name, task_infos, uses_task_store=uses_task_store,
    )
    group_seeds = expand_eval_group_seeds(eval_cfg)
    if group_seeds:
        task_slug = _case_id_task_slug(task_name)
        for group_seed in group_seeds:
            case = {
                'case_id': f'{task_slug}-seed-{group_seed:04d}',
                'task_name': task_name,
                'group_seed': group_seed,
                **fast_policy_options,
                **replay_options,
            }
            if fixed_env_id is not None:
                case['env_id'] = int(fixed_env_id)
            cases.append(case)
        return cases

    for idx in range(int(eval_cfg.get('num_cases', 1))):
        case = {
            'case_id': f'case-{idx:04d}',
            'task_name': task_name,
            'group_seed': int(rng.randint(1, _MAX_GROUP_SEED)),
            **fast_policy_options,
            **replay_options,
        }
        if fixed_env_id is not None:
            case['env_id'] = int(fixed_env_id)
        cases.append(case)
    return cases


def _hook_visualization_limits(hooks_cfg: Dict[str, Any]) -> Dict[str, int]:
    visualization_cfg = hooks_cfg.get('visualization', {}) if isinstance(hooks_cfg.get('visualization', {}), dict) else {}
    return {
        'text_max_chars': int(visualization_cfg.get('text_max_chars', 6000) or 6000),
        'max_images_per_observation': int(visualization_cfg.get('max_images_per_observation', 4) or 4),
    }


def _hook_keep_open_on_end(hooks_cfg: Dict[str, Any] | None) -> bool:
    hooks_cfg = dict(hooks_cfg or {})
    visualization_cfg = hooks_cfg.get('visualization', {}) if isinstance(hooks_cfg.get('visualization', {}), dict) else {}
    return _coerce_bool(visualization_cfg.get('keep_open_on_end', False), default=False)


def build_eval_hook_manager(hooks_cfg: Dict[str, Any]) -> tuple[HookManager, HumanActionBroker | None]:
    hooks_cfg = dict(hooks_cfg or {})
    visualization_cfg = hooks_cfg.get('visualization', {}) if isinstance(hooks_cfg.get('visualization', {}), dict) else {}
    human_cfg = hooks_cfg.get('human_interaction', {}) if isinstance(hooks_cfg.get('human_interaction', {}), dict) else {}

    visualization_enabled = _coerce_bool(visualization_cfg.get('enabled', False), default=False)
    human_enabled = _coerce_bool(human_cfg.get('enabled', False), default=False)
    manager = HookManager()
    action_broker = HumanActionBroker() if human_enabled else None

    if visualization_enabled or human_enabled:
        viewer = LocalViewerHook(
            host=str(visualization_cfg.get('host', '127.0.0.1') or '127.0.0.1'),
            port=int(visualization_cfg.get('port', 18181) or 18181),
            event_buffer_size=int(visualization_cfg.get('event_buffer_size', 500) or 500),
            open_browser=human_enabled or _coerce_bool(visualization_cfg.get('open_browser', False), default=False),
            action_broker=action_broker,
        )
        manager.add_hook(viewer)
        if action_broker is None:
            action_broker = viewer.action_broker
    return manager, action_broker


def build_model_runtimes(
    model_cfgs: List[Dict[str, Any]],
    *,
    hooks_cfg: Dict[str, Any] | None = None,
    hook_manager: HookManager | None = None,
    action_broker: HumanActionBroker | None = None,
) -> List[Dict[str, Any]]:
    hooks_cfg = dict(hooks_cfg or {})
    human_cfg = hooks_cfg.get('human_interaction', {}) if isinstance(hooks_cfg.get('human_interaction', {}), dict) else {}
    if _coerce_bool(human_cfg.get('enabled', False), default=False):
        if any(
            isinstance(model_cfg, dict)
            and _normalize_player_feedback_cfg(model_cfg.get('player_feedback', None)).get('enabled', False)
            for model_cfg in model_cfgs
        ):
            raise ValueError('Codex player_feedback cannot run while hooks.human_interaction.enabled=true')
        limits = _hook_visualization_limits(hooks_cfg)
        agent = HumanInteractiveAgent(
            name=str(human_cfg.get('name', 'human-local') or 'human-local'),
            action_broker=action_broker,
            hooks=hook_manager,
            timeout_s=human_cfg.get('timeout_s', None),
            text_max_chars=limits['text_max_chars'],
            max_images_per_observation=limits['max_images_per_observation'],
        )
        return [{
            'name': agent.name,
            'model': 'human',
            'provider': 'human',
            'base_url': None,
            'api_key_env': None,
            'temperature': None,
            'agent': agent,
            'human_interaction': True,
        }]

    runtimes: List[Dict[str, Any]] = []
    for idx, model_cfg in enumerate(model_cfgs):
        if not isinstance(model_cfg, dict):
            raise ValueError(f'models[{idx}] must be an object')

        provider = str(model_cfg.get('provider', 'auto')).strip().lower() or 'auto'
        agent_spec = resolve_agent_type(model_cfg)
        codex_metadata = codex_action_metadata(model_cfg)
        if agent_spec.backend == 'codex':
            provider = 'codex'
        model_name = str(model_cfg.get('name', f'model-{idx:02d}')).strip()
        model_id = str(model_cfg.get('model', '')).strip()
        if not model_id and provider == 'codex':
            model_id = 'gpt-6.1-sol'
        if not model_id:
            raise ValueError(f'models[{idx}] is missing model')

        base_url = model_cfg.get('base_url', None)
        player_feedback_cfg = _normalize_player_feedback_cfg(model_cfg.get('player_feedback', None))
        _validate_transition_review(model_cfg, player_feedback_cfg)
        if player_feedback_cfg.get('enabled', False) and provider != 'codex':
            raise ValueError('player_feedback is currently supported only with provider: codex')
        if provider == 'codex' and agent_spec.name == 'simple':
            if player_feedback_cfg['enabled'] and not player_feedback_cfg.get('transition_review', False):
                raise ValueError('SimpleAgent Codex backend does not implement CodexAgent player_feedback')
            if model_cfg.get('cwd', None) not in (None, ''):
                raise ValueError('SimpleAgent Codex backend requires an isolated empty cwd')
            timeout_s = model_cfg.get('timeout_s', model_cfg.get('request_timeout_s', 600.0))
            timeout_s = None if timeout_s is None else float(timeout_s)
            reasoning_effort = _normalize_codex_reasoning_effort(
                model_cfg.get('reasoning_effort', model_cfg.get('effort', 'medium')))
            max_completion_tokens = APIAgent._normalize_max_completion_tokens(
                model_cfg.get('max_completion_tokens', 30000))
            agent = agent_spec.load_class()(
                name=model_name, model=model_id, provider='codex', temperature=None,
                timeout_s=timeout_s, max_retries=0, reasoning_effort=reasoning_effort,
                max_completion_tokens=max_completion_tokens,
                codex_bin=model_cfg.get('codex_bin', None),
                **agent_constructor_options(agent_spec, model_cfg))
            runtimes.append({
                'name': model_name, 'model': model_id, 'provider': 'codex',
                'agent_type': 'simple', 'base_url': None, 'api_key_env': None,
                'temperature': None, 'timeout_s': timeout_s, 'max_retries': 0,
                'max_completion_tokens': max_completion_tokens,
                'max_output_tokens_supported': False,
                'reasoning_effort': reasoning_effort, 'thread_mode': 'per_model_request',
                'codex_context_mode': 'isolated', 'player_feedback': player_feedback_cfg,
                'agent': agent,
            })
            continue
        if provider == 'codex':
            timeout_s = model_cfg.get('timeout_s', model_cfg.get('request_timeout_s', 600.0))
            if timeout_s is not None:
                timeout_s = float(timeout_s)
            sandbox = str(model_cfg.get('sandbox', model_cfg.get('codex_sandbox', 'read_only')) or 'read_only')
            reasoning_effort = _normalize_codex_reasoning_effort(
                model_cfg.get('reasoning_effort', model_cfg.get('effort', 'medium'))
            )
            thread_mode = _normalize_codex_thread_mode(model_cfg.get('thread_mode', None))
            context_mode = _normalize_codex_context_mode(
                model_cfg.get('codex_context_mode', None)
            )
            disabled_mcp_servers = _normalize_codex_disabled_mcp_servers(
                model_cfg.get('codex_disabled_mcp_servers', None)
            )
            player_feedback_enabled = bool(player_feedback_cfg.get('enabled', False))
            if player_feedback_enabled and thread_mode != 'per_agent':
                raise ValueError("Codex player_feedback requires thread_mode: per_agent")
            if player_feedback_enabled and sandbox.strip().lower().replace('-', '_') != 'read_only':
                raise ValueError("Codex player_feedback requires sandbox: read_only")
            if (
                player_feedback_enabled or context_mode == 'lean'
            ) and model_cfg.get('cwd', None) not in (None, ''):
                raise ValueError(
                    "Codex lean/player_feedback mode uses an isolated cwd; "
                    "remove the explicit model cwd"
                )
            agent_class = CodexAgent if agent_spec.name == 'codex' else agent_spec.load_class()
            # The live default is materialized as native metadata; explicit
            # legacy remains metadata-absent to preserve its historical hash.
            codex_kwargs = {}
            if agent_spec.name == 'codex':
                codex_kwargs['action_transport'] = codex_metadata.get('codex_action_transport', 'legacy')
                codex_kwargs['interaction_mode'] = codex_metadata.get('codex_interaction_mode', 'single_step')
                if 'codex_windows_sandbox' in codex_metadata:
                    codex_kwargs['windows_sandbox'] = codex_metadata['codex_windows_sandbox']
            if 'codex_model_provider' in codex_metadata:
                codex_kwargs['model_provider'] = codex_metadata['codex_model_provider']
            agent = agent_class(
                name=model_name,
                model=model_id,
                sandbox=sandbox,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
                codex_bin=model_cfg.get('codex_bin', None),
                cwd=model_cfg.get('cwd', None),
                thread_mode=thread_mode,
                context_mode=context_mode,
                lean_disabled_mcp_servers=disabled_mcp_servers,
                black_box_playtest=player_feedback_enabled,
                isolated_cwd=(player_feedback_enabled or context_mode == 'lean'),
                **codex_kwargs,
                **agent_constructor_options(agent_spec, model_cfg),
            )
            runtimes.append({
                'name': model_name,
                'model': model_id,
                'provider': provider,
                'base_url': None,
                'api_key_env': None,
                'temperature': None,
                'timeout_s': timeout_s,
                'reasoning_effort': reasoning_effort,
                'sandbox': sandbox,
                'thread_mode': thread_mode,
                'codex_context_mode': context_mode,
                'codex_disabled_mcp_servers': (
                    list(disabled_mcp_servers) if context_mode == 'lean' else []
                ),
                **codex_metadata,
                'player_feedback': player_feedback_cfg,
                'agent': agent,
                **({'agent_type': agent_spec.name} if 'agent_type' in model_cfg else {}),
            })
            continue

        api_key = model_cfg.get('api_key', None)
        api_key_env = str(model_cfg.get('api_key_env', '')).strip() or None
        if api_key is None and api_key_env is not None:
            api_key = os.getenv(api_key_env)
            if not api_key:
                raise ValueError(f'models[{idx}] expects env var {api_key_env}, but it is not set')

        raw_temperature = model_cfg.get('temperature', 0.2)
        temperature = None if raw_temperature is None else float(raw_temperature)
        timeout_s = model_cfg.get('timeout_s', model_cfg.get('request_timeout_s', 180.0))
        if timeout_s is not None:
            timeout_s = float(timeout_s)
        max_retries = int(model_cfg.get('max_retries', 0 if agent_spec.name == 'simple' else 2))
        max_completion_tokens = APIAgent._normalize_max_completion_tokens(
            model_cfg.get('max_completion_tokens', 30000)
        )
        agent_class = APIAgent if agent_spec.name == 'api' else agent_spec.load_class()
        agent = agent_class(
            name=model_name,
            api_key=api_key,
            base_url=base_url,
            model=model_id,
            temperature=temperature,
            provider=provider,
            timeout_s=timeout_s,
            max_retries=max_retries,
            thinking=model_cfg.get('thinking', None),
            reasoning_effort=model_cfg.get('reasoning_effort', None),
            max_completion_tokens=max_completion_tokens,
            **agent_constructor_options(agent_spec, model_cfg),
        )
        thinking = (
            {'type': agent.thinking_type}
            if agent.thinking_type is not None
            else None
        )
        runtimes.append({
            'name': model_name,
            'model': model_id,
            'provider': provider,
            'base_url': base_url,
            'api_key_env': api_key_env,
            'temperature': temperature,
            'timeout_s': timeout_s,
            'max_retries': max_retries,
            'max_completion_tokens': agent.max_completion_tokens,
            'thinking': thinking,
            'reasoning_effort': agent.reasoning_effort,
            'agent': agent,
            **({'agent_type': agent_spec.name} if agent_spec.name != 'api' or 'agent_type' in model_cfg else {}),
        })
    for runtime, model_cfg in zip(runtimes, model_cfgs):
        runtime['evaluation_identity'] = build_evaluation_identity(model_cfg)
    if not runtimes:
        raise ValueError('No models configured. Add at least one item under models.')
    return runtimes


def pick_single_unity_agent(obs: Dict[int, Dict[str, Any]]) -> int:
    if not isinstance(obs, dict) or not obs:
        raise RuntimeError('Env reset returned empty obs')
    if len(obs) != 1:
        raise RuntimeError(
            'run_api_agent currently supports one unity_id per ArkEnv for fair evaluation. '
            'Set env_cfg.env_config_overrides.num_parallel_envs=1 for now.'
        )
    return int(sorted(obs.keys())[0])


def collect_step_messages(next_obs: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    for unity_id, obs_dict in (next_obs or {}).items():
        if not isinstance(obs_dict, dict):
            continue
        messages.append(summarize_obs(int(unity_id), obs_dict))
    return messages


def _summarize_raw_trace_image_value(value: Any) -> str:
    if isinstance(value, str):
        if value.startswith('data:image/'):
            return f'[omitted image data URL payload; length={len(value)} chars]'
        return _truncate_text(value, max_len=120)

    try:
        from PIL import Image as _PILImage  # local import to keep startup light
    except Exception:  # pragma: no cover
        _PILImage = None

    if _PILImage is not None and isinstance(value, _PILImage.Image):
        return f'[PIL.Image size={value.size} mode={value.mode}]'

    shape = getattr(value, 'shape', None)
    dtype = getattr(value, 'dtype', None)
    if shape is not None:
        return f'[image array shape={tuple(shape)} dtype={dtype}]'

    return f'[{type(value).__name__} image payload omitted]'


def _sanitize_raw_trace_message_part(part: Any, *, image_assets: dict | None = None) -> Any:
    if isinstance(part, list):
        return [_sanitize_raw_trace_message_part(item, image_assets=image_assets) for item in part]

    if not isinstance(part, dict):
        return part

    part_type = part.get('type', None)
    if part_type in ('image_url', 'input_image'):
        image_url = part.get('image_url', None)
        if isinstance(image_url, dict):
            out = dict(part)
            out['image_url'] = dict(image_url)
            value = image_url.get('url', '')
            out['image_url']['url'] = capture_image_reference(value, image_assets) or _summarize_raw_trace_image_value(value)
            return out

        out = dict(part)
        out['image_url'] = capture_image_reference(image_url, image_assets) or _summarize_raw_trace_image_value(image_url)
        return out

    if part_type == 'image':
        out = dict(part)
        if 'url' in out:
            value = out.get('url')
            out['url'] = capture_image_reference(value, image_assets) or _summarize_raw_trace_image_value(value)
        if 'image_base64' in out:
            out['image_base64'] = _summarize_raw_trace_image_value(out.get('image_base64'))
        if 'image' in out:
            out['image'] = _summarize_raw_trace_image_value(out.get('image'))
        return out

    return {
        key: _sanitize_raw_trace_message_part(value, image_assets=image_assets)
        for key, value in part.items()
    }


def sanitize_raw_request_messages(messages: Any) -> Any:
    return _sanitize_raw_trace_message_part(messages)


def collect_raw_request_messages(agent: Any, obs: Dict[int, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    builder = getattr(agent, 'build_request_messages', None)
    if not callable(builder):
        return {}

    try:
        messages_by_agent = builder(obs)
    except Exception:
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(messages_by_agent, dict):
        return out

    for agent_id, messages in messages_by_agent.items():
        out[str(agent_id)] = {'request_messages': _to_jsonable(sanitize_raw_request_messages(deepcopy(messages)))}
    return out


def normalize_response_trace(trace_by_agent: Any, *, image_assets: dict | None = None) -> Dict[str, Dict[str, Any]]:
    if not isinstance(trace_by_agent, dict):
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    for agent_id, trace in trace_by_agent.items():
        if not isinstance(trace, dict):
            continue

        item: Dict[str, Any] = {}
        if 'assistant_raw' in trace:
            item['assistant_raw'] = _to_jsonable(trace.get('assistant_raw'))
        if 'action_extracted' in trace:
            item['action_extracted'] = _to_jsonable(trace.get('action_extracted'))
        if 'usage' in trace:
            item['usage'] = _to_jsonable(trace.get('usage'))
        if 'skipped' in trace:
            item['skipped'] = bool(trace.get('skipped', False))
        # New agents can make multiple actual model requests inside one
        # environment decision. Preserve those events alongside legacy fields.
        for key in ('agent_events', 'model_requests', 'agent_usage', 'context_summary', 'simple_agent', 'error_type',
                    'replay', 'source_turn_index'):
            if key in trace:
                item[key] = _to_jsonable(_sanitize_raw_trace_message_part(trace[key], image_assets=image_assets))
        if item:
            out[str(agent_id)] = item
    return out


def forward_agent_with_trace(
    agent: Any,
    obs: Dict[int, Dict[str, Any]],
    *,
    image_assets: dict | None = None,
) -> tuple[Dict[int, Any], Dict[str, Dict[str, Any]]]:
    forward_with_trace = getattr(agent, 'forward_with_trace', None)
    if callable(forward_with_trace):
        code_act, trace_by_agent = forward_with_trace(obs)
        return code_act, normalize_response_trace(trace_by_agent, image_assets=image_assets)

    return agent.forward_with_details(obs), {}


def preview_action(code_act: Dict[int, Any]) -> str:
    if not isinstance(code_act, dict):
        return _truncate_text(code_act, max_len=400)
    for _, action_text in sorted(code_act.items(), key=lambda item: int(item[0])):
        if isinstance(action_text, dict):
            action_text = action_text.get('action', None)
        if action_text is None:
            continue
        return _truncate_text(action_text, max_len=400)
    return ''


def preview_assistant(code_act: Dict[int, Any]) -> str:
    if not isinstance(code_act, dict):
        return ''
    for _, payload in sorted(code_act.items(), key=lambda item: int(item[0])):
        assistant_text = payload.get('assistant', None) if isinstance(payload, dict) else None
        if assistant_text is None:
            continue
        return _truncate_text(assistant_text, max_len=400)
    return ''


def summarize_attempt_rewards(step_records: List[Dict[str, Any]], reset_info: Dict[str, Any] | None = None) -> Dict[str, Any]:
    attempts: Dict[int, Dict[str, Any]] = {}
    base_attempt_index = 1
    if isinstance(reset_info, dict):
        attempt_info = reset_info.get('attempt', {}) if isinstance(reset_info.get('attempt', {}), dict) else {}
        try:
            base_attempt_index = max(1, int(attempt_info.get('index', 1) or 1))
        except Exception:
            base_attempt_index = 1

    for step in step_records or []:
        if not isinstance(step, dict):
            continue
        info = step.get('info', {}) if isinstance(step.get('info', {}), dict) else {}
        attempt_info = info.get('attempt', {}) if isinstance(info.get('attempt', {}), dict) else {}
        try:
            attempt_index = max(1, int(attempt_info.get('index', base_attempt_index) or base_attempt_index))
        except Exception:
            attempt_index = base_attempt_index

        entry = attempts.setdefault(attempt_index, {
            'index': int(attempt_index),
            'reward_total': 0.0,
            'turns': 0,
            'done': False,
            'success': False,
            'auto_reset': False,
        })
        entry['reward_total'] += float(step.get('reward_total', 0.0) or 0.0)
        entry['turns'] += 1
        if 'logical_actions_delta' in step:
            entry['logical_actions'] = entry.get('logical_actions', 0) + step['logical_actions_delta']
        entry['done'] = bool(attempt_info.get('done', False) or entry['done'])
        entry['success'] = bool(attempt_info.get('success', False) or entry['success'])
        entry['auto_reset'] = bool(attempt_info.get('auto_reset', False) or entry['auto_reset'])

    if not attempts:
        attempts[base_attempt_index] = {
            'index': int(base_attempt_index),
            'reward_total': 0.0,
            'turns': 0,
            'done': False,
            'success': False,
            'auto_reset': False,
        }

    ordered_attempts = [attempts[idx] for idx in sorted(attempts.keys())]
    last_attempt = ordered_attempts[-1]
    best_attempt = max(ordered_attempts, key=lambda item: float(item.get('reward_total', 0.0)))
    successful_attempts = [item for item in ordered_attempts if bool(item.get('success', False))]
    first_success_attempt = successful_attempts[0] if successful_attempts else None
    return {
        'attempts': _to_jsonable(ordered_attempts),
        'attempt_count': len(ordered_attempts),
        'last_attempt_index': int(last_attempt['index']),
        'last_attempt_reward': float(last_attempt.get('reward_total', 0.0)),
        'best_attempt_reward': float(best_attempt.get('reward_total', 0.0)),
        'final_attempt_success': bool(last_attempt.get('success', False)),
        'ever_attempt_success': bool(successful_attempts),
        'first_success_attempt_index': (
            int(first_success_attempt['index']) if isinstance(first_success_attempt, dict) else None
        ),
        'success_attempt_count': len(successful_attempts),
    }


def _exact_action_details(code_act: Dict[int, Any]) -> Dict[str, Any]:
    """JSON-safe submitted payloads, without presentation truncation."""
    return {str(uid): _to_jsonable(payload if isinstance(payload, dict) else {'action': payload})
            for uid, payload in code_act.items()}


def _validate_codex_player_delta_contract(env: ArkEnv, model_runtime: Dict[str, Any], *, program=False) -> None:
    """Check the effective contract before a persistent Codex player receives input."""
    if (resolved_agent_name(model_runtime) != 'codex'
            or not (program or _normalize_player_feedback_cfg(model_runtime.get('player_feedback'))['enabled'])):
        return

    # The packaged evaluation runner always uses ArkEnv. Other callers may
    # supply their own environment implementation to evaluate_case.
    rollout_ctx = getattr(env, 'rollout_ctx', None)
    if rollout_ctx is None:
        return
    messages = rollout_ctx.msg_ctx
    required = {
        'enabled': True,
        'only_return_messages': True,
        'append_only': True,
        'return_mode': 'delta',
        'history_only_on_attempt_start': True,
    }
    invalid = [f'{key}={getattr(messages, key, None)!r} (expected {value!r})'
               for key, value in required.items() if getattr(messages, key, None) != value]
    if invalid:
        mode = 'vision_program' if program else 'player_feedback'
        raise ValueError(f'CodexAgent {mode} requires effective incremental messages: '
                         + ', '.join(invalid))


def _has_history_prefix(snapshot):
    # A zero-attempt prefix is normally represented as {seat: []}.
    return any(snapshot.values()) if isinstance(snapshot, dict) else bool(snapshot)


def _application_registrar(agent, *, allow_legacy: bool):
    register = getattr(agent, 'enable_application_choices', None)
    if callable(register):
        return register
    if not allow_legacy:
        return None
    legacy = getattr(agent, 'enable_alternate_submission', None)
    if not callable(legacy):
        return None

    def register_single(choices):
        # Only pre-contract third-party adapters receive this transport type.
        from agent_ark.agent.simple_agent.action_submission import AlternateSubmission
        choice, = choices
        legacy(AlternateSubmission.from_choice(choice))

    return register_single


def _realtime_evidence(sub_env, header, ordinary, fast_end, automatic, steps, *, failed=False):
    if fast_end is not None:
        try:
            tape = sub_env.export_realtime_replay_v2(fast_end)
        except ValueError as exc:
            if not (automatic or failed):
                raise
            print(f'[run_api_agent] Realtime replay v2 evidence unavailable: {exc}')
            for step in steps:
                step.pop('realtime_replay_event_end', None)
            return {}
        if automatic:
            tape['automatic'] = True
        return {'realtime_replay': tape}
    return {'realtime_replay': header} if ordinary else {}


def _decision_action_info(obs, previous, turn_index, manifest, program):
    action_info = {'turn_index': int(turn_index)}
    realtime = next((value['realtime'] for value in obs.values()
                     if isinstance(value, dict) and isinstance(value.get('realtime'), dict)), None)
    if program and realtime is None:
        # Messages-only delta delivery omits the transport metadata.
        delivered = (previous or {}).get('sub_env', {})
        realtime = (delivered.get('reset') or delivered.get('step') or {}).get('realtime')
    if realtime is not None:
        action_info.update(expected_epoch=realtime['episode_epoch'], observation_seq=realtime['observation_seq'])
    if manifest is not None:
        action_info['fast_policy_scope_revision'] = manifest['scope_revision']
    return action_info, realtime


def _run_case_rollout(
    env: ArkEnv,
    model_runtime: Dict[str, Any],
    case: Dict[str, Any],
    *,
    max_attempts: int | None = None,
    hook_manager: HookManager | None = None,
    hooks_cfg: Dict[str, Any] | None = None,
    phase: str = 'eval',
    include_final_obs: bool = False,
    terminal_transition_records: List[Dict[str, Any]] | None = None,
    _completed_steps_limit: int | None = None,
) -> Dict[str, Any]:
    agent = model_runtime['agent']
    hooks = hook_manager or HookManager()
    limits = _hook_visualization_limits(dict(hooks_cfg or {}))
    requested_task_name = case['task_name']
    requested_group_seed = int(case['group_seed'])
    requested_env_id = case.get('env_id', None)
    history_snapshot = case.get('history_snapshot', None) if isinstance(case, dict) else None
    start_attempt_index = case.get('start_attempt_index', None) if isinstance(case, dict) else None
    case_max_attempts = case.get('max_attempts', max_attempts) if isinstance(case, dict) else max_attempts
    sub_env = getattr(env, 'sub_env', None)
    recording_requested = case.get('record_realtime_replay')
    fast_case = 'fast_policy_eval' in case
    fast_from_first_attempt = start_attempt_index in (None, 1)
    record_fast = getattr(sub_env, 'enable_realtime_recording_v2', None)
    if recording_requested is True:
        if _has_history_prefix(history_snapshot):
            raise ValueError('Realtime replay recording does not support loaded history prefixes')
        if fast_case:
            if not fast_from_first_attempt:
                raise ValueError('Realtime replay v2 requires a rollout beginning at attempt 1')
            if not callable(record_fast):
                raise ValueError('Realtime replay recording requires a compatible fast policy owner')
            record_fast()
        elif not callable(getattr(sub_env, 'enable_realtime_recording', None)):
            raise ValueError('Realtime replay recording requires an ArkSubEnv')
        else:
            sub_env.enable_realtime_recording()
    elif (getattr(sub_env, 'realtime_recording_enabled', False)
            and not getattr(sub_env, 'realtime_replay_enabled', False)):
        sub_env.enable_realtime_recording(False)
    if (recording_requested is None and fast_case and callable(record_fast)
            and fast_from_first_attempt and not model_runtime.get('replay')
            and not _has_history_prefix(history_snapshot)):
        record_fast(required=False)

    started_at = time.time()
    obs, info = env.reset(
        task_name=requested_task_name,
        group_seed=requested_group_seed,
        env_id=requested_env_id,
        history_snapshot=history_snapshot,
        max_attempts=case_max_attempts,
        start_attempt_index=start_attempt_index,
    )
    fast_policy_cfg = case_with_transport(case, model_runtime).get('fast_policy_eval')
    program = fast_policy_cfg.get('vision_program') if isinstance(fast_policy_cfg, dict) else None
    background_limits = program.get('background_controller') if program else None
    _validate_codex_player_delta_contract(env, model_runtime, program=bool(program))
    agent.reset()
    take_transition_frames = getattr(env, 'take_transition_frames', None)
    queue_transition_frames = getattr(agent, 'queue_transition_frames', None)
    publish_transition_frames = getattr(agent, 'publish_transition_frames', None)

    unity_id = pick_single_unity_agent(obs)
    initial_obs = obs[unity_id]
    initial_env_cfg = getattr(env, '_selected_env_cfg', None) or getattr(env.sub_env.env_info_mgr, 'env_config', {}) or {}
    record_realtime = getattr(sub_env, 'realtime_recording_enabled', False) is True
    record_realtime_v2 = getattr(sub_env, 'realtime_recording_v2_enabled', False) is True
    if recording_requested is True and not (record_realtime or record_realtime_v2):
        raise RuntimeError('Realtime replay recording was not activated')
    reset_plan = getattr(env, '_last_reset_plan', None)
    seeded = isinstance(reset_plan, dict) and _has_history_prefix(reset_plan.get('history_snapshot'))
    if seeded:
        if record_realtime or (record_realtime_v2 and recording_requested is True):
            raise ValueError('Realtime replay recording does not support loaded history prefixes')
        if record_realtime_v2:
            record_fast(False)
            record_realtime_v2 = False
    automatic = False
    if (recording_requested is None and not record_realtime and not model_runtime.get('replay')
            and execution_mode(initial_env_cfg) == 'realtime' and 'fast_policy_eval' not in case
            and not _has_history_prefix(history_snapshot) and not seeded):
        # The first reset resolves the selected task and the actual Player protocol.
        # Carry the decision on step requests. A separate owner call here would
        # consume a heartbeat and change the first dispatch boundary.
        try_record = getattr(sub_env, 'try_enable_realtime_recording', None)
        automatic = callable(try_record) and try_record() is True
        record_realtime = automatic
    replay_header = {'version': 1, 'fast_policy_version': 0}
    if automatic:
        replay_header['automatic'] = True
    choices = ()
    enable_fast_policy = (_application_registrar(agent, allow_legacy=not program)
                          if isinstance(fast_policy_cfg, dict) else None)
    if program and not callable(getattr(agent, 'application_workspace', None)):
        raise ValueError('vision_program requires an agent supporting an application workspace')
    get_fast_policy_manifest = getattr(env, 'fast_policy_manifest', None)
    fast_policy_enabled = False
    manifest = None
    requested_fast_policy_version = (initial_env_cfg.get('realtime') or {}).get('fast_policy_version')
    if (isinstance(fast_policy_cfg, dict) and callable(enable_fast_policy) and callable(get_fast_policy_manifest)
            and callable(getattr(env, 'run_fast_policy', None)) and execution_mode(initial_env_cfg) == 'realtime'
            and initial_env_cfg.get('action_mode') == 'func'):
        manifest = get_fast_policy_manifest()
        expected_version = 1 if requested_fast_policy_version is None else requested_fast_policy_version
        if manifest is not None and manifest['version'] == expected_version:
            choices = build_application_choices(manifest, program)
            enable_fast_policy(choices)
            fast_policy_enabled = True
        elif requested_fast_policy_version in (1, 2):
            raise RuntimeError('Requested fast policy profile did not receive a task/Player capability handshake')
    if program and not fast_policy_enabled:
        raise ValueError('vision_program requires a v2 vision_only realtime Func capability and compatible agent')
    if background_limits and not all(callable(getattr(env, method, None)) for method in (
            'arm_background_controller', 'start_background_controller', 'stop_background_controller',
            'peek_background_controller', 'background_controller_done')):
        raise ValueError('Background control requires a compatible realtime environment')
    scoped_fast_policy = fast_policy_enabled and manifest['version'] == 2
    if record_realtime and fast_policy_enabled:
        raise ValueError('Realtime replay recording v1 requires ordinary realtime actions, without fast policy')
    if record_realtime_v2 and not fast_policy_enabled:
        if recording_requested is True:
            raise ValueError('Realtime replay recording v2 requires an active fast policy profile')
        record_fast(False)
        record_realtime_v2 = False
    fast_event_end = sub_env.realtime_replay_v2_checkpoint() if record_realtime_v2 else None
    automatic_fast = recording_requested is None and record_realtime_v2
    on_demand_transitions = EnvWrapper._on_demand_video_enabled(initial_env_cfg)
    if on_demand_transitions:
        enable_transition_tools = getattr(agent, 'enable_transition_tools', None)
        if callable(enable_transition_tools):
            if execution_mode(initial_env_cfg) == 'realtime':
                enable_transition_tools(realtime=True)
            else:
                enable_transition_tools()
    resolved_max_attempts, max_steps_per_attempt, rollout_step_budget = require_rollout_step_budget(
        max_attempts=getattr(env, 'max_attempts', None),
        max_steps_per_attempt=getattr(env, 'max_steps_per_attempt', None),
        context=f"run_api_agent case={case['case_id']}",
    )

    step_records: List[Dict[str, Any]] = []
    # Image bytes are saved once per case, outside repeated request histories.
    # Replay exposes the original assets; no images are inferred from new renders.
    model_trace_images: dict = dict(getattr(agent, 'model_trace_images', {}) or {})
    emitted_trace_images: set = set()
    total_reward = 0.0
    rollout_success = False
    rollout_truncated = False
    rollout_budget_exhausted = False

    completed_actions: list = []
    failed_turn: dict = {}
    failure_trace: dict = {}
    background = None
    model_turns: list = []
    # Continuous Codex turns can contain many evaluator decisions. Keep the
    # environment and every settlement on this owner thread; the Agent adapter
    # only exchanges a selection and the next observation with its SDK worker.
    continuous = (model_runtime.get('codex_interaction_mode') == 'continuous'
                  and not model_runtime.get('replay'))
    pending_continuous_results: list[dict] = []
    continuous_terminal_trace: dict = {}
    initial_attempt_index = int(start_attempt_index or (info.get('attempt', {}) or {}).get('index', 1))
    tool_turn_budget = (fast_policy_cfg.get('tool_turn_budget') or rollout_step_budget) if fast_policy_enabled else None
    turn_limit = tool_turn_budget or rollout_step_budget
    if _completed_steps_limit is not None:
        turn_limit = min(turn_limit, _completed_steps_limit)
    publication_audit = ({'effective_max_unique_publications': resolve_vision_publication_limit(program, turn_limit)}
                         if program and 'max_unique_publications' in program else {})
    resources = ExitStack()
    no_foreground_action = {str(unity_id): {'action': None, 'assistant': None}}

    def settle(transition, actions, *, model_turn=None, last_decision=False, audit=None):
        nonlocal fast_event_end, obs, total_reward, rollout_success, rollout_truncated
        next_obs, reward, done, step_info = transition
        if callable(cancel_commands) and (step_info.get('attempt') or {}).get('auto_reset'):
            cancel_commands()
        reward_total = float(sum(float(v) for v in (reward or {}).values()))
        total_reward += reward_total
        if record_realtime_v2 and sub_env.realtime_recording_v2_enabled:
            fast_event_end = sub_env.realtime_replay_v2_checkpoint()
        controller = step_info.get('controller')
        if background is not None and controller is not None:
            audit = {**(audit or {}), 'logical_actions_delta': controller['logical_actions_delta']}
        step_records.append({
            'turn_index': len(step_records),
            **({'model_turn_index': model_turn} if background is not None and model_turn is not None else {}),
            **({'actions': actions} if record_realtime or record_realtime_v2 else {}),
            **({'realtime_replay_event_end': fast_event_end} if record_realtime_v2 else {}),
            'reward_total': reward_total,
            'reward_by_agent': _to_jsonable(reward or {}),
            'done': _to_jsonable(done or {}),
            'info': _to_jsonable(step_info or {}),
            'step_messages': collect_step_messages(next_obs),
            **(audit or {}),
        })
        completed_actions.append(actions)
        rollout_info = step_info.get('rollout', {})
        rollout_success = bool(rollout_info.get('success', False))
        rollout_truncated = bool(rollout_info.get('truncated', False))
        obs = next_obs
        if continuous:
            attempt = step_info.get('attempt') or {}
            pending_continuous_results.append({
                'reward_by_agent': _to_jsonable(reward or {}),
                'done': _to_jsonable(done or {}),
                'attempt': {key: _to_jsonable(attempt[key]) for key in ('index', 'done', 'auto_reset')
                            if key in attempt},
                'rollout_success': rollout_success,
                'rollout_truncated': rollout_truncated,
            })
        if step_info.get('background_controller', {}).get('control_safe') is False:
            raise RuntimeError('Background control ended without a confirmed action boundary')
        terminal = rollout_success or rollout_truncated or last_decision
        if callable(take_transition_frames) and (on_demand_transitions or (not terminal and callable(queue_transition_frames))):
            frames = take_transition_frames()
            if frames:
                if terminal and terminal_transition_records is not None:
                    for agent_id, transition in frames.items():
                        record = {
                            'turn_index': model_turn if model_turn is not None else len(step_records) - 1,
                            'agent_id': agent_id,
                            'attempt': transition['attempt'],
                            'step': transition['step'],
                            'cameras': dict(transition['cameras']),
                        }
                        if transition.get('kind') == 'realtime_window':
                            record.update(kind=transition['kind'], timeline=transition['timeline'],
                                          history_truncated=transition['history_truncated'])
                        terminal_transition_records.append(record)
                if callable(publish_transition_frames):
                    publish_transition_frames(frames, terminal=terminal)
                elif not terminal and callable(queue_transition_frames):
                    queue_transition_frames(frames)
        return step_info

    def background_audit():
        return ({'background_model_turns_version': 1, 'model_turn_count': len(model_turns),
                 'model_turns': model_turns} if background is not None else {})

    def continuous_observation(observation):
        """Attach only settled, player-visible outcome metadata to the next observation."""
        if not continuous or not pending_continuous_results:
            return observation
        return {agent_id: {**value, 'continuous_step_result': {
            'transitions': list(pending_continuous_results),
        }} for agent_id, value in observation.items()}

    try:
        cancel_commands = getattr(agent, 'cancel_commands', None)
        if callable(cancel_commands):
            resources.callback(cancel_commands)
        workspace = resources.enter_context(vision_workspace(
            agent, program, python_files=case.get('_vision_python_files'), model_turn_budget=turn_limit,
        )) if program else None
        if background_limits:
            background = PersistentBackground(env, workspace, choices, background_limits)
            resources.callback(background.stop)
        if continuous:
            agent.enable_continuous_interaction()
            resources.callback(agent.abort_continuous_interaction)
        for turn_idx in range(turn_limit):
            if background is not None and background.done():
                settle(background.stop(), no_foreground_action)
                if rollout_success or rollout_truncated:
                    break
            failed_turn = {'turn_index': int(turn_idx), 'phase': 'prepare_request', 'env_action_status': 'not_submitted'}
            failure_trace = {}
            decision_manifest = None
            model_obs = obs
            decision_obs = obs
            previous = step_records[-1]['info'] if step_records else info
            if scoped_fast_policy:
                decision_manifest = get_fast_policy_manifest()
                if decision_manifest is None or decision_manifest['version'] != 2:
                    raise RuntimeError('Scoped fast policy capability handshake unavailable for this decision')
                capability = fast_policy_scope_context(decision_manifest)
                if background is not None:
                    background_info, _ = _decision_action_info(obs, previous, turn_idx, decision_manifest, program)
                    background.start(background_info, decision_manifest)
                    decision_obs = background.observation(obs)
                    note = background.status_context()
                    if note:
                        capability += '\n' + note
                model_obs = {agent_id: {**value, 'decision_context': capability}
                             for agent_id, value in decision_obs.items()}
            model_obs = continuous_observation(model_obs)
            request_messages = collect_step_messages(decision_obs)
            raw_request_by_agent = collect_raw_request_messages(agent, model_obs)
            hooks.emit(
                'agent_request',
                {
                    'case_id': case['case_id'],
                    'model_name': model_runtime['name'],
                    'turn_index': int(turn_idx),
                    **observation_event_metadata(env),
                    'obs': serialize_obs_map(
                        decision_obs,
                        text_max_chars=limits['text_max_chars'],
                        max_images_per_observation=limits['max_images_per_observation'],
                    ),
                    'request_messages': request_messages,
                    'raw_trace_by_agent': raw_request_by_agent,
                },
                source='run_api_agent',
                phase=phase,
            )
            failed_turn.update(phase='agent_forward', request_messages=request_messages,
                               raw_request_by_agent=raw_request_by_agent)
            # last_trace is presentation state, not context. Clear it before this
            # decision so preparation failures cannot claim the preceding turn.
            previous_trace = getattr(agent, 'last_trace_by_agent', None)
            trace_cleared = False
            if previous_trace is not None:
                try:
                    agent.last_trace_by_agent = {}
                    trace_cleared = True
                except (AttributeError, TypeError):
                    pass
            try:
                code_act, raw_response_by_agent = forward_agent_with_trace(
                    agent, model_obs, image_assets=model_trace_images,
                )
                if continuous and any(not value.get('skip_infer') for value in model_obs.values()):
                    pending_continuous_results.clear()
            except Exception:
                # Failed calls have useful audit input/output too. Publish only the
                # recorded trace, never provider exception text or a guessed action.
                current_trace = getattr(agent, 'last_trace_by_agent', {})
                failure_trace = normalize_response_trace(
                    current_trace if trace_cleared or current_trace is not previous_trace else {},
                    image_assets=model_trace_images)
                failed_turn['raw_response_by_agent'] = failure_trace
                failure_assets = referenced_image_assets(failure_trace, model_trace_images)
                hooks.emit('agent_response', {
                    'case_id': case['case_id'], 'model_name': model_runtime['name'],
                    'turn_index': int(turn_idx), 'status': 'error', 'actions': {},
                    'raw_trace_by_agent': failure_trace,
                    **({'model_trace_images': {key: value for key, value in failure_assets.items()
                                               if key not in emitted_trace_images}} if failure_assets else {}),
                }, source='run_api_agent', phase=phase)
                raise
            failed_turn.update(phase='agent_response_hook', actions=_exact_action_details(code_act),
                               raw_response_by_agent=raw_response_by_agent)
            decision_audit = {
                'action_preview': preview_action(code_act),
                'assistant_preview': preview_assistant(code_act),
                'request_messages': request_messages,
                'raw_request_by_agent': raw_request_by_agent,
                'raw_response_by_agent': raw_response_by_agent,
            }
            if background is not None:
                model_turn = {'turn_index': turn_idx, 'actions': failed_turn['actions'], **decision_audit}
                model_turns.append(model_turn)
            referenced = referenced_image_assets(raw_response_by_agent, model_trace_images)
            new_images = {key: value for key, value in referenced.items() if key not in emitted_trace_images}
            emitted_trace_images.update(new_images)
            hooks.emit(
                'agent_response',
                {
                    'case_id': case['case_id'],
                    'model_name': model_runtime['name'],
                    'turn_index': int(turn_idx),
                    'actions': serialize_action_details(code_act),
                    'action_preview': preview_action(code_act),
                    'assistant_preview': preview_assistant(code_act),
                    'raw_trace_by_agent': raw_response_by_agent,
                    **({'model_trace_images': new_images} if new_images else {}),
                },
                source='run_api_agent',
                phase=phase,
            )
            failed_turn.update(phase='env_step', env_action_status='unknown')
            action_info, realtime_observation = _decision_action_info(
                obs, previous, turn_idx, decision_manifest, program,
            )
            last_decision = turn_idx + 1 == turn_limit
            if background is not None and background.active:
                handling, transition = background.select(code_act, action_info)
                model_turn.update(handling)
                if transition is not None:
                    settle(transition, no_foreground_action, model_turn=turn_idx, last_decision=last_decision)
                failed_turn = {}
                if rollout_success or rollout_truncated:
                    break
                continue

            transition, selection = step_fast_policy(env, code_act, action_info, choices=choices, workspace=workspace)
            step_info = transition[3]
            failed_turn.update(phase='env_result', env_action_status='returned')
            policy_audit = program_step_audit(workspace, step_info, realtime_observation) if program else {}
            if selection is not None:
                policy_audit['fast_policy_selection'] = _to_jsonable(selection)
            if background is not None:
                model_turn.update(policy_audit)
            else:
                policy_audit.update(decision_audit)
            settle(transition, failed_turn['actions'], model_turn=turn_idx, last_decision=last_decision, audit=policy_audit)
            failed_turn = {}
            if (background is not None and selection and selection['name'] == START_BACKGROUND
                    and step_info.get('background_controller', {}).get('status') == 'armed'
                    and not (step_info.get('attempt') or {}).get('done')):
                background.arm(selection['arguments'], action_info)
            if (fast_policy_enabled and not scoped_fast_policy and (step_info.get('attempt') or {}).get('auto_reset')
                    and get_fast_policy_manifest() != manifest):
                raise RuntimeError('Fast policy capability changed after attempt reset')
            if rollout_success or rollout_truncated:
                break
        if background is not None and background.active:
            settle(background.stop(), no_foreground_action, last_decision=True)
        if continuous:
            if rollout_success:
                terminal_reason = 'rollout_success'
            elif rollout_truncated:
                terminal_reason = 'rollout_truncated'
            elif _completed_steps_limit is not None:
                terminal_reason = 'completed_prefix_limit'
            else:
                terminal_reason = 'decision_budget_exhausted'
            terminal_obs = continuous_observation(obs)
            continuous_terminal_trace = normalize_response_trace(
                agent.finish_continuous_interaction(terminal_obs, terminal_reason=terminal_reason),
                image_assets=model_trace_images,
            )
            if any(event.get('kind') == 'codex_continuous_terminal_integrity'
                   for trace in continuous_terminal_trace.values()
                   for event in trace.get('agent_events', [])):
                failed_turn = {'turn_index': len(step_records), 'phase': 'codex_terminal_integrity',
                               'env_action_status': 'not_submitted'}
                raise RuntimeError('Continuous Codex completed-turn evidence did not match dispatched tool calls')
    except Exception as exc:
        # Attach evidence to the original exception; callers still receive the
        # original type and stop-on-error behavior. No runtime/model retry occurs.
        if background is not None and background.active:
            try:
                settle(background.stop(), no_foreground_action, last_decision=True)
            except Exception as stop_error:
                failed_turn['background_stop_error_type'] = type(stop_error).__name__
        replay_evidence = _realtime_evidence(sub_env, replay_header, record_realtime, fast_event_end,
                                             automatic_fast, step_records, failed=True)
        partial = {
            'version': 1, 'complete': False,
            'failed_turn': failed_turn,
            **background_audit(),
            **({'codex_continuous_terminal_trace': continuous_terminal_trace} if continuous_terminal_trace else {}),
            'steps': [{**step, 'actions': actions, 'partial_step_version': 1}
                      for step, actions in zip(step_records, completed_actions)],
            'turns': len(step_records), 'total_reward': total_reward,
            'model_trace_images': referenced_image_assets(
                [step_records, model_turns, failed_turn, failure_trace, continuous_terminal_trace], model_trace_images),
            'reset_info': _to_jsonable(info or {}),
            'max_attempts': resolved_max_attempts,
            'max_steps_per_attempt': max_steps_per_attempt,
            'rollout_step_budget': rollout_step_budget,
            'start_attempt_index': initial_attempt_index,
            **publication_audit,
            **replay_evidence,
            'initial_env_cfg': _to_jsonable(initial_env_cfg),
            'final_env_cfg': _to_jsonable(getattr(env, '_selected_env_cfg', None) or initial_env_cfg),
            'duration_s': round(time.time() - started_at, 4),
            'agent_failure_trace': (failure_trace if failed_turn.get('phase') == 'agent_forward' else {}),
        }
        # Raw snapshots are encoded only on failure. Middle model-visible
        # observations remain in each saved model request and its image assets;
        # never claim these are all raw environment frames for arbitrary agents.
        audited_decisions = model_turns if background is not None else step_records
        model_request_coverage = all(
            trace.get('model_requests') for step in audited_decisions
            for trace in step.get('raw_response_by_agent', {}).values()
        ) and all(step.get('raw_response_by_agent') for step in audited_decisions)
        partial['observation_coverage'] = {
            'raw_observations': ['initial', 'current'],
            'completed_model_requests': not continuous and model_request_coverage,
            **({'completed_sdk_observation_boundaries': all(
                step.get('raw_response_by_agent') and all(
                    trace.get('skipped') or trace.get('model_requests')
                    for trace in step['raw_response_by_agent'].values()
                ) for step in audited_decisions
            )} if continuous else {}),
            'all_intermediate_raw_observations': False,
        }
        try:
            partial['initial_observation'] = _trajectory_io.encode_trajectory_value({unity_id: initial_obs})
            partial['current_observation'] = _trajectory_io.encode_trajectory_value(obs)
            if isinstance(history_snapshot, dict) and not (record_realtime or record_realtime_v2):
                partial['reset_history_snapshot'] = _trajectory_io.encode_history_snapshot(history_snapshot)
        except Exception as capture_error:
            partial['observation_capture_error_type'] = type(capture_error).__name__
        setattr(exc, '_agentark_partial_rollout', partial)
        raise
    finally:
        resources.close()

    if _completed_steps_limit is None and not rollout_success and not rollout_truncated:
        rollout_truncated = True
        rollout_budget_exhausted = True

    final_env_cfg = getattr(env, '_selected_env_cfg', None) or getattr(env.sub_env.env_info_mgr, 'env_config', {}) or {}

    return {
        'requested_task_name': requested_task_name,
        'requested_group_seed': requested_group_seed,
        'requested_env_id': requested_env_id,
        'initial_env_cfg': initial_env_cfg,
        'final_env_cfg': final_env_cfg,
        'unity_id': unity_id,
        'initial_obs': initial_obs,
        # Raw terminal observations may retain image buffers. Return that
        # reference only for an explicitly enabled post-rollout consumer.
        **({'final_obs': obs} if include_final_obs else {}),
        'reset_info': info or {},
        'loaded_history_attempt_count': count_history_prefix_attempts(history_snapshot),
        'start_attempt_index': (initial_attempt_index if record_realtime or record_realtime_v2
                                else getattr(env, 'current_attempt_index', start_attempt_index or 1)),
        **_realtime_evidence(sub_env, replay_header, record_realtime, fast_event_end, automatic_fast, step_records),
        'turns': len(step_records),
        **background_audit(),
        **({'codex_continuous_terminal_trace': continuous_terminal_trace} if continuous_terminal_trace else {}),
        'total_reward': total_reward,
        'max_attempts': resolved_max_attempts,
        'max_steps_per_attempt': max_steps_per_attempt,
        'rollout_step_budget': rollout_step_budget,
        'rollout_budget_exhausted': rollout_budget_exhausted,
        **({'fast_policy_eval': {
            **fast_policy_cfg, 'enabled': fast_policy_enabled, 'effective_tool_turn_budget': tool_turn_budget,
            'tool_turn_budget_exhausted': fast_policy_enabled and rollout_budget_exhausted,
            **publication_audit,
        }} if isinstance(fast_policy_cfg, dict) else {}),
        'rollout_success': rollout_success,
        'rollout_truncated': rollout_truncated,
        'step_records': step_records,
        **({'model_trace_images': referenced_image_assets(
            [step_records, model_turns, continuous_terminal_trace], model_trace_images)}
           if model_trace_images else {}),
        'duration_s': round(time.time() - started_at, 4),
        **({'rollout_complete': False, '_completed_actions': completed_actions}
           if _completed_steps_limit is not None else {}),
    }


def _validate_realtime_evidence(result):
    if result['realtime_replay'].get('version') == 2:
        from .fast_replay import fast_replay_cut_counts
        fast_replay_cut_counts(result)
    else:
        from agent_ark.ark_env.realtime_replay import validate_realtime_record
        validate_realtime_record(result)


def _finalize_realtime_record(result, case, *, current_attempt_index=None):
    """Publish only confirmed automatic schedules. Explicit recording stays strict."""
    automatic = result['realtime_replay'].get('automatic') is True
    if automatic:
        result['realtime_replay_request'] = realtime_replay_request(case)
    try:
        _validate_realtime_evidence(result)
    except ValueError as exc:
        if not automatic and 'partial_rollout' not in result:
            result.update(status='error', error_type='RealtimeReplayRecordError', error=str(exc))
            return
        # A compatible Player can lose a required receipt later. Preserve the
        # live evaluation and partial evidence without claiming it can replay.
        mode = 'Automatic' if automatic else 'Partial'
        print(f'[run_api_agent] {mode} realtime record not replayable: {exc}')
        result.pop('realtime_replay')
        result.pop('realtime_replay_request', None)
        if current_attempt_index is not None:
            result['start_attempt_index'] = current_attempt_index
        for step in result['steps']:
            if 'partial_rollout' not in result:
                step.pop('actions', None)
            step.pop('realtime_replay_event_end', None)
            meta = step['info'].get('sub_env', {}).get('step', {}).get('realtime', {})
            meta.pop('dispatch', None)


def evaluate_case(
    env: ArkEnv,
    model_runtime: Dict[str, Any],
    case: Dict[str, Any],
    *,
    hook_manager: HookManager | None = None,
    hooks_cfg: Dict[str, Any] | None = None,
    terminal_transition_records: List[Dict[str, Any]] | None = None,
    _completed_steps_limit: int | None = None,
) -> Dict[str, Any]:
    player_feedback_cfg = _normalize_player_feedback_cfg(model_runtime.get('player_feedback', None))
    player_feedback_enabled = bool(player_feedback_cfg.get('enabled', False)) and _completed_steps_limit is None
    try:
        rollout = _run_case_rollout(
            env=env,
            model_runtime=model_runtime,
            case=case,
            max_attempts=None,
            hook_manager=hook_manager,
            hooks_cfg=hooks_cfg,
            phase='eval',
            include_final_obs=player_feedback_enabled,
            terminal_transition_records=terminal_transition_records,
            _completed_steps_limit=_completed_steps_limit,
        )
    finally:
        # A caller may reuse the same ArkEnv for direct reset/step calls.
        # Automatic dispatch evidence belongs only to this live evaluation.
        sub_env = getattr(env, 'sub_env', None)
        if getattr(sub_env, '_auto_record_realtime', False) is True:
            sub_env.enable_realtime_recording(False)
        record_fast = getattr(sub_env, 'enable_realtime_recording_v2', None)
        if 'fast_policy_eval' in case and not model_runtime.get('replay') and callable(record_fast):
            record_fast(False)
    attempt_summary = summarize_attempt_rewards(rollout['step_records'], rollout['reset_info'])
    seed_summary = summarize_seed_fields(
        rollout.get('initial_env_cfg'),
        rollout.get('final_env_cfg'),
        rollout['requested_group_seed'],
    )

    player_feedback = None
    if player_feedback_enabled:
        agent = model_runtime.get('agent')
        collector = getattr(agent, 'collect_player_feedback', None)
        if (player_feedback_cfg.get('transition_review') is True
                and EnvWrapper._on_demand_video_enabled(rollout['final_env_cfg'])):
            transition_collector = getattr(agent, 'collect_transition_feedback', None)
            if callable(transition_collector):
                collector = transition_collector
        if not callable(collector):
            player_feedback = {
                'status': 'error',
                'error_type': 'UnsupportedPlayerFeedbackAgent',
                'error': 'Configured agent does not support post-rollout player feedback',
            }
        else:
            try:
                final_obs_map = rollout.get('final_obs', {})
                final_obs = final_obs_map.get(rollout['unity_id'], {}) if isinstance(final_obs_map, dict) else {}
                player_feedback = collector(final_obs, agent_idx=rollout['unity_id'])
            except Exception as exc:
                player_feedback = {
                    'status': 'error',
                    'error_type': type(exc).__name__,
                    'error': str(exc),
                }

        hooks = hook_manager or HookManager()
        hooks.emit(
            'player_feedback',
            {
                'case_id': case['case_id'],
                'model_name': model_runtime['name'],
                'feedback': _to_jsonable(player_feedback),
            },
            source='run_api_agent',
            phase='player_feedback',
        )

    player_feedback_gate_ok = (
        not player_feedback_enabled
        or (isinstance(player_feedback, dict) and player_feedback.get('status') == 'ok')
    )

    result = {
        # A configured feedback stage is part of the evaluation contract. Keep
        # the rollout/trajectory evidence, but mark the result retryable when
        # the terminal report failed or could not be parsed.
        'status': 'ok' if player_feedback_gate_ok else 'error',
        **({} if player_feedback_gate_ok else {
            'error_type': 'PlayerFeedbackGateError',
            'error': 'Codex player feedback was missing, failed, or unparsed',
        }),
        'case_id': case['case_id'],
        'model_name': model_runtime['name'],
        'model': model_runtime['model'],
        'provider': model_runtime.get('provider'),
        'agent_type': resolved_agent_name(model_runtime),
        **({'evaluation_identity': deepcopy(model_runtime['evaluation_identity'])}
           if 'evaluation_identity' in model_runtime else {}),
        'base_url': model_runtime['base_url'],
        'api_key_env': model_runtime['api_key_env'],
        'thinking': _to_jsonable(model_runtime.get('thinking')),
        'reasoning_effort': model_runtime.get('reasoning_effort'),
        'codex_context_mode': model_runtime.get('codex_context_mode'),
        'codex_disabled_mcp_servers': model_runtime.get('codex_disabled_mcp_servers'),
        **{key: model_runtime[key] for key in CODEX_ACTION_METADATA_KEYS if key in model_runtime},
        'max_completion_tokens': model_runtime.get('max_completion_tokens'),
        'requested_task_name': rollout['requested_task_name'],
        'requested_group_seed': rollout['requested_group_seed'],
        'requested_env_id': rollout['requested_env_id'],
        'actual_task_name': rollout['final_env_cfg'].get('task_name', rollout['initial_env_cfg'].get('task_name')),
        'actual_group_seed': seed_summary['actual_group_seed'],
        'actual_rollout_group_seed': seed_summary['actual_rollout_group_seed'],
        'initial_attempt_group_seed': seed_summary['initial_attempt_group_seed'],
        'final_attempt_group_seed': seed_summary['final_attempt_group_seed'],
        'attempt_group_seed_history': seed_summary['attempt_group_seed_history'],
        'reroll_group_seed_on_same_task': seed_summary['reroll_group_seed_on_same_task'],
        'actual_env_id': rollout['final_env_cfg'].get('env_id', rollout['initial_env_cfg'].get('env_id')),
        'unity_id': rollout['unity_id'],
        'start_attempt_index': rollout.get('start_attempt_index', 1),
        **({'realtime_replay': rollout['realtime_replay']} if 'realtime_replay' in rollout else {}),
        **({'record_realtime_replay': False} if case.get('record_realtime_replay') is False else {}),
        **({'realtime_replay_request': realtime_replay_request(case)}
           if case.get('record_realtime_replay') is True else {}),
        'loaded_history_attempt_count': rollout.get('loaded_history_attempt_count', 0),
        'trajectory_ref_resolved': _to_jsonable(case.get('trajectory_ref_resolved', None)),
        'turns': rollout['turns'],
        **{key: rollout[key] for key in ('background_model_turns_version', 'model_turn_count', 'model_turns',
                                        'codex_continuous_terminal_trace')
           if key in rollout},
        'max_attempts': rollout['max_attempts'],
        'max_steps_per_attempt': rollout['max_steps_per_attempt'],
        'rollout_step_budget': rollout['rollout_step_budget'],
        'rollout_budget_exhausted': rollout['rollout_budget_exhausted'],
        **({'fast_policy_eval': rollout['fast_policy_eval']} if 'fast_policy_eval' in rollout else {}),
        'attempt_count': attempt_summary['attempt_count'],
        'score_reward': attempt_summary['last_attempt_reward'],
        'last_attempt_index': attempt_summary['last_attempt_index'],
        'last_attempt_reward': attempt_summary['last_attempt_reward'],
        'best_attempt_reward': attempt_summary['best_attempt_reward'],
        'final_attempt_success': attempt_summary['final_attempt_success'],
        'ever_attempt_success': attempt_summary['ever_attempt_success'],
        'first_success_attempt_index': attempt_summary['first_success_attempt_index'],
        'success_attempt_count': attempt_summary['success_attempt_count'],
        'attempt_rewards': attempt_summary['attempts'],
        'done_all': bool(rollout['rollout_success'] or rollout['rollout_truncated']),
        'truncated_all': rollout['rollout_truncated'],
        'rollout_success': rollout['rollout_success'],
        'rollout_truncated': rollout['rollout_truncated'],
        'rollout_terminal': bool(rollout['rollout_success'] or rollout['rollout_truncated']),
        'total_reward': rollout['total_reward'],
        'reset_info': _to_jsonable(rollout['reset_info']),
        'initial_step_msg_preview': _truncate_text(rollout['initial_obs'].get('step_msg', ''), max_len=1000),
        'initial_obs_summary': summarize_obs(rollout['unity_id'], rollout['initial_obs']),
        **({'player_feedback': _to_jsonable(player_feedback)} if player_feedback_enabled else {}),
        'duration_s': rollout['duration_s'],
        'steps': rollout['step_records'],
        **({'model_trace_images': rollout['model_trace_images']} if rollout.get('model_trace_images') else {}),
    }

    if _completed_steps_limit is not None:
        for step, actions in zip(result['steps'], rollout['_completed_actions']):
            step.update(actions=actions, partial_step_version=1)
        result.update(status='error', error_type='PartialRolloutReplay',
                      error='Replay of an incomplete rollout; no complete evaluation score',
                      rollout_complete=False, score_reward=None)
    elif 'realtime_replay' in result:
        _finalize_realtime_record(result, case, current_attempt_index=getattr(env, 'current_attempt_index', None))
    return result


def build_error_result(model_runtime: Dict[str, Any], case: Dict[str, Any], error: Exception) -> Dict[str, Any]:
    case = case_with_transport(case, model_runtime)
    partial = getattr(error, '_agentark_partial_rollout', None)
    partial = partial if isinstance(partial, dict) and partial.get('version') == 1 else None
    failure_trace = deepcopy(partial.get('agent_failure_trace', {})) if partial else {}
    failure_images: dict = dict(partial.get('model_trace_images', {})) if partial else {}
    if partial is None and getattr(model_runtime.get('agent'), 'last_trace_by_agent', None):
        failure_trace = normalize_response_trace(model_runtime['agent'].last_trace_by_agent, image_assets=failure_images)
    result = {
        'status': 'error',
        'case_id': case['case_id'],
        'model_name': model_runtime['name'],
        'model': model_runtime['model'],
        'provider': model_runtime.get('provider'),
        'agent_type': resolved_agent_name(model_runtime),
        **({'evaluation_identity': deepcopy(model_runtime['evaluation_identity'])}
           if 'evaluation_identity' in model_runtime else {}),
        'base_url': model_runtime['base_url'],
        'api_key_env': model_runtime['api_key_env'],
        'thinking': _to_jsonable(model_runtime.get('thinking')),
        'reasoning_effort': model_runtime.get('reasoning_effort'),
        'codex_context_mode': model_runtime.get('codex_context_mode'),
        'codex_disabled_mcp_servers': model_runtime.get('codex_disabled_mcp_servers'),
        **{key: model_runtime[key] for key in CODEX_ACTION_METADATA_KEYS if key in model_runtime},
        'max_completion_tokens': model_runtime.get('max_completion_tokens'),
        'requested_task_name': case['task_name'],
        'requested_group_seed': int(case['group_seed']),
        'requested_env_id': case.get('env_id', None),
        **({'record_realtime_replay': case['record_realtime_replay']} if 'record_realtime_replay' in case else {}),
        **({'realtime_replay_request': realtime_replay_request(case)}
           if case.get('record_realtime_replay') is True else {}),
        'error_type': type(error).__name__,
        'error': str(error),
        'traceback': traceback.format_exc(limit=8),
        **({'fast_policy_eval': deepcopy(case['fast_policy_eval'])} if 'fast_policy_eval' in case else {}),
        **({'agent_failure_trace': failure_trace} if failure_trace else {}),
        **({'model_trace_images': failure_images} if failure_images else {}),
    }

    if partial is not None:
        snapshot = {key: deepcopy(value) for key, value in partial.items() if key not in (
            'steps', 'turns', 'total_reward', 'model_trace_images', 'agent_failure_trace',
            'initial_env_cfg', 'final_env_cfg', 'reset_info', 'max_attempts',
            'max_steps_per_attempt', 'rollout_step_budget', 'start_attempt_index', 'duration_s',
            'realtime_replay', 'background_model_turns_version', 'model_turn_count', 'model_turns',
            'effective_max_unique_publications', 'codex_continuous_terminal_trace')}
        result.update({key: deepcopy(partial[key]) for key in (
            'steps', 'turns', 'total_reward', 'reset_info', 'max_attempts',
            'max_steps_per_attempt', 'rollout_step_budget', 'start_attempt_index', 'duration_s')})
        result.update({key: partial[key] for key in ('background_model_turns_version', 'model_turn_count', 'model_turns',
                                                    'codex_continuous_terminal_trace')
                       if key in partial})
        if 'effective_max_unique_publications' in partial:
            result['fast_policy_eval']['effective_max_unique_publications'] = partial['effective_max_unique_publications']
        result.update(rollout_complete=False, partial_rollout=snapshot)
        if 'realtime_replay' in partial:
            result['realtime_replay'] = deepcopy(partial['realtime_replay'])
            if result['realtime_replay'].get('automatic') or result['realtime_replay'].get('version') == 2:
                _finalize_realtime_record(result, case)
        initial_cfg, final_cfg = partial['initial_env_cfg'], partial['final_env_cfg']
        result['actual_task_name'] = final_cfg.get('task_name', initial_cfg.get('task_name'))
        result['actual_env_id'] = final_cfg.get('env_id', initial_cfg.get('env_id'))
        result.update(summarize_seed_fields(initial_cfg, final_cfg, int(case['group_seed'])))
    return result


class JsonlWriter:
    def __init__(self, path: str, *, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not append:
            self.path.unlink()

    def write(self, record: Dict[str, Any]):
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(_to_jsonable(record), ensure_ascii=False) + '\n')


def _stable_resume_value(value: Any) -> str:
    if value is None:
        return ''
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _eval_case_model_resume_key(case: Dict[str, Any], model_name: str | Dict[str, Any]) -> ResumeKey:
    runtime = model_name if isinstance(model_name, dict) else {'name': model_name}
    return (
        eval_task_resume_name(str(case.get('task_name', '') or ''), case_with_transport(case, runtime)),
        _stable_resume_value(case.get('group_seed', '')),
        _stable_resume_value(case.get('env_id', '')),
        str(runtime.get('name', '') or ''),
    ) + identity_suffix(runtime)


def _eval_result_resume_key(record: Dict[str, Any]) -> ResumeKey | None:
    model_name = str(record.get('model_name', '') or '')
    task_name = str(record.get('requested_task_name', record.get('actual_task_name', '')) or '')
    group_seed = record.get('requested_group_seed', record.get('actual_group_seed', None))
    env_id = record.get('requested_env_id', record.get('actual_env_id', ''))
    if not model_name or not task_name or group_seed is None:
        return None
    return (
        eval_task_resume_name(task_name, record),
        _stable_resume_value(group_seed),
        _stable_resume_value(env_id),
        model_name,
    ) + identity_suffix(record)


def _expected_eval_resume_keys(cases: List[Dict[str, Any]], model_runtimes: List[Dict[str, Any]]) -> set[ResumeKey]:
    return {
        _eval_case_model_resume_key(case, model_runtime)
        for case in cases
        for model_runtime in model_runtimes
    }


def _matching_eval_resume_key(record, key, expected_models, cases):
    match = matching_resume_key(record, key, expected_models)
    if match is not None and record.get('status') == 'ok' and 'realtime_replay' in record:
        try:
            _validate_realtime_evidence(record)
        except ValueError:
            return None
    if key is None or match is not None or 'realtime_replay' in record or 'record_realtime_replay' in record:
        return match
    # Unmarked rows can come from sync, unsupported or old realtime runs.
    # Honor skip_existing_results for compatible legacy results. Only strict
    # recording requires a valid schedule to have been recorded previously.
    reset = record.get('reset_info')
    attempt = reset.get('attempt') if isinstance(reset, dict) else None
    observed = {'start_attempt_index': attempt.get('index') if isinstance(attempt, dict) else None,
                'max_attempts': record.get('max_attempts')}
    names = {eval_task_resume_name(key[0], case) for case in cases
             if case.get('task_name') == key[0] and 'record_realtime_replay' not in case
             and 'fast_policy_eval' not in case and realtime_replay_request(case)
             and all(value is None or case.get(field) is None or str(value) == str(case[field])
                     for field, value in observed.items())}
    aliases = {matching_resume_key(record, (name, *key[1:]), expected_models) for name in names}
    aliases.discard(None)
    return aliases.pop() if len(aliases) == 1 else None


def load_existing_eval_results(
    output_path: str,
    cases: List[Dict[str, Any]],
    model_runtimes: List[Dict[str, Any]],
) -> Dict[ResumeKey, Dict[str, Any]]:
    path = Path(output_path)
    if not path.exists():
        return {}

    expected_models = {
        _eval_case_model_resume_key(case, model_runtime): model_runtime
        for case in cases for model_runtime in model_runtimes
    }
    existing: Dict[ResumeKey, Dict[str, Any]] = {}
    with path.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except Exception as exc:
                print(f'[run_api_agent] WARNING: ignoring malformed JSONL line {path}:{line_no}: {exc}')
                continue
            if not isinstance(record, dict) or record.get('status') != 'ok':
                continue
            key = _matching_eval_resume_key(record, _eval_result_resume_key(record), expected_models, cases)
            if key is None:
                continue
            existing[key] = record
    return existing


def compact_eval_results_file(
    output_path: str,
    cases: List[Dict[str, Any]],
    model_runtimes: List[Dict[str, Any]],
) -> int:
    path = Path(output_path)
    if not path.exists():
        return 0

    expected_models = {
        _eval_case_model_resume_key(case, model_runtime): model_runtime
        for case in cases for model_runtime in model_runtimes
    }
    expected_keys = set(expected_models)
    entries: List[Dict[str, Any]] = []
    selected_by_key: Dict[ResumeKey, int] = {}

    with path.open('r', encoding='utf-8') as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except Exception:
                entries.append({'kind': 'raw', 'line': line.rstrip('\n'), 'key': None})
                continue

            key = (_matching_eval_resume_key(record, _eval_result_resume_key(record), expected_models, cases)
                   if isinstance(record, dict) else None)
            entry_index = len(entries)
            entries.append({'kind': 'record', 'record': record, 'key': key})
            if key is None or key not in expected_keys:
                continue

            prev_index = selected_by_key.get(key)
            if prev_index is None:
                selected_by_key[key] = entry_index
                continue

            prev_record = entries[prev_index].get('record', {})
            prev_ok = isinstance(prev_record, dict) and prev_record.get('status') == 'ok'
            cur_ok = record.get('status') == 'ok'
            if cur_ok or not prev_ok:
                selected_by_key[key] = entry_index

    selected_indices = set(selected_by_key.values())
    duplicate_count = 0
    output_lines: List[str] = []
    for index, entry in enumerate(entries):
        key = entry.get('key')
        if key is not None and key in expected_keys and index not in selected_indices:
            duplicate_count += 1
            continue
        if entry.get('kind') == 'raw':
            output_lines.append(str(entry.get('line', '')))
        else:
            output_lines.append(json.dumps(_to_jsonable(entry.get('record', {})), ensure_ascii=False))

    if duplicate_count > 0:
        with path.open('w', encoding='utf-8') as f:
            for line in output_lines:
                f.write(line + '\n')
    return duplicate_count


def write_eval_result(
    writer: JsonlWriter,
    result: Dict[str, Any],
    *,
    replace_existing_by_resume_key: bool = False,
) -> None:
    if not replace_existing_by_resume_key:
        writer.write(result)
        return

    key = _eval_result_resume_key(result)
    if key is None or not writer.path.exists():
        writer.write(result)
        return

    kept_records: List[Dict[str, Any]] = []
    with writer.path.open('r', encoding='utf-8') as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            try:
                existing = json.loads(text)
            except Exception:
                continue
            if not isinstance(existing, dict):
                continue
            if _eval_result_resume_key(existing) == key:
                continue
            kept_records.append(existing)

    kept_records.append(result)
    with writer.path.open('w', encoding='utf-8') as f:
        for item in kept_records:
            f.write(json.dumps(_to_jsonable(item), ensure_ascii=False) + '\n')


class _RealtimeReplayWriter(JsonlWriter):
    """Leave an existing sidecar untouched until the first eligible result."""

    def __init__(self, path: str, *, append: bool):
        self.path = Path(path)
        self._append = append

    def write(self, record):
        encoded = json.dumps(_to_jsonable(record), ensure_ascii=False) + '\n'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a' if self._append else 'w', encoding='utf-8') as stream:
            stream.write(encoded)
        self._append = True


def build_realtime_replay_writer(
    eval_cfg: Dict[str, Any], *, cases: List[Dict[str, Any]] | None = None, append: bool = False,
) -> JsonlWriter | None:
    path = eval_cfg.get('realtime_replay_output_path')
    if path in (None, ''):
        return None
    if not isinstance(path, str):
        raise ValueError('eval.realtime_replay_output_path must be a path string')
    path = path.strip()
    if not path:
        raise ValueError('eval.realtime_replay_output_path must be a nonempty path')
    configured = eval_cfg.get('cases') or []
    default = eval_cfg.get('record_realtime_replay')
    modes = [(case, case.get('record_realtime_replay', default))
             for case in (cases if cases is not None else configured or [{}]) if isinstance(case, dict)]
    if any(mode is True and _has_history_prefix(case.get('history_snapshot')) for case, mode in modes):
        raise ValueError('Realtime replay recording v1 does not support loaded history prefixes')
    if all(mode is False for _, mode in modes):
        raise ValueError('eval.realtime_replay_output_path cannot be used when all recording is disabled')
    target = Path(path).resolve()
    trajectory_cfg = eval_cfg.get('trajectory_save') or {}
    other_paths = [eval_cfg.get('output_path')]
    if isinstance(trajectory_cfg, dict) and _coerce_bool(trajectory_cfg.get('enabled', False), default=False):
        other_paths.append(trajectory_cfg.get('output_path'))
    trajectory_load = eval_cfg.get('trajectory_load') or {}
    if isinstance(trajectory_load, dict):
        other_paths.append(trajectory_load.get('path', trajectory_load.get('input_path')))
    for case in (cases if cases is not None else configured):
        if isinstance(case, dict):
            ref = case.get('trajectory_ref_resolved')
            if isinstance(ref, dict):
                other_paths.append(ref.get('path'))
            other_paths.append(case.get('trajectory_path'))
    if any(value and (Path(value).resolve() == target or Path(str(value).strip()).resolve() == target)
           for value in other_paths):
        raise ValueError('Realtime replay output must be separate from result, trajectory and history input files')
    return _RealtimeReplayWriter(path, append=append)


def maybe_write_realtime_replay_record(
    writer: JsonlWriter | None,
    result: Dict[str, Any],
    *,
    replace_existing_by_resume_key: bool = False,
) -> None:
    if writer is None or 'realtime_replay' not in result:
        return
    try:
        if result['realtime_replay'].get('version') == 2:
            from .fast_replay import compact_fast_replay_record
            compact = compact_fast_replay_record(result)
        else:
            from agent_ark.ark_env.realtime_replay import compact_realtime_record
            compact = compact_realtime_record(result)
    except ValueError as exc:
        if result.get('status') == 'ok':
            raise
        print(f'[run_api_agent] Incomplete realtime replay evidence: {exc}')
        return
    write_eval_result(writer, compact, replace_existing_by_resume_key=replace_existing_by_resume_key)


def write_result_with_realtime_evidence(
    writer: JsonlWriter,
    replay_writer: JsonlWriter | None,
    result: Dict[str, Any],
    *,
    replace_existing_by_resume_key: bool = False,
    replace_replay_by_resume_key: bool = False,
) -> None:
    # Keep the small schedule available even if serializing the large result
    # fails, and still write the ordinary result if the sidecar cannot be saved.
    try:
        maybe_write_realtime_replay_record(replay_writer, result,
                                          replace_existing_by_resume_key=replace_replay_by_resume_key)
    finally:
        write_eval_result(writer, result, replace_existing_by_resume_key=replace_existing_by_resume_key)


def preserve_realtime_result_on_save_failure(result: Dict[str, Any] | None, error: Exception) -> bool:
    if not isinstance(result, dict) or 'realtime_replay' not in result:
        return False
    result.update(status='error', error_type=type(error).__name__, error=str(error),
                  traceback=traceback.format_exc(limit=8))
    return True


def _trajectory_cfg(eval_cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    cfg = eval_cfg.get(key, {}) if isinstance(eval_cfg, dict) else {}
    return dict(cfg or {}) if isinstance(cfg, dict) else {}


def build_trajectory_writer(eval_cfg: Dict[str, Any]) -> TrajectoryJsonlWriter | None:
    save_cfg = _trajectory_cfg(eval_cfg, 'trajectory_save')
    if not _coerce_bool(save_cfg.get('enabled', False), default=False):
        return None
    output_path = str(save_cfg.get('output_path', '') or '').strip()
    if not output_path:
        raise ValueError('eval.trajectory_save.output_path is required when trajectory_save.enabled=true')
    append = _coerce_bool(save_cfg.get('append', False), default=False)
    return TrajectoryJsonlWriter(output_path, append=append)


def _terminal_transition_archive(
    eval_cfg: Dict[str, Any], writer: TrajectoryJsonlWriter | None,
) -> List[Dict[str, Any]] | None:
    save_cfg = _trajectory_cfg(eval_cfg, 'trajectory_save')
    if writer is not None and _coerce_bool(save_cfg.get('include_images', True), default=True):
        return []
    return None


def _trajectory_result_matches_condition(result: Dict[str, Any], save_cfg: Dict[str, Any]) -> bool:
    condition = str(save_cfg.get('condition', 'all') or 'all').strip().lower()
    threshold = float(save_cfg.get('reward_threshold', 0.0) or 0.0)
    if condition in ('all', 'always'):
        return True
    if condition in ('final_success', 'rollout_success'):
        return bool(result.get('rollout_success', False))
    if condition == 'ever_success':
        return bool(result.get('ever_attempt_success', result.get('rollout_success', False)))
    if condition in ('last_attempt_reward_gt', 'score_reward_gt'):
        return float(result.get('last_attempt_reward', result.get('score_reward', 0.0)) or 0.0) > threshold
    if condition == 'best_attempt_reward_gt':
        return float(result.get('best_attempt_reward', 0.0) or 0.0) > threshold
    raise ValueError(f'Unsupported eval.trajectory_save.condition={condition!r}')


def maybe_save_eval_trajectory(
    *,
    env: ArkEnv,
    result: Dict[str, Any],
    case: Dict[str, Any],
    model_runtime: Dict[str, Any],
    eval_cfg: Dict[str, Any],
    writer: TrajectoryJsonlWriter | None,
    terminal_transition_records: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any] | None:
    if writer is None or isinstance(result.get('partial_rollout'), dict):
        return None
    save_cfg = _trajectory_cfg(eval_cfg, 'trajectory_save')
    if not _trajectory_result_matches_condition(result, save_cfg):
        return None

    prefix_attempts = save_cfg.get('prefix_attempts', None)
    if prefix_attempts is not None:
        prefix_attempts = max(0, int(prefix_attempts))
    include_images = _coerce_bool(save_cfg.get('include_images', True), default=True)

    history_snapshot = env.export_finalized_attempts(prefix_attempts=prefix_attempts)
    record = build_eval_trajectory_record(
        result=result,
        case=case,
        model_runtime=model_runtime,
        history_snapshot=history_snapshot,
        prefix_attempts=prefix_attempts,
        include_images=include_images,
        include_agent_trace=_coerce_bool(save_cfg.get('include_agent_trace', True), default=True),
        terminal_transition_records=terminal_transition_records,
    )
    writer.write(record)
    result['trajectory'] = {
        'saved': True,
        'trajectory_id': record.get('trajectory_id'),
        'output_path': str(writer.path),
        'prefix_attempt_count': (record.get('prefix') or {}).get('attempt_count'),
        'target_attempt_index': (record.get('prefix') or {}).get('target_attempt_index'),
    }
    return record


def _case_trajectory_ref(case: Dict[str, Any], load_cfg: Dict[str, Any]) -> Dict[str, Any]:
    ref = case.get('trajectory_ref', None)
    out: Dict[str, Any] = dict(load_cfg or {})
    if isinstance(ref, dict):
        out.update(ref)
    elif isinstance(ref, str) and ref.strip():
        ref_text = ref.strip()
        if ref_text.endswith('.jsonl') or '/' in ref_text or '\\' in ref_text:
            out['path'] = ref_text
        else:
            out['trajectory_id'] = ref_text

    if case.get('trajectory_path', None) not in (None, ''):
        out['path'] = case.get('trajectory_path')
    if case.get('trajectory_id', None) not in (None, ''):
        out['trajectory_id'] = case.get('trajectory_id')
    if case.get('trajectory_index', None) is not None:
        out['index'] = case.get('trajectory_index')
    if case.get('trajectory_prefix_attempts', None) is not None:
        out['prefix_attempts'] = case.get('trajectory_prefix_attempts')
    return out


def apply_trajectory_load_to_cases(cases: List[Dict[str, Any]], eval_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    load_cfg = _trajectory_cfg(eval_cfg, 'trajectory_load')
    load_enabled = _coerce_bool(load_cfg.get('enabled', False), default=False)
    if not load_enabled and not any(
        any(key in case for key in ('trajectory_ref', 'trajectory_path', 'trajectory_id', 'history_snapshot'))
        for case in cases
    ):
        return cases

    out: List[Dict[str, Any]] = []
    for case in cases:
        new_case = deepcopy(case)
        if isinstance(new_case.get('history_snapshot'), dict):
            out.append(new_case)
            continue

        ref_cfg = _case_trajectory_ref(new_case, load_cfg)
        path = str(ref_cfg.get('path', ref_cfg.get('input_path', '')) or '').strip()
        if not path:
            if not load_enabled:
                out.append(new_case)
                continue
            raise ValueError('eval.trajectory_load.path is required when trajectory loading is enabled')

        case_id_filter = ref_cfg.get('case_id', None)
        if case_id_filter is None and ref_cfg.get('trajectory_id', None) is None and ref_cfg.get('index', None) is None:
            case_id_filter = new_case.get('case_id')

        record = load_trajectory_record(
            path,
            trajectory_id=ref_cfg.get('trajectory_id', None),
            case_id=case_id_filter,
            model_name=ref_cfg.get('model_name', None),
            index=ref_cfg.get('index', None),
        )
        prefix_attempts = ref_cfg.get('prefix_attempts', None)
        if prefix_attempts is not None:
            prefix_attempts = max(0, int(prefix_attempts))
        if isinstance(record.get('partial_rollout'), dict):
            raise ValueError('Partial rollout evidence cannot be loaded as a finalized trajectory prefix')
        history_snapshot = history_snapshot_from_record(record, prefix_attempts=prefix_attempts)
        target_attempt_index = ref_cfg.get('start_attempt_index', None)
        if target_attempt_index is None:
            if prefix_attempts is not None:
                target_attempt_index = count_history_prefix_attempts(history_snapshot) + 1
            else:
                target_attempt_index = target_attempt_index_from_record(record, history_snapshot)
        new_case['history_snapshot'] = history_snapshot
        new_case['start_attempt_index'] = max(1, int(target_attempt_index))
        new_case['trajectory_ref_resolved'] = {
            'path': path,
            'trajectory_id': record.get('trajectory_id'),
            'prefix_attempt_count': count_history_prefix_attempts(history_snapshot),
            'target_attempt_index': new_case['start_attempt_index'],
        }
        out.append(new_case)
    return out


def print_summary(results: List[Dict[str, Any]]):
    grouped: Dict[str, Dict[str, Any]] = {}
    for result in results:
        model_name = str(result.get('model_name', 'unknown'))
        stats = grouped.setdefault(model_name, {
            'runs': 0,
            'errors': 0,
            'success_runs': 0,
            'truncated_runs': 0,
            'score_reward_sum': 0.0,
            'rollout_reward_sum': 0.0,
            'ever_success_runs': 0,
        })
        stats['runs'] += 1
        if result.get('status') != 'ok':
            stats['errors'] += 1
            continue
        if result.get('rollout_success'):
            stats['success_runs'] += 1
        if result.get('ever_attempt_success', result.get('rollout_success', False)):
            stats['ever_success_runs'] += 1
        if result.get('rollout_truncated'):
            stats['truncated_runs'] += 1
        stats['score_reward_sum'] += float(result.get('score_reward', result.get('total_reward', 0.0)))
        stats['rollout_reward_sum'] += float(result.get('total_reward', 0.0))

    print('\n=== Evaluation Summary ===')
    for model_name, stats in grouped.items():
        ok_runs = max(0, stats['runs'] - stats['errors'])
        avg_score_reward = (stats['score_reward_sum'] / ok_runs) if ok_runs > 0 else 0.0
        avg_rollout_reward = (stats['rollout_reward_sum'] / ok_runs) if ok_runs > 0 else 0.0
        print(
            f"model={model_name} runs={stats['runs']} ok={ok_runs} errors={stats['errors']} "
            f"final_success={stats['success_runs']} ever_success={stats['ever_success_runs']} "
            f"truncated={stats['truncated_runs']} "
            f"avg_score_reward={avg_score_reward:.4f} avg_rollout_reward={avg_rollout_reward:.4f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate multiple API models on the same AgentArk initial states')
    parser.add_argument(
        '--config',
        type=str,
        default='config/ark_env/eval_seed1.example.yaml',
        help='Path to evaluation config (.yaml/.yml/.json)',
    )
    return parser


def main(args):
    cfg = load_eval_config(args.config)
    env_cfg = dict(cfg['env_cfg'])
    eval_cfg = dict(cfg['eval'])
    hooks_cfg = dict(cfg.get('hooks', {}) or {})

    ensure_runtime_pool_range(
        env_cfg,
        worker_index_base=int(env_cfg.get('worker_index', 0) or 0),
        worker_count=1,
    )

    env_cfg = resolve_runtime_sandbox_cfg(env_cfg)

    model_cfgs = list(cfg.get('models', []) or [])
    validate_player_feedback_eval_contract(model_cfgs, eval_cfg, hooks_cfg)
    cases = apply_trajectory_load_to_cases(build_eval_cases(env_cfg, eval_cfg), eval_cfg)
    model_cfgs = resolve_eval_model_contexts(model_cfgs, cases)
    validate_command_workspaces(cases, model_cfgs)
    hook_manager, action_broker = build_eval_hook_manager(hooks_cfg)
    model_runtimes = build_model_runtimes(
        model_cfgs,
        hooks_cfg=hooks_cfg,
        hook_manager=hook_manager,
        action_broker=action_broker,
    )
    skip_existing_results = _coerce_bool(eval_cfg.get('skip_existing_results', False), default=False)
    from .preflight import preflight_options, run_preflight_jobs

    if preflight_options(eval_cfg) is not None:
        completed = load_existing_eval_results(str(eval_cfg['output_path']), cases, model_runtimes) if skip_existing_results else {}
        pending = ((case, model_cfg) for case in cases for model_cfg, runtime in zip(model_cfgs, model_runtimes)
                   if resolved_agent_name(runtime) == 'codex' and _eval_case_model_resume_key(case, runtime) not in completed)
        run_preflight_jobs(eval_cfg, pending, cases=cases, config_path=args.config)
    realtime_replay_writer = build_realtime_replay_writer(eval_cfg, cases=cases, append=skip_existing_results)
    compacted_existing_results = 0
    if skip_existing_results:
        compacted_existing_results = compact_eval_results_file(
            str(eval_cfg['output_path']),
            cases,
            model_runtimes,
        )
        existing_results_by_key = load_existing_eval_results(
            str(eval_cfg['output_path']),
            cases,
            model_runtimes,
        )
    else:
        existing_results_by_key = {}

    writer = JsonlWriter(str(eval_cfg['output_path']), append=skip_existing_results)
    trajectory_eval_cfg = deepcopy(eval_cfg)
    if skip_existing_results:
        trajectory_save_cfg = trajectory_eval_cfg.get('trajectory_save', {})
        if isinstance(trajectory_save_cfg, dict):
            trajectory_save_cfg = dict(trajectory_save_cfg)
            trajectory_save_cfg['append'] = True
            trajectory_eval_cfg['trajectory_save'] = trajectory_save_cfg
    trajectory_writer = build_trajectory_writer(trajectory_eval_cfg)

    print(f"Loaded {len(model_runtimes)} models and {len(cases)} evaluation cases")
    if skip_existing_results:
        expected_job_count = len(model_runtimes) * len(cases)
        print(
            f"Resuming from {writer.path}: skipped {len(existing_results_by_key)} existing ok results, "
            f"pending {expected_job_count - len(existing_results_by_key)} jobs"
        )
        if compacted_existing_results:
            print(f"Compacted {compacted_existing_results} superseded result records from {writer.path}")
    print(f"Results will be written to {writer.path}")
    if trajectory_writer is not None:
        print(f"Trajectory records will be written to {trajectory_writer.path}")
    if realtime_replay_writer is not None:
        print(f"Realtime replay actions will be written to {realtime_replay_writer.path}")
        for existing in existing_results_by_key.values():
            maybe_write_realtime_replay_record(realtime_replay_writer, existing,
                                               replace_existing_by_resume_key=True)

    results: List[Dict[str, Any]] = list(existing_results_by_key.values())
    stop_on_error = bool(eval_cfg.get('stop_on_error', False))

    hook_manager.start()
    hook_manager.emit(
        'run_start',
        {
            'config_path': args.config,
            'case_count': len(cases),
            'model_count': len(model_runtimes),
            'skipped_existing_job_count': len(existing_results_by_key),
            'compacted_existing_result_count': int(compacted_existing_results),
        },
        source='run_api_agent',
    )
    completed_main_loop = False
    keep_open_on_end = _hook_keep_open_on_end(hooks_cfg)
    try:
        for case in cases:
            print(
                f"\n[case {case['case_id']}] task={case['task_name']} "
                f"group_seed={case['group_seed']} env_id={case.get('env_id', None)}"
            )
            hook_manager.emit('case_start', {k: v for k, v in case.items() if k != '_vision_python_files'},
                              source='run_api_agent')
            for model_runtime in model_runtimes:
                resume_key = _eval_case_model_resume_key(case, model_runtime)
                if skip_existing_results and resume_key in existing_results_by_key:
                    print(
                        f"[model {model_runtime['name']}] skip existing ok result "
                        f"case={case['case_id']} group_seed={case['group_seed']}"
                    )
                    continue

                print(
                    f"[model {model_runtime['name']}] start "
                    f"model={model_runtime['model']} provider={model_runtime.get('provider')} "
                    f"base_url={model_runtime['base_url']}"
                )
                hook_manager.emit(
                    'model_start',
                    {
                        'case_id': case['case_id'],
                        'model_name': model_runtime['name'],
                        'model': model_runtime['model'],
                        'provider': model_runtime.get('provider'),
                    },
                    source='run_api_agent',
                )
                runtime_env_cfg = configure_agent_environment(deepcopy(env_cfg), model_runtime)
                runtime_env_cfg['hook_manager'] = hook_manager
                runtime_env_cfg['hooks'] = hooks_cfg
                env = ArkEnv(runtime_env_cfg)
                result = None
                try:
                    terminal_transition_records = _terminal_transition_archive(eval_cfg, trajectory_writer)
                    result = evaluate_case(
                        env=env,
                        model_runtime=model_runtime,
                        case=case,
                        hook_manager=hook_manager,
                        hooks_cfg=hooks_cfg,
                        terminal_transition_records=terminal_transition_records,
                    )
                    maybe_save_eval_trajectory(
                        env=env,
                        result=result,
                        case=case,
                        model_runtime=model_runtime,
                        eval_cfg=eval_cfg,
                        writer=trajectory_writer,
                        terminal_transition_records=terminal_transition_records,
                    )
                except Exception as e:
                    if not preserve_realtime_result_on_save_failure(result, e):
                        result = build_error_result(model_runtime, case, e)
                    write_result_with_realtime_evidence(
                        writer,
                        realtime_replay_writer,
                        result,
                        replace_existing_by_resume_key=skip_existing_results,
                        replace_replay_by_resume_key=skip_existing_results,
                    )
                    results.append(result)
                    hook_manager.emit('error', result, source='run_api_agent')
                    print(f"[model {model_runtime['name']}] error: {type(e).__name__}: {e}")
                    if stop_on_error:
                        raise
                    continue
                finally:
                    try:
                        close_agent = getattr(model_runtime.get('agent'), 'close', None)
                        if callable(close_agent):
                            close_agent()
                    finally:
                        env.close()

                if result.get('status') != 'ok':
                    write_result_with_realtime_evidence(
                        writer,
                        realtime_replay_writer,
                        result,
                        replace_existing_by_resume_key=skip_existing_results,
                        replace_replay_by_resume_key=skip_existing_results,
                    )
                    results.append(result)
                    hook_manager.emit('error', result, source='run_api_agent')
                    print(
                        f"[model {model_runtime['name']}] error: "
                        f"{result.get('error_type', 'EvaluationError')}: {result.get('error', '')}"
                    )
                    if stop_on_error:
                        raise RuntimeError(
                            f"{result.get('error_type', 'EvaluationError')}: {result.get('error', '')}"
                        )
                    continue

                write_result_with_realtime_evidence(
                    writer,
                    realtime_replay_writer,
                    result,
                    replace_existing_by_resume_key=skip_existing_results,
                    replace_replay_by_resume_key=skip_existing_results,
                )
                results.append(result)
                hook_manager.emit(
                    'model_end',
                    {
                        'case_id': case['case_id'],
                        'model_name': model_runtime['name'],
                        'turns': result['turns'],
                        'rollout_success': result['rollout_success'],
                        'rollout_truncated': result['rollout_truncated'],
                        'total_reward': result['total_reward'],
                    },
                    source='run_api_agent',
                )
                print(
                    f"[model {model_runtime['name']}] done turns={result['turns']} "
                    f"final_success={result['rollout_success']} "
                    f"ever_success={result.get('ever_attempt_success', result['rollout_success'])} "
                    f"truncated={result['rollout_truncated']} "
                    f"score_reward={result.get('score_reward', result['total_reward'])} "
                    f"total_reward={result['total_reward']}"
                )
        hook_manager.emit(
            'run_end',
            {
                'result_count': len(results),
                'new_result_count': len(results) - len(existing_results_by_key),
                'skipped_existing_job_count': len(existing_results_by_key),
                'compacted_existing_result_count': int(compacted_existing_results),
            },
            source='run_api_agent',
        )
        completed_main_loop = True
    finally:
        if not (completed_main_loop and keep_open_on_end and hook_manager.enabled):
            hook_manager.close()

    print_summary(results)
    if keep_open_on_end and hook_manager.enabled:
        try:
            print('\n[AgentArk viewer] keep_open_on_end=true; press Ctrl+C to stop the viewer.')
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            print('\n[AgentArk viewer] stopping')
        finally:
            hook_manager.close()


if __name__ == '__main__':
    main(build_parser().parse_args())
