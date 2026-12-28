"""Model-facing selection for the opt-in realtime Func delegation."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent_ark.interaction.application import ApplicationChoice, ApplicationSpec, selected_func


TOOL_NAME = 'run_fast_policy'
START_BACKGROUND = 'start_background_controller'
STOP_BACKGROUND = 'stop_background_controller'
STATUS_BACKGROUND = 'background_controller_status'
REPLACE_BACKGROUND = 'replace_background_controller'


def _python_environment(files: dict, *, root: Path | None = None) -> dict:
    """Fingerprint approved inputs. On case setup, hash the same bytes we stage."""
    if type(files) is not dict or set(files) != {'base_executables', 'wheelhouse'}:
        raise ValueError('vision_program.python_environment requires base_executables and wheelhouse')
    bases = files['base_executables']
    if (type(bases) is not list or not bases
            or any(type(p) is not str or not p.isprintable() or not Path(p).is_absolute()
                   for p in [*bases, files['wheelhouse']])):
        raise ValueError('Supply absolute base_executables paths and an absolute wheelhouse directory')

    def digest(path, target=None):
        sha = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                sha.update(chunk)
                if target is not None:
                    target.write(chunk)
        return sha.hexdigest()

    try:
        if any(not Path(p).is_file() or not os.access(p, os.X_OK) for p in bases):
            raise ValueError('Expected approved executable Python files')
        hashes = [digest(Path(p)) for p in bases]
        wheels = []
        if root is not None:
            (root / 'wheelhouse').mkdir()
        for path in sorted(Path(files['wheelhouse']).glob('*.whl')):
            meta = path.lstat()
            if (not stat.S_ISREG(meta.st_mode)
                    or getattr(meta, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError('Supply regular wheel files without links')
            if root is None:
                checksum = digest(path)
            else:
                with (root / 'wheelhouse' / path.name).open('xb') as target:
                    checksum = digest(path, target)
            wheels.append((path.name, checksum))
    except OSError:
        raise ValueError('Unable to read approved Python files or stage the wheelhouse') from None
    if not any(name.lower().startswith('numpy-') for name, _ in wheels):
        raise ValueError('The offline wheelhouse must include a NumPy wheel')
    return {'version': 1, 'platform': sys.platform, 'base_sha256': hashes,
            'wheelhouse_sha256': hashlib.sha256(json.dumps(wheels).encode()).hexdigest()}


def _program_exercise(cfg: dict) -> bool:
    exercise = cfg.get('exercise_program', False)
    if type(exercise) is not bool or (exercise and cfg.get('mode') != 'controller'):
        raise ValueError('vision_program.exercise_program must be boolean and requires controller mode if true')
    return exercise


def _background_options(cfg: dict, mode: str) -> dict | None:
    options = cfg.get('background_controller', {})
    if (type(options) is not dict or type(options.get('enabled', False)) is not bool
            or set(options) - {'enabled', 'max_sim_seconds', 'max_wall_seconds', 'max_actions'}):
        raise ValueError('Invalid eval.vision_program.background_controller mapping')
    if not options.get('enabled'):
        return None
    if not cfg.get('enabled') or mode != 'controller':
        raise ValueError('Background control requires an enabled vision program in controller mode')
    limits = {}
    for key, default, maximum in (('max_sim_seconds', 120, 300), ('max_wall_seconds', 180, 600),
                                  ('max_actions', 128, 512)):
        value = options.get(key, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'background_controller.{key} must be an integer in [1, {maximum}]')
        limits[key] = value
    limits['max_sim_ms'] = 1000 * limits.pop('max_sim_seconds')
    return limits


def _publication_limit(cfg: dict) -> int | str:
    from agent_ark.ark_env.vision_program import DEFAULT_MAX_UNIQUE_PUBLICATIONS

    limit = cfg.get('max_unique_publications', DEFAULT_MAX_UNIQUE_PUBLICATIONS)
    if limit != 'auto' and (type(limit) is not int or limit < 1):
        raise ValueError('vision_program.max_unique_publications must be a positive integer or auto')
    return limit


def resolve_vision_publication_limit(program: dict, model_turn_budget: int | None) -> int:
    limit = _publication_limit(program)
    if limit == 'auto':
        if type(model_turn_budget) is not int or model_turn_budget < 1:
            raise ValueError('auto vision publication limits require a positive case model decision budget')
        return model_turn_budget
    return limit


def vision_publication_budget_basis(runtime: dict, runner: dict | None = None, *, resolved=False) -> dict:
    """The known task/runner budgets at planning time, without starting the environment."""
    runner = runner or {}
    wrapper = runtime.get('env_wrapper_cfg')
    wrapper = wrapper if isinstance(wrapper, dict) else {}
    ark = wrapper.get('ark_env')
    ark = ark if isinstance(ark, dict) else {}
    # Match ArkEnv's attempt-resolution order. Raw overrides alone may not
    # contain the selected task's default, so only infer 1 from a full runtime.
    requested_attempts = next((value for value in (runner.get('max_attempts'), runner.get('rollout_max_attempts'),
                                                    runtime.get('max_attempts'), runtime.get('rollout_max_attempts'),
                                                    wrapper.get('max_attempts'), ark.get('max_attempts'))
                               if value is not None), 1 if resolved else None)
    basis = {}
    if requested_attempts is not None:
        try:
            basis['max_attempts'] = max(1, int(requested_attempts))
        except (TypeError, ValueError, OverflowError):
            basis['max_attempts'] = 1
    try:
        steps = int(runtime.get('max_steps_per_attempt'))
    except (TypeError, ValueError, OverflowError):
        steps = 0
    if steps > 0:
        basis['max_steps_per_attempt'] = steps
    return basis


def _program_options(eval_cfg: dict, *, task_exercise: bool = False) -> dict | None:
    cfg = eval_cfg.get('vision_program', {})
    if type(cfg) is not dict or type(cfg.get('enabled', False)) is not bool:
        raise ValueError('eval.vision_program requires a mapping with a boolean enabled field')
    mode = cfg.get('mode', 'trigger')
    background = _background_options(cfg, mode)
    if not cfg.get('enabled'):
        return None
    if not eval_cfg.get('fast_policy') or eval_cfg.get('execution_profile') != 'local_experimental':
        raise ValueError('vision_program requires fast_policy=true and execution_profile=local_experimental')
    if set(cfg) - {'enabled', 'mode', 'max_sim_seconds', 'max_actions_per_delegation', 'exercise_program',
                   'python_environment', 'python_executable', 'background_controller', 'max_unique_publications'}:
        raise ValueError('Unexpected eval.vision_program option')
    if 'python_environment' in cfg and 'python_executable' in cfg:
        raise ValueError('Choose either vision_program.python_executable or vision_program.python_environment')
    if mode not in ('trigger', 'controller'):
        raise ValueError('vision_program.mode must be trigger or controller')
    exercise = _program_exercise(cfg)
    seconds = cfg.get('max_sim_seconds', 20)
    actions = cfg.get('max_actions_per_delegation', 20 if mode == 'controller' else 1)
    if type(seconds) not in (int, float) or not 0.001 <= seconds <= 30:
        raise ValueError('vision_program.max_sim_seconds must be in [0.001, 30]')
    if type(actions) is not int or not 1 <= actions <= (32 if mode == 'controller' else 1):
        raise ValueError('vision_program.max_actions_per_delegation must be 1 for trigger or 1..32 for controller')
    program = {'version': 1, 'execution_profile': 'local_experimental', 'mode': mode,
               'max_sim_ms': int(seconds * 1000), 'max_actions': actions,
               'max_unique_publications': _publication_limit(cfg)}
    if background is not None:
        program['background_controller'] = background
        program['background_model_turns_version'] = 1
        # Keep results produced with different background instructions separate.
        program['background_prompt_version'] = 1
    if 'python_environment' in cfg:
        program['python_environment'] = _python_environment(cfg['python_environment'])
    if exercise:
        # Keep old evaluator-only prompts and their resume keys stable. Task defaults
        # must also work in games that have no menu or setup phase.
        prompt_version = 5 if task_exercise else 3
        if 'python_environment' in cfg:
            prompt_version = 4
        program.update(exercise_program=True, exercise_prompt_version=prompt_version)
    return program


def eval_fast_policy_options(eval_cfg: dict, env_cfg: dict | None = None, *, task_exercise: bool = False) -> dict:
    enabled = eval_cfg.get('fast_policy', False)
    budget = eval_cfg.get('fast_policy_tool_turn_budget')
    if type(enabled) is not bool:
        raise ValueError('eval.fast_policy must be boolean')
    if budget is not None and (not enabled or type(budget) is not int or budget <= 0):
        raise ValueError('eval.fast_policy_tool_turn_budget requires eval.fast_policy=true and a positive integer')
    program = _program_options(eval_cfg, task_exercise=task_exercise)
    if not enabled:
        return {}
    options = {'tool_turn_budget': budget}
    overrides = (env_cfg or {}).get('env_config_overrides') or {}
    params = overrides.get('task_params') if isinstance(overrides, dict) else None
    if isinstance(params, dict) and params.get('fast_policy_input') == 'vision_only':
        from agent_ark.ark_env.realtime import resolve_transport_interval

        # A comparison run must not resume from a structured result or from
        # another requested transport cadence for the same task and seed.
        interval = resolve_transport_interval(overrides)
        realtime = overrides.get('realtime', {})
        options.update(input_mode='vision_only', version=realtime.get('fast_policy_version'),
                       transport_interval_seconds=interval)
    if program:
        if options.get('version') != 2:
            raise ValueError('vision_program requires explicit vision_only and fast_policy_version=2')
        options['vision_program'] = program
        if program.get('max_unique_publications') == 'auto':
            options['publication_budget_basis'] = vision_publication_budget_basis(overrides, env_cfg)
    if isinstance(params, dict) and params.get('vision_controller') is True:
        options['vision_controller'] = True
    case = {'fast_policy_eval': options}
    if program and 'python_environment' in program:
        # Only portable fingerprints belong in fast_policy_eval, receipts and results.
        case['_vision_python_files'] = eval_cfg['vision_program']['python_environment']
    elif program and 'python_executable' in eval_cfg['vision_program']:
        from agent_ark.ark_env.vision_program import probe_python_executable
        executable = eval_cfg['vision_program']['python_executable']
        if isinstance(executable, str):
            executable = os.path.expanduser(os.path.expandvars(executable))
        program['python_executable'] = probe_python_executable(executable)
        case['_vision_python_files'] = {'python_executable': executable}
    return case


def task_fast_policy_options(eval_cfg: dict, task_eval: dict, runtime: dict, *, task_name: str) -> dict:
    """Apply the selected task's opt-in default to the runner's tool policy."""
    from agent_ark.ark_env.realtime import validate_realtime_config

    default = task_eval['fast_policy']
    if type(default) is not bool:
        raise ValueError(f'Task {task_name!r}: eval.fast_policy must be boolean')
    effective_eval = dict(eval_cfg)
    effective_eval.setdefault('fast_policy', default)
    enabled = effective_eval['fast_policy']
    if type(enabled) is not bool:
        raise ValueError('eval.fast_policy must be boolean')

    settings = validate_realtime_config(runtime)
    version = runtime['realtime'].get('fast_policy_version', 0) if settings is not None else 0
    if enabled and version not in (1, 2):
        raise ValueError(f'Task {task_name!r}: eval.fast_policy=true requires realtime.fast_policy_version 1 or 2')
    if not enabled and version != 0:
        raise ValueError(
            f'Task {task_name!r}: eval.fast_policy=false requires realtime.fast_policy_version=0; '
            'when disabling a vision-only profile, also set task_params.fast_policy_input=structured'
        )
    task_exercise = False
    if 'vision_program' in task_eval:
        task_program = task_eval['vision_program']
        if type(task_program) is not dict or type(task_program.get('enabled', False)) is not bool:
            raise ValueError(f'Task {task_name!r}: eval.vision_program requires a mapping with a boolean enabled field')
        if set(task_program) - {'enabled', 'mode', 'max_sim_seconds', 'max_actions_per_delegation',
                                'exercise_program', 'background_controller', 'max_unique_publications'}:
            raise ValueError(
                f'Task {task_name!r}: eval.vision_program may only declare portable program defaults; '
                'set Python environments and execution permissions in the evaluation YAML'
            )
        task_exercise = _program_exercise(task_program)
        if 'max_unique_publications' in task_program:
            _publication_limit(task_program)
        operator_program = eval_cfg.get('vision_program', {})
        if type(operator_program) is not dict:
            raise ValueError('eval.vision_program requires a mapping with a boolean enabled field')

        # Explicit environment overrides may select ordinary actions or
        # structured data instead of the task's default vision-only profile.
        # Suppress just the inherited enable flag; an explicit incompatible
        # operator request still fails the ordinary program validation.
        params = runtime.get('task_params')
        program_defaults = dict(task_program)
        if (not enabled or version != 2 or not isinstance(params, dict)
                or params.get('fast_policy_input') != 'vision_only'):
            program_defaults.pop('enabled', None)
            program_defaults.pop('background_controller', None)
        if ('exercise_program' in task_program and task_program.get('mode') == 'controller'
                and operator_program.get('mode') == 'trigger'):
            # The evaluator selected a fixed action. Drop only the inherited
            # controller settings, so explicit conflicts still fail validation.
            program_defaults.pop('exercise_program')
            program_defaults.pop('max_actions_per_delegation', None)
        if operator_program.get('enabled') is False or operator_program.get('mode') == 'trigger':
            program_defaults.pop('background_controller', None)
        operator_background = operator_program.get('background_controller')
        task_background = program_defaults.get('background_controller')
        if isinstance(task_background, dict) and isinstance(operator_background, dict):
            operator_program = {**operator_program,
                                'background_controller': {**task_background, **operator_background}}
        program = {**program_defaults, **operator_program}
        if (program.get('enabled') is True and 'enabled' not in operator_program
                and effective_eval.get('execution_profile') != 'local_experimental'):
            raise ValueError(
                f'Task {task_name!r} defaults to vision_program; set eval.execution_profile=local_experimental '
                'in the evaluation YAML to authorize local execution, or set eval.vision_program.enabled=false'
            )
        effective_eval['vision_program'] = program
    return eval_fast_policy_options(effective_eval, {'env_config_overrides': runtime}, task_exercise=task_exercise)


def case_with_transport(case: dict, model: dict) -> dict:
    """Version live requests only. Historical records retain their original transport."""
    options = case.get('fast_policy_eval')
    program = options.get('vision_program') if isinstance(options, dict) else None
    if not isinstance(program, dict):
        return case
    if 'max_unique_publications' not in program and not model.get('replay'):
        program = dict(program, max_unique_publications=_publication_limit(program))
        options = dict(options, vision_program=program)
    if program.get('max_unique_publications') == 'auto' and 'publication_attempt_request' not in options:
        options = dict(options, publication_attempt_request=realtime_replay_request(case))
    if program.get('python_environment'):
        from .evaluation_identity import resolved_agent_name
        if resolved_agent_name(model) == 'codex':
            from agent_ark.agent.codex_agent import CodexAgent
            program = dict(program, codex_transport_version=CodexAgent.PYTHON_WORKSPACE_TRANSPORT_VERSION)
            options = dict(options, vision_program=program)
    if options is not case['fast_policy_eval']:
        return dict(case, fast_policy_eval=options)
    return case


def eval_task_resume_name(task_name: str, case_or_result: dict) -> str:
    options = case_or_result.get('fast_policy_eval')
    name = (json.dumps([task_name, TOOL_NAME, 1, options.get('tool_turn_budget')], separators=(',', ':'))
            if isinstance(options, dict) else task_name)
    if isinstance(options, dict) and options.get('input_mode') == 'vision_only':
        name = json.dumps([name, 'vision_only', options.get('version'), options.get('transport_interval_seconds')],
                          separators=(',', ':'))
    if isinstance(options, dict) and 'vision_program' in options:
        program = options['vision_program']
        name = json.dumps([name, 'vision_program', program], sort_keys=True,
                          separators=(',', ':'))
        if isinstance(program, dict) and program.get('max_unique_publications') == 'auto':
            request = options.get('publication_attempt_request')
            if not isinstance(request, dict):
                request = realtime_replay_request(case_or_result) if 'task_name' in case_or_result else {}
            basis = options.get('publication_budget_basis', {})
            if basis or request:
                name = json.dumps([name, 'publication_budget_basis', basis,
                                   'publication_attempt_request', request], sort_keys=True,
                                  separators=(',', ':'))
    if isinstance(options, dict) and options.get('vision_controller') is True:
        name = json.dumps([name, 'vision_controller', True], separators=(',', ':'))
    replay = case_or_result.get('realtime_replay')
    mode = case_or_result.get('record_realtime_replay')
    if mode is False:
        return json.dumps([name, 'realtime_replay', False], separators=(',', ':'))
    request = case_or_result.get('realtime_replay_request')
    if not isinstance(request, dict):
        request = (realtime_replay_request(case_or_result) if 'task_name' in case_or_result else {})
    automatic = isinstance(replay, dict) and replay.get('automatic') is True
    version = replay.get('version') if isinstance(replay, dict) else None
    if mode is True or (version in (1, 2) and not automatic):
        # A completed legacy result has no dispatch ledger and cannot satisfy
        # an explicitly requested replay recording run.
        return json.dumps([name, 'realtime_replay', version or (2 if isinstance(options, dict) else 1),
                           request.get('start_attempt_index'),
                           request.get('max_attempts')], separators=(',', ':'))
    # Default runs retain the ordinary key. Separate explicit attempt overrides
    # so two schedules sharing a task and seed cannot overwrite one another.
    if request and not options and (automatic or 'task_name' in case_or_result):
        return json.dumps([name, 'automatic_realtime_replay', 1, request.get('start_attempt_index'),
                           request.get('max_attempts')], separators=(',', ':'))
    return name


def realtime_replay_request(case: dict) -> dict:
    """Keep explicit attempt overrides distinct from the effective run budget."""
    return {key: str(case[key]) for key in ('start_attempt_index', 'max_attempts')
            if case.get(key) is not None}


def _policy_id(value: Any) -> str:
    if type(value) is not str or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('policy_id must be the published SHA-256 identifier')
    return value


def build_fast_policy_submission(manifest: dict, program: dict | None = None) -> ApplicationChoice:
    """Turn the verified public capability into a final selection spec."""
    version = manifest.get('version')
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported fast-policy manifest version')
    scoped = version == 2
    vision_only = manifest.get('input_mode') == 'vision_only'
    fields = {} if scoped else manifest['fields']
    cameras = [] if scoped else manifest['cameras']
    if program and (not scoped or not vision_only):
        raise ValueError('vision_program requires a vision_only v2 capability')

    def normalize(request: dict) -> tuple[dict, dict]:
        keys = {'action', 'source', 'fields', 'camera_ids', 'wait_ms', 'tail_ms'}
        if program:
            keys.add('policy_id')
            if ('source' in request) == ('policy_id' in request):
                raise ValueError('Supply exactly one of source and policy_id')
        if set(request) - keys:
            raise ValueError('Unexpected argument')
        action = request.get('action')
        if (type(action) is not dict or set(action) != {'name', 'arguments'}
                or type(action['name']) is not str or not action['name'].strip()
                or type(action['arguments']) is not dict):
            raise ValueError('action must contain a function name and a JSON arguments object')
        if 'policy_id' in request:
            rule = {'policy_id': _policy_id(request['policy_id'])}
        else:
            source = request.get('source')
            if type(source) is not str or not source.strip():
                raise ValueError('source must contain a nonempty on_sample rule')
            try:
                size = len(source.encode('utf-8'))
            except UnicodeEncodeError:
                raise ValueError('source must contain valid UTF-8 text') from None
            if size > 4096:
                raise ValueError('source must be at most 4096 UTF-8 bytes')
            rule = {'source': source}
        names = request.get('fields', [])
        if (type(names) is not list or len(names) > 32
                or any(type(name) is not str or not name or len(name) > 64
                       or (not scoped and name not in fields) for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('fields must contain unique sensor names')
        camera_ids = request.get('camera_ids', [])
        if (type(camera_ids) is not list or len(camera_ids) > 1
                or any(type(camera) is not int or (scoped and not 0 <= camera < 1024)
                       or (not scoped and camera not in cameras) for camera in camera_ids)):
            raise ValueError('camera_ids must contain zero or one camera from the manifest')
        if vision_only and (names or len(camera_ids) != 1):
            raise ValueError('vision_only requires exactly one advertised camera and no fields')
        limit = program['max_sim_ms'] if 'policy_id' in rule else 30000
        wait_ms = request.get('wait_ms', min(5000, limit))
        tail_ms = request.get('tail_ms', 0)
        if type(wait_ms) is not int or not 1 <= wait_ms <= limit:
            raise ValueError(f'wait_ms must be an integer from 1 to {limit}')
        if type(tail_ms) is not int or not 0 <= tail_ms <= 15000:
            raise ValueError('tail_ms must be an integer from 0 to 15000')
        return action, {'action': action, **rule, 'fields': names, 'camera_ids': camera_ids,
                        'wait_ms': wait_ms, 'tail_ms': tail_ms}

    schema = {
        'type': 'object',
        'properties': {
            'action': {
                'type': 'object',
                'description': 'The fixed Func action to dispatch if the rule triggers.',
                'properties': {
                    'name': {'type': 'string'},
                    'arguments': {'type': 'object', 'additionalProperties': True},
                },
                'required': ['name', 'arguments'],
                'additionalProperties': False,
            },
            'source': {
                'type': 'string', 'maxLength': 4096,
                'description': 'Python subset source defining on_sample(sample, state).',
            },
            'fields': {'type': 'array', 'items': {
                'type': 'string', **({'enum': list(fields)} if fields else {}),
            }},
            'camera_ids': {'type': 'array', 'items': {
                'type': 'integer', **({'enum': cameras} if cameras else {}),
            }},
            'wait_ms': {'type': 'integer', 'minimum': 1, 'maximum': 30000},
            'tail_ms': {'type': 'integer', 'minimum': 0, 'maximum': 15000},
        },
        'required': ['action', 'source'],
        'additionalProperties': False,
    }
    if vision_only:
        del schema['properties']['fields']
        schema['properties']['camera_ids']['description'] = 'Select exactly one advertised camera ID.'
        schema['required'].append('camera_ids')
    if program:
        schema['required'].remove('source')
        schema['properties']['policy_id'] = {'type': 'string'}
        schema['oneOf'] = [{'required': ['source']}, {'required': ['policy_id']}]
    spec = ApplicationSpec(
        TOOL_NAME,
        'Finish this decision by selecting one ordinary Func action and a rule that determines '
        'when to dispatch it. The host runs the rule after the decision and dispatches the fixed '
        'action at most once. A receipt and an ordinary observation follow.',
        json.dumps(schema, ensure_ascii=False, separators=(',', ':')),
    )
    instructions = (
        'run_fast_policy evaluates on_sample once per newly received sample while the simulation '
        'continues. Samples can be skipped. Define exactly one def on_sample(sample, state): '
        'and return "wait", "trigger", or "finish" on every path. "wait" watches another sample, '
        '"trigger" dispatches the fixed action once, and "finish" ends without dispatch. '
        + ('' if vision_only else 'Read only subscribed names through sample["name"]. ')
        + 'Store small scalar values between samples '
        'using state["key"] = value. Missing values return None. Use local assignments, if/elif/else, '
        'comparisons, boolean logic, numeric arithmetic (including modulo), and abs(x). No imports, '
        'loops, or arbitrary Python calls are available. '
        + ('Vision-only mode requires camera_ids with one current camera ID and no fields. '
           'Only RGB and timing reach the rule. sample["time_s"] is simulation time in seconds, '
           'sample["seq"] the observation sequence, sample["skipped"] the number of skipped '
           'observations since the previous evaluated frame or delegation start. Use actual time '
           'differences to estimate speed. No rule runs on a missing frame. '
           'Use rgb_blob(metric,x,y,w,h,r_min,g_min,b_min,r_max,g_max,b_max) to find pixels inside '
           'an inclusive RGB range in an in-bounds rectangle (integer coordinates and colors). '
           'Metric "count" counts matching pixels. For the largest 8-connected matching region, '
           '"area" gives pixel count, "cx" and "cy" give center coordinates in the full image '
           '(0 area and None coordinates if absent). Repeated metrics share one scan. Limit total '
           'scans to 2097152 pixels per frame, 16384 horizontal color runs per scan and '
           'pixel/roi_mean to 4096 pixels combined. Prefer a tight region around the target. '
           if vision_only else 'The optional fields and camera_ids lists default to empty. Select at most one camera. ')
        + 'When subscribed, the rule can read '
        'rgb_width/rgb_height and pixel(x,y,channel) or roi_mean(x,y,width,height,channel). '
        'Pixels use a zero-based top-left origin, channels 0/1/2 for red/green/blue, and values '
        'from 0 to 255. '
        + ('' if vision_only else 'Missing frames return None from the pixel functions and dimensions of 0. ')
        + 'wait_ms (default 5000) limits waiting for a trigger. tail_ms (default 0) requests additional '
        'observation after action completion. Both are simulation milliseconds. A receipt distinguishes '
        'dispatch and completion from rejections, timeouts, and episode termination. '
    )
    if scoped:
        instructions += ('Use the current decision\'s Fast policy capability. Submit a rule only when it is '
                         + ('ready, using its listed camera and action names. ' if vision_only else
                            'ready, using its listed sensors, camera, and action names. ')
                         + 'Otherwise use an ordinary Func action.')
    else:
        instructions += ('The manifest below lists the available sensors and camera IDs.\n'
                         + json.dumps({'fields': fields, 'cameras': cameras}, ensure_ascii=False, separators=(',', ':')))
    if program:
        instructions = (
            'Choose exactly one of source and policy_id. A published policy_id runs the Python callback '
            'described under publish_policy with wait, trigger or finish, never dynamic actions here. '
            f'For policy_id the maximum wait_ms is {program["max_sim_ms"]}. '
            'For inline source only, the following restricted rule language applies. ' + instructions
        )
    return ApplicationChoice(spec, instructions, normalize)


def _environment_instructions(environment: dict) -> str:
    names = ', '.join(f'AGENTARK_PYTHON_{i}' for i in range(1, len(environment['base_sha256']) + 1))
    if os.name == 'nt':
        create = '& $env:AGENTARK_PYTHON_1 -m venv .venv'
        python = '.venv/Scripts/python.exe'
    else:
        create = '"$AGENTARK_PYTHON_1" -m venv .venv'
        python = '.venv/bin/python'
    return (
        'Optionally supply python_executable to use your own workspace virtual environment. '
        'Omit it for the host Python. Approved base interpreter variables for venv creation are '
        f'{names}. Choose a compatible base. For example, run `{create}` then '
        f'`./{python} -m pip install --no-index --find-links wheelhouse numpy`. '
        'Add other dependencies from the local wheelhouse as needed. Test your code with the same '
        f'interpreter and submit "{python}" as python_executable. Use a standard isolated venv, '
        'without system site packages or startup hooks. Keep the environment unchanged after publication. '
    )


def build_application_choices(manifest: dict, program: dict | None) -> tuple[ApplicationChoice, ...]:
    """Declare only the final decisions authorized for the current rollout."""
    choices = [build_fast_policy_submission(manifest, program)]
    if not program:
        return tuple(choices)

    def declare(name, description, instructions, properties, required, normalize, *, objective=''):
        schema = {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}
        spec = ApplicationSpec(name, description, json.dumps(schema, separators=(',', ':')))
        choices.append(ApplicationChoice(spec, instructions, normalize, objective=objective))

    def integer(minimum, maximum):
        return {'type': 'integer', 'minimum': minimum, 'maximum': maximum}

    def bounded_window(properties):
        def normalize(request):
            if set(request) != set(properties):
                raise ValueError('Supply exactly the declared fields')
            for name, spec in properties.items():
                value = request[name]
                if name == 'policy_id':
                    _policy_id(value)
                elif type(value) is not int or not spec['minimum'] <= value <= spec['maximum']:
                    raise ValueError(f'{name} must be an integer in the advertised range')
            return None, dict(request)
        return normalize

    environment = program.get('python_environment')
    publication = {'entrypoint': {'type': 'string'},
                   'assets': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 32}}
    dependencies = 'Dependencies must be installed in the host Python. '
    if environment:
        publication['python_executable'] = {
            'type': 'string', 'description': 'Workspace-relative venv interpreter path with forward slashes.',
        }
        dependencies = _environment_instructions(environment)
    elif 'python_executable' in program:
        runtime = program['python_executable']
        dependencies = (
            f"Policies run in a preconfigured Python {runtime['python_version']} environment with "
            f"NumPy {runtime['numpy_version']}. The workspace shell is configured separately. "
            "Installing packages in the workspace does not change the policy interpreter. "
        )

    def publish(request):
        if set(request) - set(publication):
            raise ValueError('Unexpected publication argument')
        entry = request.get('entrypoint')
        assets = request.get('assets', [])
        if (type(entry) is not str or not entry.endswith('.py') or type(assets) is not list
                or len(assets) > 32 or any(type(name) is not str for name in assets)):
            raise ValueError('Expected an entrypoint .py file and at most 32 asset files')
        arguments = {'entrypoint': entry, 'assets': assets}
        if 'python_executable' in request:
            from agent_ark.ark_env.vision_program import validate_python_executable_path
            arguments['python_executable'] = validate_python_executable_path(request['python_executable'])
        return None, arguments

    window = {'camera_id': integer(0, 1023), 'max_sim_ms': integer(1, program['max_sim_ms'])}
    capture = {**window, 'max_frames': integer(1, 64)}
    background = program.get('background_controller')
    background_instructions = (
        ' For ongoing background control, let the host enforce routine time and action limits. '
        'Return "wait" during temporary uncertainty or a transition to keep sampling. '
        'Return "finish" when you intentionally want to hand back control, for example when '
        'the objective is complete or safe operation requires a handoff.'
        if background else ''
    )
    publication_instructions = ''
    from agent_ark.ark_env.vision_program import DEFAULT_MAX_UNIQUE_PUBLICATIONS
    publication_limit = program.get('max_unique_publications')
    if publication_limit not in (None, DEFAULT_MAX_UNIQUE_PUBLICATIONS):
        if publication_limit == 'auto':
            publication_instructions = (
                ' The unique program limit matches this case\'s model decision budget. '
                'The cumulative byte quota counts identical file content only once.'
            )
        else:
            publication_instructions = f' This case allows {publication_limit} unique program versions.'
        publication_instructions += ' Republishing identical paths, contents and Python runtime returns the previous policy ID.'
    declare('capture_frames', 'Collect authorized RGB frames without dispatching an action.',
            'Select one current camera. Frames and an index with file, seq and time_s are saved under '
            'your workspace. Inspect the PNGs and index to design or test your program. The simulation '
            'continues while you work. Capture and publication each use one decision.',
            capture, list(capture), bounded_window(capture))
    declare('publish_policy', 'Snapshot your Python entrypoint and optional assets and receive a policy_id.',
            'Use workspace-relative files with forward slashes. Maximum 256 KiB entrypoint, 32 assets per '
            'program and 256 MiB across publications. Define def on_sample(rgb, sample, state) where rgb is '
            'a read-only NumPy uint8 [height,width,3] RGB array, sample has time_s, seq and skipped, and '
            f'state is a dict for this delegation. {dependencies}Only '
            'published files accompany the program. The worker starts once per delegation (5 s startup, '
            '120 ms per sample). Return "wait" to keep observing or "finish" to stop. For a fixed action '
            'return "trigger" to dispatch it. Files and policy IDs persist across attempts in this case.'
            + publication_instructions + background_instructions,
            publication, ['entrypoint'], publish)
    if program['mode'] == 'controller':
        objective = (
            'Your task is to play the actual game with a live visual controller.\n'
            'First decision only: submit capture_frames for a short sample from an authorized camera '
            'as soon as it is ready. On the next decision, use the workspace shell to write and test '
            'your own Python controller on those frames, then submit publish_policy. Promptly submit '
            'run_controller with its policy_id to operate the physical controls through the menu and '
            'enter active play.\n'
            'Then capture gameplay frames and run a controller that chooses multiple physical actions '
            'from live gameplay pixels. Use receipts to adjust and retry. Prefer controllers over long '
            'sequences of individual commands. No blind timed macros. Submit one brief block per turn.'
            if program.get('exercise_program') else ''
        )
        if objective and program.get('exercise_prompt_version') == 5:
            objective = (
                'Play the task with your own live visual controller. First decision only: submit capture_frames '
                'for a short sample from an authorized camera as soon as it is ready. On the next decision, '
                'use the workspace shell to write and test your own Python controller on those frames, '
                'then submit publish_policy. Handle any necessary setup and use run_controller with its '
                'policy_id to choose successive authorized actions from live task pixels. Use captures '
                'and receipts to adjust and retry. No blind timed macros. Submit one choice per turn.'
            )
        if objective and environment:
            objective = (
                'Play the task with your own live visual controller. First decision only: submit capture_frames '
                'for a short sample from an authorized camera as soon as it is ready. On the next decision, '
                'use the workspace shell to create your own Python venv with an approved base, install '
                'NumPy and any needed local wheels, and write and test your controller on those frames. '
                'Submit publish_policy with your relative python_executable, then run_controller with its '
                'policy_id. Handle any setup needed, then use live task pixels to select successive '
                'authorized actions. Use captures and receipts to adjust and retry. No blind timed macros. '
                'Submit one brief block per turn.'
            )
        control = {**window, 'max_actions': integer(1, program['max_actions']), 'policy_id': {'type': 'string'}}
        if objective and background:
            objective += (' Once ready for ongoing control, use start_background_controller. '
                          'Use background_controller_status or publish_policy while it continues to run. '
                          'Request stop_background_controller for ordinary actions or '
                          'replace_background_controller to switch to a published policy.')
        declare('run_controller', 'Run a published policy on one current camera for bounded ordinary actions.',
                'In this mode return {"name":"FuncName","arguments":{...}} instead of "trigger" to select '
                'one permitted Func per sample. Use only actions in the current ready scope. Each dispatched '
                'action consumes the ordinary step budget. The delegation stops on scope or attempt changes, '
                'termination or either limit. Use actual simulation times since frames can be skipped.'
                + (' Use this foreground tool for bounded trials such as calibrating controls.' if background else ''),
                control, list(control), bounded_window(control), objective=objective)
        if background:
            start = {'camera_id': window['camera_id'], 'policy_id': {'type': 'string'}}
            declare(START_BACKGROUND, 'Start ongoing background control with a published policy.',
                    'Use one published policy and an authorized camera. The policy keeps running across '
                    'model decisions until you request a handoff, the policy returns "finish", '
                    'a session limit is reached, the scope or attempt ends, or a fault stops control. '
                    'Every dispatched physical action spends the ordinary task action budget. '
                    'Status reads and publishing a candidate keep the current policy running with its Python state. '
                    'Request stop before direct actions.',
                    start, list(start), bounded_window(start))
            declare(STATUS_BACKGROUND, 'Read the latest settled observation while the policy continues.',
                    'This read does not consume a physical action or stop a live policy.',
                    {}, [], bounded_window({}))
            declare(REPLACE_BACKGROUND, 'Replace the live controller with another published policy.',
                    'Prepare and publish the new policy while the old one runs. Request this switch '
                    'explicitly. The old policy finishes its reserved action, and the new one uses fresh frames.',
                    start, list(start), bounded_window(start))
            declare(STOP_BACKGROUND, 'Regain control and receive a fresh observation.',
                    'When the background policy is active, request a stop, then inspect the resulting '
                    'observation before issuing a new action. The confirmed current physical action is '
                    'allowed to finish. Use task actions to release held controls when needed.',
                    {}, [], bounded_window({}))
    return tuple(choices)


@contextmanager
def vision_workspace(agent: Any, program: dict, *, python_files=None, model_turn_budget=None):
    """One shell and publication registry per live, single-seat case, including all its attempts."""
    from agent_ark.ark_env.vision_program import VisionWorkspace, probe_python_executable

    parent = getattr(agent, 'command_workspace_parent', None)
    with TemporaryDirectory(prefix='agentark-program-', dir=parent) as directory:
        root = Path(directory)
        options = {}
        worker_options = dict(max_unique_publications=resolve_vision_publication_limit(program, model_turn_budget),
                              deduplicate_program_bytes=program.get('max_unique_publications') == 'auto')
        if 'python_environment' in program:
            if _python_environment(python_files, root=root) != program['python_environment']:
                raise ValueError('Approved Python inputs changed since case preparation')
            options['base_executables'] = tuple(python_files['base_executables'])
        elif 'python_executable' in program:
            if (type(python_files) is not dict or set(python_files) != {'python_executable'}
                    or type(program['python_executable']) is not dict):
                raise ValueError('Missing approved Python executable for this case')
            probe_python_executable(python_files['python_executable'], expected=program['python_executable'])
            worker_options.update(python_executable=python_files['python_executable'],
                                  python_fingerprint=program['python_executable'])
        with VisionWorkspace(root, backend=program['execution_profile'], **options, **worker_options) as workspace:
            with agent.application_workspace(workspace.root, **options):
                yield workspace


def fast_policy_scope_context(manifest: dict) -> str:
    if manifest['scope_id'] is None:
        return 'Fast policy capability for this decision: inactive. Use ordinary actions.'
    public_data = {key: manifest[key] for key in ('scope_id', 'ready', 'fields', 'cameras', 'actions')}
    return ('Fast policy capability for this decision: '
            + json.dumps(public_data, ensure_ascii=False, separators=(',', ':')))


def program_step_audit(workspace, step_info: dict, previous_realtime: dict | None) -> dict:
    """Record host-side evidence only. A model decision may send zero or more actions."""
    audit = {}
    publication = step_info.get('publish_policy')
    if isinstance(publication, dict) and publication.get('status') == 'published':
        audit['published_program'] = workspace.resolve(publication['policy_id']).audit()
    receipt = step_info.get('controller') or step_info.get('fast_policy') or {}
    delta = receipt.get('logical_actions_delta')
    if delta is None:
        # Ordinary Func: use the completed attempt's metadata, even on auto-reset.
        before = (previous_realtime or {}).get('logical_actions')
        after = step_info.get('sub_env', {}).get('step', {}).get('realtime', {}).get('logical_actions')
        if type(before) is int and type(after) is int:
            delta = after - before
    if delta is not None:
        audit['logical_actions_delta'] = delta
    return audit


def step_fast_policy(env: Any, code_act: dict, info: dict, *, choices=(), workspace=None):
    selections = [
        payload['action_selection'] for payload in code_act.values()
        if isinstance(payload, dict) and 'action_selection' in payload
    ]
    if not selections:
        return env.step(code_act, info=info), None
    selection = selections[0]
    if (len(code_act) != 1 or not isinstance(selection, dict) or set(selection) != {'name', 'arguments'}
            or type(selection['arguments']) is not dict):
        raise RuntimeError('Expected one standalone application selection')
    name = selection['name']
    choice = next((item for item in choices if item.spec.name == name), None)
    if choice is None:
        raise RuntimeError('Fast-policy selection is not available for this case')
    # Enforce the same declaration and local budgets even for a custom adapter.
    action, request = choice.normalize(selection['arguments'])
    selection = {'name': name, 'arguments': request}
    if next(iter(code_act.values())).get('action') != selected_func(action):
        raise RuntimeError('Action does not match the selected Func')
    if action is None and workspace is None:
        raise RuntimeError('Program choices require an active workspace')
    if name == 'capture_frames':
        return env.capture_frames(workspace=workspace, **request, info=info), selection
    if name == 'publish_policy':
        return env.publish_policy(workspace=workspace, **request, info=info), selection
    if name in (STOP_BACKGROUND, STATUS_BACKGROUND, REPLACE_BACKGROUND):
        return env.reject_vision_program(status='invalid_request', info=info), selection
    program = None
    if 'policy_id' in request:
        if workspace is None:
            raise RuntimeError('Published policies require an active workspace')
        try:
            program = workspace.resolve(request['policy_id'])
        except ValueError:
            return env.reject_vision_program(status='unknown_policy', info=info), selection
    if name == START_BACKGROUND:
        manifest = env.fast_policy_manifest()
        if (not manifest or not manifest.get('ready')
                or manifest.get('scope_revision') != info.get('fast_policy_scope_revision')
                or request['camera_id'] not in manifest['cameras']):
            return env.reject_vision_program(status='invalid_request', info=info), selection
        return env.arm_background_controller(workspace=workspace, info=info), selection
    if name == 'run_controller':
        return env.run_controller(
            program=program, camera_id=request['camera_id'], max_sim_ms=request['max_sim_ms'],
            max_actions=request['max_actions'], info=info,
        ), selection
    if name != TOOL_NAME:
        raise RuntimeError('Unknown application choice')
    return env.run_fast_policy(
        code_act, source=request.get('source'), fields=request['fields'], camera_ids=request['camera_ids'],
        **({'program': program} if program is not None else {}),
        wait_seconds=request['wait_ms'] / 1000, tail_seconds=request['tail_ms'] / 1000, info=info,
    ), selection
