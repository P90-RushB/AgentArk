"""Model-facing selection for the opt-in realtime Func delegation."""
from __future__ import annotations

import json
from typing import Any

from agent_ark.agent.simple_agent.action_submission import AlternateSubmission
from agent_ark.agent.simple_agent.types import ToolSpec


TOOL_NAME = 'run_fast_policy'


def eval_fast_policy_options(eval_cfg: dict) -> dict:
    enabled = eval_cfg.get('fast_policy', False)
    budget = eval_cfg.get('fast_policy_tool_turn_budget')
    if type(enabled) is not bool:
        raise ValueError('eval.fast_policy must be boolean')
    if budget is not None and (not enabled or type(budget) is not int or budget <= 0):
        raise ValueError('eval.fast_policy_tool_turn_budget requires eval.fast_policy=true and a positive integer')
    return {'fast_policy_eval': {'tool_turn_budget': budget}} if enabled else {}


def eval_task_resume_name(task_name: str, case_or_result: dict) -> str:
    options = case_or_result.get('fast_policy_eval')
    name = (json.dumps([task_name, TOOL_NAME, 1, options.get('tool_turn_budget')], separators=(',', ':'))
            if isinstance(options, dict) else task_name)
    replay = case_or_result.get('realtime_replay')
    mode = case_or_result.get('record_realtime_replay')
    if mode is False:
        return json.dumps([name, 'realtime_replay', False], separators=(',', ':'))
    request = case_or_result.get('realtime_replay_request')
    if not isinstance(request, dict):
        request = (realtime_replay_request(case_or_result) if 'task_name' in case_or_result else {})
    automatic = isinstance(replay, dict) and replay.get('automatic') is True
    if mode is True or (isinstance(replay, dict) and replay.get('version') == 1 and not automatic):
        # A completed legacy result has no dispatch ledger and cannot satisfy
        # an explicitly requested replay recording run.
        return json.dumps([name, 'realtime_replay', 1, request.get('start_attempt_index'),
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


def build_fast_policy_submission(manifest: dict) -> AlternateSubmission:
    """Turn the verified public capability into a final selection spec."""
    version = manifest.get('version')
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Unsupported fast-policy manifest version')
    scoped = version == 2
    fields = {} if scoped else manifest['fields']
    cameras = [] if scoped else manifest['cameras']

    def normalize(request: dict) -> tuple[dict, dict]:
        if set(request) - {'action', 'source', 'fields', 'camera_ids', 'wait_ms', 'tail_ms'}:
            raise ValueError('Unexpected argument')
        action = request.get('action')
        if (type(action) is not dict or set(action) != {'name', 'arguments'}
                or type(action['name']) is not str or not action['name'].strip()
                or type(action['arguments']) is not dict):
            raise ValueError('action must contain a function name and a JSON arguments object')
        source = request.get('source')
        if type(source) is not str or not source.strip():
            raise ValueError('source must contain a nonempty on_sample rule')
        try:
            size = len(source.encode('utf-8'))
        except UnicodeEncodeError:
            raise ValueError('source must contain valid UTF-8 text') from None
        if size > 4096:
            raise ValueError('source must be at most 4096 UTF-8 bytes')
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
        wait_ms = request.get('wait_ms', 5000)
        tail_ms = request.get('tail_ms', 0)
        if type(wait_ms) is not int or not 1 <= wait_ms <= 30000:
            raise ValueError('wait_ms must be an integer from 1 to 30000')
        if type(tail_ms) is not int or not 0 <= tail_ms <= 15000:
            raise ValueError('tail_ms must be an integer from 0 to 15000')
        return action, {'action': action, 'source': source, 'fields': names, 'camera_ids': camera_ids,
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
    spec = ToolSpec(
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
        'Read only subscribed names through sample["name"]. Store small scalar values between samples '
        'using state["key"] = value. Missing values return None. Use local assignments, if/elif/else, '
        'comparisons, boolean logic, numeric arithmetic (including modulo), and abs(x). No imports, '
        'loops, or arbitrary Python calls are available. The optional fields and camera_ids lists '
        'default to empty. Select at most one camera. When subscribed, the rule can read '
        'rgb_width/rgb_height and pixel(x,y,channel) or roi_mean(x,y,width,height,channel). '
        'Pixels use a zero-based top-left origin, channels 0/1/2 for red/green/blue, and values '
        'from 0 to 255. Missing frames return None from the pixel functions and dimensions of 0. '
        'wait_ms (default 5000) limits waiting for a trigger. tail_ms (default 0) requests additional '
        'observation after action completion. Both are simulation milliseconds. A receipt distinguishes '
        'dispatch and completion from rejections, timeouts, and episode termination. '
    )
    if scoped:
        instructions += ('Use the current decision\'s Fast policy capability. Submit a rule only when it is '
                         'ready, using its listed sensors, camera, and action names. Otherwise use submit_action.')
    else:
        instructions += ('The manifest below lists the available sensors and camera IDs.\n'
                         + json.dumps({'fields': fields, 'cameras': cameras}, ensure_ascii=False, separators=(',', ':')))
    return AlternateSubmission(spec, instructions, normalize)


def fast_policy_scope_context(manifest: dict) -> str:
    if manifest['scope_id'] is None:
        return 'Fast policy capability for this decision: inactive. Use ordinary actions.'
    public_data = {key: manifest[key] for key in ('scope_id', 'ready', 'fields', 'cameras', 'actions')}
    return ('Fast policy capability for this decision: '
            + json.dumps(public_data, ensure_ascii=False, separators=(',', ':')))


def step_fast_policy(env: Any, code_act: dict, info: dict, *, enabled: bool):
    selections = [
        payload['action_selection'] for payload in code_act.values()
        if isinstance(payload, dict) and 'action_selection' in payload
    ]
    if not selections:
        return env.step(code_act, info=info), None
    if not enabled or len(selections) != 1 or selections[0]['name'] != TOOL_NAME:
        raise RuntimeError('Fast-policy selection is not available for this case')
    selection = selections[0]
    request = selection['arguments']
    return env.run_fast_policy(
        code_act, source=request['source'], fields=request['fields'], camera_ids=request['camera_ids'],
        wait_seconds=request['wait_ms'] / 1000, tail_seconds=request['tail_ms'] / 1000, info=info,
    ), selection
