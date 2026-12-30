"""Model-free diagnostics for authorized, local Python vision programs.

Only probe_unity_vision starts a Player. It requires a separate disposable
runtime, writes its effective Mods config and spends one ordinary action per
tested control mode on that runtime. Neither probe produces an evaluation.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
from copy import deepcopy
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

from agent_ark.ark_env import ArkEnv, derive_rollout_step_budget
from agent_ark.ark_env.fast_policy import RULE_SAMPLE_SECONDS, validate_policy_action
from agent_ark.ark_env.fast_policy_rules import FastPolicyRgbFrame
from agent_ark.interaction.application import selected_func

from .background_control import PersistentBackground
from .fast_policy import START_BACKGROUND, build_application_choices, step_fast_policy, vision_workspace


def _program(case):
    options = case.get('fast_policy_eval') or {}
    program = options.get('vision_program') or {}
    if (options.get('input_mode') != 'vision_only' or options.get('version') != 2
            or program.get('execution_profile') != 'local_experimental'
            or program.get('mode') not in ('controller', 'trigger')):
        raise ValueError('Expected an authorized local_experimental v2 vision_program case')
    return program


def _workspace(case, program, parent, env=None):
    options = case['fast_policy_eval']
    basis = options.get('publication_budget_basis') or {}
    attempts = getattr(env, 'max_attempts', None) or case.get('max_attempts') or basis.get('max_attempts')
    steps = getattr(env, 'max_steps_per_attempt', None) or basis.get('max_steps_per_attempt')
    turns = options.get('tool_turn_budget') or derive_rollout_step_budget(attempts, steps)
    # No model or shell is attached. The usual registry still stages and
    # verifies approved Python inputs, and owns the lifetime of all workers.
    agent = SimpleNamespace(command_workspace_parent=parent,
                            application_workspace=lambda root, **kwargs: nullcontext())
    return vision_workspace(agent, program, python_files=case.get('_vision_python_files'),
                            model_turn_budget=turns)


def _imports(names):
    if isinstance(names, str):
        names = (names,)
    modules = ['numpy']
    for name in names:
        if type(name) is not str or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', name):
            raise ValueError('required_imports must contain Python module names')
        if name not in modules:
            modules.append(name)
    return modules


# This fixture deliberately contains no gameplay logic. Diagnostic metadata
# goes back over the supervised pipe only in the standalone worker probe.
_CALLBACK = """
from importlib import import_module
import sys
import numpy as np

modules = {}
for name in required:
    try:
        modules[name] = import_module(name)
    except Exception:
        break

def on_sample(rgb, sample, state):
    if len(modules) != len(required):
        if diagnostic:
            return {'failed_import': name}
        raise ValueError()
    if (rgb.dtype != np.uint8 or rgb.flags.writeable or list(rgb.shape) != shape
            or set(sample) != {'seq', 'time_s', 'skipped'}):
        raise ValueError()
    crop = rgb[:2, :3]
    if 'cv2' in modules:
        cv = modules['cv2']
        bgr = cv.cvtColor(crop, cv.COLOR_RGB2BGR)
    else:
        bgr = np.ascontiguousarray(crop[:, :, ::-1])
    if not np.array_equal(bgr[:, :, ::-1], crop):
        raise ValueError()
    if not state:
        state['seq'] = sample['seq']
        if not diagnostic:
            # Wait for a fresh frame after the policy process has initialized.
            return 'wait'
        return {'imports': {k: getattr(v, '__version__', None) for k, v in modules.items()},
                'python_version': sys.version.split()[0], 'rgb_shape': list(rgb.shape),
                'bgr': bgr.ravel().tolist()}
    if sample['seq'] <= state['seq']:
        raise ValueError()
    return decision
"""


def _write_fixture(workspace, modules, shape, decision, *, diagnostic):
    source = (f'required = {modules!r}\nshape = {shape!r}\ndiagnostic = {diagnostic!r}\n'
              f'decision = {decision!r}\n' + _CALLBACK)
    path = workspace.root / 'vision_probe.py'
    path.write_text(source, encoding='utf-8')
    return path.name


def probe_vision(case, *, required_imports=(), workspace_parent=None) -> dict:
    """Publish a known fixture and check its RGB callback in the case worker."""
    program = _program(case)
    modules = _imports(required_imports)
    decision = 'trigger' if program['mode'] == 'trigger' else {'name': 'Probe', 'arguments': {}}
    frame = FastPolicyRgbFrame(3, 2, bytes(range(18)))
    with _workspace(case, program, workspace_parent) as workspace:
        entrypoint = _write_fixture(workspace, modules, [2, 3, 3], decision, diagnostic=True)
        policy = workspace.publish(entrypoint)
        with workspace.worker(workspace.resolve(policy.policy_id)) as worker:
            evidence = worker.evaluate(dict(seq=1, skipped=0, time_s=0), rgb=frame, timeout_s=RULE_SAMPLE_SECONDS)
            if isinstance(evidence, dict) and evidence.get('failed_import') in modules:
                raise RuntimeError(f"Vision worker could not import {evidence['failed_import']}")
            if (not isinstance(evidence, dict) or list(evidence.get('imports', {})) != modules
                    or evidence.get('rgb_shape') != [2, 3, 3]
                    or evidence.pop('bgr', None) != [i + c for i in range(0, 18, 3) for c in (2, 1, 0)]):
                raise RuntimeError('Vision worker failed the RGB sample check')
            result = worker.evaluate(dict(seq=2, skipped=0, time_s=.2), rgb=frame, timeout_s=RULE_SAMPLE_SECONDS)
            if result != decision:
                raise RuntimeError('Vision worker failed to return the expected decision')
    report = dict(status='ok', mode=program['mode'], policy_id=policy.policy_id,
                  interpreter='configured' if 'python_executable' in program else 'host',
                  transform='RGB2BGR', **evidence)
    if 'python_environment' in program:
        # A publication may optionally select a venv built by the player later.
        report.update(approved_inputs_staged=True, model_created_venv_tested=False)
    return report


def _smoke_action(manifest, tools, action):
    allowed = manifest['actions']
    if action is None:
        for name in allowed:
            if name.lower() in ('wait', 'noop', 'no_op'):
                candidate = dict(name=name, arguments={})
                try:
                    validate_policy_action(selected_func(candidate), tools)
                except ValueError:
                    continue
                return candidate
        raise ValueError('No authorized parameterless Wait/NoOp. Supply a benign smoke_action')
    if (type(action) is not dict or set(action) != {'name', 'arguments'}
            or action['name'] not in allowed or type(action['arguments']) is not dict):
        raise ValueError('smoke_action must be one Func in the current authorized scope')
    validate_policy_action(selected_func(action), tools)
    # Only JSON literals can enter the Python fixture.
    return json.loads(json.dumps(action, allow_nan=False))


def _confirmed_action(info, request, action, frame_bytes, *, controller):
    receipt = info.get('fast_policy') or {}
    status = receipt.get('status')
    ticks = [receipt.get(key) for key in ('trigger_tick', 'dispatch_tick', 'completion_tick')]
    samples = receipt.get('samples')
    if (status != 'completed' or receipt.get('sent_to_unity') is not True
            or receipt.get('logical_actions_delta') != 1 or receipt.get('policy_id') != request['policy_id']
            or receipt.get('input_mode') != 'vision_only' or receipt.get('camera_id') != request['camera_id']
            or type(samples) is not int or samples < 1 or receipt.get('rgb_bytes') != frame_bytes * samples
            or type(receipt.get('command_seq')) is not int or receipt['command_seq'] < 1
            or not all(type(tick) is int and tick >= 0 for tick in ticks) or ticks != sorted(ticks)):
        raise RuntimeError(f'Unity did not confirm a sampled vision action (status={status})')
    if controller:
        result = info.get('controller') or {}
        steps = result.get('steps') or []
        if (result.get('status') != status or result.get('policy_id') != request['policy_id']
                or result.get('sent') != 1 or result.get('logical_actions_delta') != 1
                or len(steps) != 1 or steps[0].get('command_seq') != receipt['command_seq']
                or steps[0].get('action') != selected_func(action)):
            raise RuntimeError('Unity controller receipt does not match the requested smoke action')
    return {key: receipt[key] for key in ('status', 'sent_to_unity', 'logical_actions_delta', 'samples',
                                          'rgb_bytes', 'command_seq', 'trigger_tick', 'dispatch_tick',
                                          'completion_tick', 'policy_id', 'camera_id')}


def _run_smoke(env, workspace, program, modules, action, obs, previous):
    from PIL import Image
    from .run_api_agent import _decision_action_info, pick_single_unity_agent

    uid = pick_single_unity_agent(obs)
    manifest = env.fast_policy_manifest()
    if not manifest or not manifest.get('ready') or not manifest.get('cameras'):
        raise RuntimeError('Unity did not advertise a ready vision scope with a camera')
    choices = build_application_choices(manifest, program)
    tools = env.sub_env._tool_manifest_by_unity_id.get(uid)
    action = _smoke_action(manifest, tools, action)
    camera = manifest['cameras'][0]
    turn = 0

    def select(name, **arguments):
        nonlocal obs, previous, turn
        if env.fast_policy_manifest() != manifest:
            raise RuntimeError('Unity vision scope changed during preflight')
        info, _ = _decision_action_info(obs, previous, turn, manifest, program)
        payload = dict(action=selected_func(arguments.get('action')),
                       action_selection=dict(name=name, arguments=arguments))
        transition, _ = step_fast_policy(env, {uid: payload}, info, choices=choices, workspace=workspace)
        obs, _, _, previous = transition
        turn += 1
        if previous.get('attempt', {}).get('done'):
            raise RuntimeError(f'Unity attempt ended during {name}')
        return info

    window = dict(camera_id=camera, max_sim_ms=program['max_sim_ms'])
    select('capture_frames', **window, max_frames=1)
    capture = previous.get('capture_frames', {})
    if capture.get('status') != 'captured' or len(capture.get('frames', [])) != 1:
        raise RuntimeError(f"Unity vision capture failed (status={capture.get('status')})")
    frame = capture['frames'][0]
    with Image.open(workspace.root / frame['file']) as image:
        image.load()
        if image.mode != 'RGB':
            raise RuntimeError('Expected a captured RGB frame')
        shape = [image.height, image.width, 3]
        frame_bytes = image.height * image.width * 3

    dynamic = program['mode'] == 'controller'
    entrypoint = _write_fixture(workspace, modules, shape, action if dynamic else 'trigger', diagnostic=False)
    select('publish_policy', entrypoint=entrypoint)
    publication = previous.get('publish_policy', {})
    if publication.get('status') != 'published' or previous['fast_policy'].get('logical_actions_delta') != 0:
        raise RuntimeError('Unity vision probe could not publish the fixture')
    policy_id = workspace.resolve(publication['policy_id']).policy_id
    request = dict(policy_id=policy_id, camera_id=camera)
    if dynamic:
        select('run_controller', **request, max_sim_ms=program['max_sim_ms'], max_actions=1)
    else:
        select('run_fast_policy', policy_id=policy_id, camera_ids=[camera], action=action)
    foreground = _confirmed_action(previous, request, action, frame_bytes, controller=dynamic)
    evidence = dict(status='ok', mode=program['mode'], policy_id=policy_id, rgb_shape=shape,
                    capture_seq=frame['seq'], smoke_action=action, foreground=foreground, scored=False)

    if program.get('background_controller'):
        limits = dict(program['background_controller'], max_actions=1)
        background = PersistentBackground(env, workspace, choices, limits)
        start_info = select(START_BACKGROUND, **request)
        if previous.get('background_controller', {}).get('status') != 'armed':
            raise RuntimeError('Unity background controller was not armed')
        background.arm(request, start_info)
        info, _ = _decision_action_info(obs, previous, turn, manifest, program)
        background.start(info, env.fast_policy_manifest() or {})
        if not background.active:
            raise RuntimeError('Unity background controller could not start')
        try:
            deadline = time.monotonic() + limits['max_wall_seconds'] + 1
            while not background.done():
                if time.monotonic() >= deadline:
                    raise RuntimeError('Unity background controller timed out')
                time.sleep(.01)
        finally:
            settled = background.stop()
        handoff = settled[3]['background_controller']
        if handoff.get('control_safe') is not True or handoff.get('cursor') != 1:
            raise RuntimeError('Unity did not confirm a safe background controller handoff')
        receipt = _confirmed_action(settled[3], request, action, frame_bytes, controller=True)
        if receipt['command_seq'] <= foreground['command_seq']:
            raise RuntimeError('Unity background controller did not send a new command')
        evidence['background_controller'] = dict(receipt, control_safe=True)
    return evidence


def probe_unity_vision(case, *, env_cfg, smoke_action=None, required_imports=(), workspace_parent=None) -> dict:
    """Run one fresh, unscored Player episode on a caller-provided disposable copy.

    Supply private absolute env_path and mod_path and a dedicated base_port.
    A scoped parameterless Wait/NoOp is used only if no smoke_action is supplied.
    The caller must choose a harmless repeatable Func for other tasks. Background
    control, when authorized, repeats that Func once and confirms the handoff.
    """
    program = _program(case)
    modules = _imports(required_imports)
    player = Path(env_cfg.get('env_path') or '')
    mods = Path(env_cfg.get('mod_path') or '')
    port = env_cfg.get('base_port')
    if (not player.is_absolute() or not player.is_file() or not mods.is_absolute()
            or not (mods / 'config.yaml.bak').is_file() or type(port) is not int or not 1024 <= port <= 65535
            or (env_cfg.get('runtime_sandbox') or {}).get('enabled')):
        raise ValueError('Supply a disposable packaged Player, private Mods with config.yaml.bak and dedicated port')
    cfg = dict(deepcopy(env_cfg), auto_port_scan=True, base_port_max_tries=1, unity_start_max_attempts=1)
    with closing(ArkEnv(cfg)) as env:
        obs, previous = env.reset(task_name=case['task_name'], group_seed=case['group_seed'],
                                  env_id=case.get('env_id'), max_attempts=case.get('max_attempts'))
        with _workspace(case, program, workspace_parent, env) as workspace:
            return _run_smoke(env, workspace, program, modules, smoke_action, obs, previous)
