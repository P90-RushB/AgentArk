"""The selected task can opt in to runner defaults without changing old jobs."""
import json
import sys

import pytest
import yaml

from agent_ark.ark_env.direct_env import EnvInfoManager
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity
from agent_ark.ark_eval.fast_policy import build_application_choices, eval_fast_policy_options, eval_task_resume_name
from agent_ark.ark_eval.run_api_agent import build_eval_cases, build_model_runtimes, resolve_eval_model_contexts
from agent_ark.ark_eval.run_parallel_api_eval import build_parallel_eval_jobs


PRESETS = """
task_name: PublicArena
task_info:
  name: PublicArena
  legacy_names: [OldArena]
execution_mode: realtime
action_mode: func
time_between_decisions: 1
max_attempts: 1
max_steps_per_attempt: 5
engine_para: {time_scale: 1, capture_frame_rate: 0}
subtask_presets:
  ordinary: &ordinary
    task_params: {subtask: ordinary}
    realtime: {max_episode_sim_seconds: 100, fast_policy_version: 0}
    eval: {fast_policy: false}
  vision: &vision
    task_params: {subtask: vision, fast_policy_input: vision_only}
    realtime: {max_episode_sim_seconds: 100, fast_policy_version: 2}
    eval: {fast_policy: true}
<<: *{preset}
"""


def _mods(tmp_path, *, task_store=True):
    mods = tmp_path / 'Mods'
    mods.mkdir()
    baseline = {
        'override_by_task': task_store,
        'load_mod_mode': 'task_name' if task_store else 'none',
        'task_name': 'Legacy',
        'execution_mode': 'sync',
        'action_mode': 'func',
        'num_parallel_envs': 1,
        'time_between_decisions': 1,
        'engine_para': {'time_scale': 1, 'capture_frame_rate': 0},
        'max_attempts': 1,
        'max_steps_per_attempt': 5,
        'env_wrapper_cfg': {},
    }
    # An active config from a stale task must not be the next planning baseline.
    (mods / 'config.yaml.bak').write_text(yaml.safe_dump(baseline), encoding='utf-8')
    active = dict(baseline, task_params={'fast_policy_input': 'structured'},
                  realtime={'transport_interval_seconds': 0.5, 'fast_policy_version': 0})
    (mods / 'config.yaml').write_text(yaml.safe_dump(active), encoding='utf-8')
    (mods / 'config.json').write_text(json.dumps(active), encoding='utf-8')
    return mods


def _task(mods, name, contents):
    task = mods / 'all_tasks' / name
    (task / 'cfg').mkdir(parents=True)
    (task / 'catalog.json').write_text('{}', encoding='utf-8')
    config = task / 'cfg' / 'task_config.yaml'
    config.write_text(contents, encoding='utf-8')
    return config


def _cases(env, eval_overrides=None, *, name='OldArena'):
    return build_eval_cases(env, {'task_names': [name], 'group_seeds': [3, 4], **(eval_overrides or {})})


def _preset(preset):
    return PRESETS.replace('*{preset}', f'*{preset}')


def test_selected_task_default_uses_effective_config_and_preserves_old_tasks(tmp_path):
    mods = _mods(tmp_path)
    arcade = _task(mods, 'ArenaFolder', _preset('vision'))
    _task(mods, 'Legacy', 'task_name: Legacy\nmax_attempts: 1\nmax_steps_per_attempt: 5\n')
    env = {'mod_path': str(mods)}
    original = {p.name: p.read_bytes() for p in mods.glob('config.*')}

    cases = _cases(env)
    for case in cases:
        assert case['fast_policy_eval'] == {
            'tool_turn_budget': None, 'input_mode': 'vision_only', 'version': 2,
            'transport_interval_seconds': 0.2,
        }
        assert eval_task_resume_name('OldArena', case) == eval_task_resume_name(
            'OldArena', eval_fast_policy_options(
                {'fast_policy': True},
                {'env_config_overrides': {'realtime': {'fast_policy_version': 2},
                                          'task_params': {'fast_policy_input': 'vision_only'}}},
            ),
        )
    assert {p.name: p.read_bytes() for p in mods.glob('config.*')} == original
    manager = EnvInfoManager(env)
    manager.reset(task_name='OldArena', group_seed=3)
    assert manager.env_config['realtime']['transport_interval_seconds'] == 0.2
    assert manager.env_config['realtime']['fast_policy_version'] == 2
    assert manager.env_config['task_params']['fast_policy_input'] == 'vision_only'

    # A new selection and a different task keep their own settings, including
    # when the mutable root still contains the previous task's vision profile.
    arcade.write_text(_preset('ordinary'), encoding='utf-8')
    assert all('fast_policy_eval' not in case for case in _cases(env))
    assert all('fast_policy_eval' not in case for case in _cases(env, name='Legacy'))
    assert _cases(env, {'fast_policy': True}, name='Legacy')[0]['fast_policy_eval'] == {'tool_turn_budget': None}


def test_explicit_evaluation_and_environment_overrides_win(tmp_path):
    mods = _mods(tmp_path)
    _task(mods, 'ArenaFolder', _preset('vision'))
    env = {'mod_path': str(mods)}
    structured = dict(env, env_config_overrides={
        'task_params': {'fast_policy_input': 'structured'},
        'realtime': {'transport_interval_seconds': 0.1},
    })
    assert _cases(structured)[0]['fast_policy_eval'] == {'tool_turn_budget': None}
    changed_cadence = dict(env, env_config_overrides={'realtime': {'transport_interval_seconds': 0.3}})
    assert _cases(changed_cadence)[0]['fast_policy_eval']['transport_interval_seconds'] == 0.3
    with pytest.raises(ValueError, match='eval.fast_policy=false requires'):
        _cases(env, {'fast_policy': False})
    disabled = dict(env, env_config_overrides={
        'task_params': {'fast_policy_input': 'structured'},
        'realtime': {'fast_policy_version': 0},
    })
    assert all('fast_policy_eval' not in case for case in _cases(disabled, {'fast_policy': False}))
    with pytest.raises(ValueError, match='eval.fast_policy=true requires'):
        _cases(disabled)
    with pytest.raises(ValueError, match='eval.fast_policy must be boolean'):
        _cases(env, {'fast_policy': 'true'})


def test_explicit_cases_and_vision_program_use_selected_task_default(tmp_path):
    mods = _mods(tmp_path)
    config = yaml.safe_load(_preset('vision'))
    config['task_params']['vision_controller'] = True
    _task(mods, 'ArenaFolder', yaml.safe_dump(config))
    env = {'mod_path': str(mods)}
    evaluation = {
        'cases': [{'task_name': 'PublicArena', 'group_seed': 3}, {'task_name': 'PublicArena', 'group_seed': 4}],
        'execution_profile': 'local_experimental',
        'vision_program': {'enabled': True, 'mode': 'controller'},
    }
    cases = build_eval_cases(env, evaluation)
    assert len(cases) == 2
    for case in cases:
        assert case['fast_policy_eval']['vision_program']['mode'] == 'controller'
        assert case['fast_policy_eval']['input_mode'] == 'vision_only'
        assert case['fast_policy_eval']['version'] == 2
        assert case['fast_policy_eval']['vision_controller'] is True
    assert 'fast_policy' not in evaluation


def test_prefab_selected_task_default(tmp_path, monkeypatch):
    mods = _mods(tmp_path, task_store=False)
    prefab = tmp_path / 'PrefabTasks' / 'ArenaFolder'
    prefab.mkdir(parents=True)
    (prefab / 'task_config.yaml').write_text(_preset('vision'), encoding='utf-8')
    monkeypatch.setenv('AGENTARK_PREFAB_TASK_ROOT', str(prefab.parent))
    env = {'mod_path': str(mods)}
    assert _cases(env, name='PublicArena')[0]['fast_policy_eval']['version'] == 2


def test_unopted_task_preserves_explicit_legacy_fast_policy_identity(tmp_path):
    mods = _mods(tmp_path)
    config = yaml.safe_load(_preset('vision'))
    config.pop('eval')
    _task(mods, 'ArenaFolder', yaml.safe_dump(config))
    env = {'mod_path': str(mods)}
    assert 'fast_policy_eval' not in _cases(env)[0]
    assert _cases(env, {'fast_policy': True})[0]['fast_policy_eval'] == {'tool_turn_budget': None}
    explicit_vision = dict(env, env_config_overrides={
        'realtime': {'fast_policy_version': 2},
        'task_params': {'fast_policy_input': 'vision_only'},
    })
    assert _cases(explicit_vision, {'fast_policy': True})[0]['fast_policy_eval'] == eval_fast_policy_options(
        {'fast_policy': True}, explicit_vision,
    )['fast_policy_eval']


PROGRAM_DEFAULTS = {
    'enabled': True, 'mode': 'trigger', 'max_sim_seconds': 20, 'max_actions_per_delegation': 1,
}
EXERCISE_DEFAULTS = dict(PROGRAM_DEFAULTS, mode='controller', max_actions_per_delegation=32, exercise_program=True)
LOCAL_EXECUTION = {'execution_profile': 'local_experimental'}


def _program_task(tmp_path, program_defaults=None, *, preset='vision', task_eval_extra=None):
    mods = _mods(tmp_path)
    config = yaml.safe_load(_preset(preset))
    if program_defaults is not None:
        config['eval']['vision_program'] = program_defaults
    if task_eval_extra:
        config['eval'].update(task_eval_extra)
    _task(mods, 'ArenaFolder', yaml.safe_dump(config))
    return {'mod_path': str(mods)}


@pytest.mark.parametrize('mode,seconds,actions', [('trigger', 20, 1), ('controller', 30, 10)])
def test_task_program_defaults_match_old_explicit_profile(tmp_path, mode, seconds, actions):
    defaults = dict(PROGRAM_DEFAULTS, mode=mode, max_sim_seconds=seconds, max_actions_per_delegation=actions)
    env = _program_task(tmp_path, defaults)
    cases = _cases(env, LOCAL_EXECUTION)
    assert len(cases) == 2
    old_explicit = eval_fast_policy_options(
        {'fast_policy': True, **LOCAL_EXECUTION, 'vision_program': defaults}, {
            'env_config_overrides': {'realtime': {'fast_policy_version': 2},
                                     'task_params': {'fast_policy_input': 'vision_only'}},
        },
    )
    restricted = _cases(env, {'vision_program': {'enabled': False}})[0]
    for case in cases:
        assert case['fast_policy_eval']['vision_program'] == {
            'version': 1, 'execution_profile': 'local_experimental', 'mode': mode,
            'max_sim_ms': seconds * 1000, 'max_actions': actions, 'max_unique_publications': 128,
        }
        assert '_vision_python_files' not in case  # existing SDK-host Python path
        assert case['fast_policy_eval'] == old_explicit['fast_policy_eval']
        key = eval_task_resume_name('OldArena', case)
        assert key == eval_task_resume_name('OldArena', old_explicit)
        assert key != eval_task_resume_name('OldArena', restricted)


def test_task_program_exercise_is_portable_and_has_its_own_resume_key(tmp_path):
    env = _program_task(tmp_path, EXERCISE_DEFAULTS)
    case = _cases(env, LOCAL_EXECUTION)[0]
    program = case['fast_policy_eval']['vision_program']
    assert program['exercise_program'] is True and program['exercise_prompt_version'] == 5
    assert program['max_actions'] == 32 and program['max_sim_ms'] == 20000
    manifest = dict(version=2, input_mode='vision_only', scope_id='play', scope_revision=1,
                    ready=True, cameras=[0], fields={}, actions=['Tap'])
    objective = build_application_choices(manifest, program)[-1].objective
    assert 'menu' not in objective and 'workspace shell' in objective
    assert objective.index('capture_frames') < objective.index('publish_policy') < objective.index('run_controller')

    no_exercise = _cases(env, {**LOCAL_EXECUTION, 'vision_program': {'exercise_program': False}})[0]
    assert 'exercise_program' not in no_exercise['fast_policy_eval']['vision_program']
    assert not build_application_choices(manifest, no_exercise['fast_policy_eval']['vision_program'])[-1].objective
    assert eval_task_resume_name('OldArena', no_exercise) != eval_task_resume_name('OldArena', case)


@pytest.mark.parametrize('exercise', [True, False])
def test_task_controller_with_exercise_field_can_switch_to_trigger(tmp_path, exercise):
    env = _program_task(tmp_path, dict(EXERCISE_DEFAULTS, exercise_program=exercise))
    program = _cases(env, LOCAL_EXECUTION)[0]['fast_policy_eval']['vision_program']
    assert program['max_actions'] == 32
    assert program.get('exercise_program', False) is exercise
    fixed = _cases(env, {**LOCAL_EXECUTION, 'vision_program': {'mode': 'trigger'}})[0]
    assert fixed['fast_policy_eval']['vision_program'] == {
        'version': 1, 'execution_profile': 'local_experimental', 'mode': 'trigger',
        'max_sim_ms': 20000, 'max_actions': 1, 'max_unique_publications': 128,
    }
    for conflict in ({'exercise_program': True}, {'max_actions_per_delegation': 2}):
        with pytest.raises(ValueError, match='requires controller|must be 1 for trigger'):
            _cases(env, {**LOCAL_EXECUTION, 'vision_program': {'mode': 'trigger', **conflict}})


def test_legacy_controller_still_requires_explicit_trigger_action_limit(tmp_path):
    env = _program_task(tmp_path, dict(PROGRAM_DEFAULTS, mode='controller', max_actions_per_delegation=10))
    with pytest.raises(ValueError, match='must be 1 for trigger'):
        _cases(env, {**LOCAL_EXECUTION, 'vision_program': {'mode': 'trigger'}})


@pytest.mark.parametrize('override', [{'exercise_program': 'true'}, {'mode': 'trigger'}])
def test_task_program_exercise_requires_boolean_and_controller(tmp_path, override):
    env = _program_task(tmp_path, {**EXERCISE_DEFAULTS, **override})
    with pytest.raises(ValueError, match='exercise_program must be boolean and requires controller'):
        _cases(env, {'vision_program': {'enabled': False}})


@pytest.mark.parametrize('defaults', [PROGRAM_DEFAULTS, EXERCISE_DEFAULTS])
def test_task_program_defaults_respect_eval_authorization_and_explicit_opt_out(tmp_path, defaults):
    env = _program_task(tmp_path, defaults, task_eval_extra=LOCAL_EXECUTION)
    # A task's own execution_profile may not authorize local execution.
    with pytest.raises(ValueError, match='defaults to vision_program.*local_experimental.*enabled=false'):
        _cases(env)
    restricted = _cases(env, {'vision_program': {'enabled': False}})[0]
    assert restricted['fast_policy_eval']['input_mode'] == 'vision_only'
    assert 'vision_program' not in restricted['fast_policy_eval']
    assert '_vision_python_files' not in restricted

    structured = dict(env, env_config_overrides={
        'task_params': {'fast_policy_input': 'structured'},
        'realtime': {'transport_interval_seconds': 0.1},
    })
    assert _cases(structured)[0]['fast_policy_eval'] == {'tool_turn_budget': None}
    with pytest.raises(ValueError, match='vision_program requires explicit vision_only'):
        _cases(structured, {**LOCAL_EXECUTION, 'vision_program': {'enabled': True}})
    disabled = dict(env, env_config_overrides={
        'task_params': {'fast_policy_input': 'structured'}, 'realtime': {'fast_policy_version': 0},
    })
    assert 'fast_policy_eval' not in _cases(disabled, {'fast_policy': False})[0]
    with pytest.raises(ValueError, match='vision_program requires fast_policy=true'):
        _cases(disabled, {'fast_policy': False, **LOCAL_EXECUTION, 'vision_program': {'enabled': True}})


def test_task_program_default_disabled_does_not_enable_ordinary_mode(tmp_path):
    env = _program_task(tmp_path, {'enabled': False}, preset='ordinary')
    assert 'fast_policy_eval' not in _cases(env, LOCAL_EXECUTION)[0]
    assert 'fast_policy_eval' not in _cases(env, {
        **LOCAL_EXECUTION, 'vision_program': {'python_executable': '/not-an-actual-executable'},
    })[0]


@pytest.mark.parametrize('extra', [
    {'python_executable': '/untrusted/task/path'},
    {'python_environment': {'base_executables': ['/untrusted/task/path'], 'wheelhouse': '/untrusted/wheels'}},
    {'execution_profile': 'local_experimental'},
])
def test_task_program_rejects_nonportable_defaults_even_with_operator_opt_out(tmp_path, extra):
    env = _program_task(tmp_path, dict(PROGRAM_DEFAULTS, **extra))
    with pytest.raises(ValueError, match='portable program defaults'):
        _cases(env, {'vision_program': {'enabled': False}})


def test_program_default_requires_existing_task_fast_policy_opt_in(tmp_path):
    mods = _mods(tmp_path)
    config = yaml.safe_load(_preset('vision'))
    config['eval'] = {'vision_program': PROGRAM_DEFAULTS}
    _task(mods, 'ArenaFolder', yaml.safe_dump(config))
    assert 'fast_policy_eval' not in _cases({'mod_path': str(mods)}, LOCAL_EXECUTION)[0]


def test_task_program_merges_evaluator_python_and_other_overrides(tmp_path, monkeypatch):
    env = _program_task(tmp_path, PROGRAM_DEFAULTS)
    plain = _cases(env, LOCAL_EXECUTION)[0]
    monkeypatch.setenv('TEST_INHERITED_POLICY_PYTHON', sys.executable)
    explicit = {**LOCAL_EXECUTION, 'vision_program': {
        'python_executable': '${TEST_INHERITED_POLICY_PYTHON}', 'max_sim_seconds': 15,
    }}
    fixed = _cases(env, explicit)[0]
    program = fixed['fast_policy_eval']['vision_program']
    assert program['mode'] == 'trigger' and program['max_actions'] == 1 and program['max_sim_ms'] == 15000
    assert 'python_executable' in program
    assert fixed['_vision_python_files'] == {'python_executable': sys.executable}
    assert sys.executable not in str(program)
    assert eval_task_resume_name('OldArena', fixed) != eval_task_resume_name('OldArena', plain)

    wheelhouse = tmp_path / 'wheels'
    wheelhouse.mkdir()
    (wheelhouse / 'numpy-1-py3-none-any.whl').write_bytes(b'offline test fixture')
    files = {'base_executables': [sys.executable], 'wheelhouse': str(wheelhouse)}
    selectable = _cases(env, {
        **LOCAL_EXECUTION, 'vision_program': {'python_environment': files},
    })[0]
    program = selectable['fast_policy_eval']['vision_program']
    assert program['mode'] == 'trigger' and program['max_actions'] == 1
    assert 'python_environment' in program and 'python_executable' not in program
    assert selectable['_vision_python_files'] == files
    assert sys.executable not in str(program)
    assert eval_task_resume_name('OldArena', selectable) != eval_task_resume_name('OldArena', fixed)
    with pytest.raises(ValueError, match='Choose either'):
        _cases(env, {**LOCAL_EXECUTION, 'vision_program': {
            'python_environment': files, 'python_executable': sys.executable,
        }})


def test_auto_publication_default_respects_budget_and_eval_override(tmp_path):
    env = _program_task(tmp_path, dict(PROGRAM_DEFAULTS, max_unique_publications='auto'))
    automatic = _cases(env, LOCAL_EXECUTION)[0]
    options = automatic['fast_policy_eval']
    assert options['vision_program']['max_unique_publications'] == 'auto'
    assert options['publication_budget_basis'] == {'max_attempts': 1, 'max_steps_per_attempt': 5}
    base_key = eval_task_resume_name('PublicArena', automatic)

    changed_steps = dict(env, env_config_overrides={'max_steps_per_attempt': 7})
    changed = _cases(changed_steps, LOCAL_EXECUTION)[0]
    assert changed['fast_policy_eval']['publication_budget_basis']['max_steps_per_attempt'] == 7
    assert eval_task_resume_name('PublicArena', changed) != base_key

    changed_attempts = dict(env, max_attempts=4)
    changed = _cases(changed_attempts, LOCAL_EXECUTION)[0]
    assert changed['fast_policy_eval']['publication_budget_basis']['max_attempts'] == 4
    assert eval_task_resume_name('PublicArena', changed) != base_key

    config_path = next((tmp_path / 'Mods' / 'all_tasks').rglob('task_config.yaml'))
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    config['max_steps_per_attempt'] = 8
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    changed = _cases(env, LOCAL_EXECUTION)[0]
    assert changed['fast_policy_eval']['publication_budget_basis']['max_steps_per_attempt'] == 8
    assert eval_task_resume_name('PublicArena', changed) != base_key

    fixed = _cases(env, {**LOCAL_EXECUTION, 'vision_program': {'max_unique_publications': 160}})[0]
    assert fixed['fast_policy_eval']['vision_program']['max_unique_publications'] == 160
    assert 'publication_budget_basis' not in fixed['fast_policy_eval']
    assert eval_task_resume_name('PublicArena', fixed) != base_key
    disabled = _cases(env, {'vision_program': {'enabled': False}})[0]
    assert 'publication_budget_basis' not in disabled['fast_policy_eval']


@pytest.mark.parametrize('preset,program_defaults,context,sandbox', [
    ('ordinary', {'enabled': False}, 'lean', 'read_only'),
    ('vision', PROGRAM_DEFAULTS, 'default', 'workspace_write'),
    ('vision', {'enabled': False}, 'lean', 'read_only'),
])
def test_auto_context_uses_same_effective_identity_in_both_planners(
        tmp_path, monkeypatch, preset, program_defaults, context, sandbox):
    env = _program_task(tmp_path, program_defaults, preset=preset)
    cases = _cases(env, LOCAL_EXECUTION)
    model = {'name': 'test', 'agent_type': 'codex', 'provider': 'codex',
             'model': 'test-model', 'codex_context_mode': 'auto'}
    equivalent = dict(model, codex_context_mode=context, sandbox=sandbox)
    resolved = resolve_eval_model_contexts([model], cases)
    assert resolved == [equivalent] and model['codex_context_mode'] == 'auto' and 'sandbox' not in model
    identity = build_evaluation_identity(equivalent)
    jobs = build_parallel_eval_jobs(cases, [model])
    assert len(jobs) == len(cases)
    assert all(j['model_cfg'] == equivalent and j['evaluation_identity'] == identity for j in jobs)

    class FakeCodex:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr('agent_ark.ark_eval.run_api_agent.CodexAgent', FakeCodex)
    serial, = build_model_runtimes(resolved)
    assert serial['evaluation_identity'] == identity
    assert serial['agent'].kwargs['context_mode'] == context
    assert serial['agent'].kwargs['sandbox'] == sandbox
    assert serial['agent'].kwargs['isolated_cwd'] is (context == 'lean')


def test_auto_context_rejects_ambiguous_or_conflicting_requests(tmp_path):
    env = _program_task(tmp_path, PROGRAM_DEFAULTS)
    program_cases = _cases(env, LOCAL_EXECUTION)
    restricted = _cases(env, {'vision_program': {'enabled': False}})
    model = {'provider': 'codex', 'model': 'test-model', 'codex_context_mode': 'auto'}
    for cases in ([], program_cases + restricted):
        with pytest.raises(ValueError, match='same vision_program'):
            resolve_eval_model_contexts([model], cases)
    for key, value in (('sandbox', 'read_only'), ('codex_sandbox', 'workspace_write'), ('cwd', '/somewhere')):
        with pytest.raises(ValueError, match='omit sandbox, codex_sandbox and cwd'):
            resolve_eval_model_contexts([dict(model, **{key: value})], program_cases)
    with pytest.raises(ValueError, match='requires CodexAgent'):
        resolve_eval_model_contexts([dict(model, agent_type='simple')], program_cases)
    with pytest.raises(ValueError, match='requires planned evaluation cases'):
        build_evaluation_identity(model)
    with pytest.raises(ValueError, match='requires planned evaluation cases'):
        build_model_runtimes([model])
    # A forged or unnormalized case cannot grant automatic write mode.
    with pytest.raises(ValueError, match='authorized local_experimental'):
        resolve_eval_model_contexts([model], [{'fast_policy_eval': {
            'vision_program': {'execution_profile': 'unknown'},
        }}])
    with pytest.raises(ValueError, match='vision_program mappings'):
        resolve_eval_model_contexts([model], [{'fast_policy_eval': {'vision_program': True}}])
    for conflict in ({'thread_mode': 'per_turn'}, {'player_feedback': True}):
        with pytest.raises(ValueError, match='requires thread_mode=per_agent and no player_feedback'):
            resolve_eval_model_contexts([{**model, **conflict}], program_cases)
    ordinary = resolve_eval_model_contexts([dict(model, thread_mode='per_turn')], restricted)[0]
    assert ordinary['thread_mode'] == 'per_turn' and ordinary['codex_context_mode'] == 'lean'
    explicit = dict(model, codex_context_mode='default', sandbox='workspace_write')
    assert resolve_eval_model_contexts([explicit], restricted) == [explicit]
