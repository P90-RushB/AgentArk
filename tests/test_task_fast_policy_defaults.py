"""The selected task can opt in to runner defaults without changing old jobs."""
import json

import pytest
import yaml

from agent_ark.ark_env.direct_env import EnvInfoManager
from agent_ark.ark_eval.fast_policy import eval_fast_policy_options, eval_task_resume_name
from agent_ark.ark_eval.run_api_agent import build_eval_cases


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
