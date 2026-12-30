"""Model-free worker tests and a simulated Player on the real realtime bridge."""
from copy import deepcopy
import json
import sys

import numpy as np
import pytest

from agent_ark.ark_eval import preflight_vision as probe
from agent_ark.ark_eval.fast_policy import eval_fast_policy_options
from test_vision_controller import rig  # noqa: F401


def _case(mode='controller', **kwargs):
    options = eval_fast_policy_options(
        dict(execution_profile='local_experimental', fast_policy=True,
             vision_program=dict(enabled=True, mode=mode, **kwargs)),
        dict(env_config_overrides=dict(realtime=dict(fast_policy_version=2),
                                       task_params=dict(fast_policy_input='vision_only'),
                                       max_attempts=2, max_steps_per_attempt=64)))
    return dict(task_name='task-a', group_seed=123, env_id=0, **options)


@pytest.mark.parametrize('mode', ['controller', 'trigger'])
def test_worker_rgb_transform_and_cleanup(tmp_path, mode):
    case = _case(mode, max_unique_publications='auto')
    before = deepcopy(case)
    receipt = probe.probe_vision(case, workspace_parent=tmp_path)
    assert case == before and not list(tmp_path.iterdir())
    assert receipt['status'] == 'ok' and receipt['mode'] == mode
    assert receipt['rgb_shape'] == [2, 3, 3] and receipt['transform'] == 'RGB2BGR'
    assert receipt['imports'] == {'numpy': np.__version__}
    assert receipt['interpreter'] == 'host' and receipt['python_version'] == sys.version.split()[0]
    assert len(receipt['policy_id']) == 64
    assert str(tmp_path) not in json.dumps(receipt)


def test_approved_worker_uses_native_opencv_and_checks_interpreter_drift(tmp_path):
    cv2 = pytest.importorskip('cv2')
    case = _case(python_executable=sys.executable)
    receipt = probe.probe_vision(case, required_imports=['numpy', 'cv2'], workspace_parent=tmp_path)
    assert receipt['interpreter'] == 'configured'
    assert receipt['imports'] == dict(numpy=np.__version__, cv2=cv2.__version__)
    assert sys.executable not in json.dumps(receipt)
    case['fast_policy_eval']['vision_program']['python_executable']['sha256'] = 'a' * 64
    with pytest.raises(ValueError, match='executable changed'):
        probe.probe_vision(case, workspace_parent=tmp_path)
    assert not list(tmp_path.iterdir())


def test_worker_stages_optional_wheelhouse_without_installing_it(tmp_path):
    wheel = tmp_path / 'numpy-fixture.whl'
    wheel.write_bytes(b'fingerprint only')
    case = _case(python_environment=dict(base_executables=[sys._base_executable], wheelhouse=str(tmp_path)))
    receipt = probe.probe_vision(case, workspace_parent=tmp_path)
    assert receipt['approved_inputs_staged'] and receipt['model_created_venv_tested'] is False
    assert receipt['interpreter'] == 'host'
    wheel.write_bytes(b'drift')
    with pytest.raises(ValueError, match='inputs changed'):
        probe.probe_vision(case, workspace_parent=tmp_path)
    assert list(tmp_path.iterdir()) == [wheel]


def test_fail_closed_on_unauthorized_profile_or_unavailable_import(tmp_path):
    for case in ({}, _case()):
        if case:
            del case['fast_policy_eval']['vision_program']['execution_profile']
        with pytest.raises(ValueError, match='authorized'):
            probe.probe_vision(case, workspace_parent=tmp_path)
    with pytest.raises(ValueError, match='module names'):
        probe.probe_vision(_case(), required_imports=['numpy; print(1)'])
    with pytest.raises(RuntimeError, match='agentark_missing_module'):
        probe.probe_vision(_case(), required_imports=['agentark_missing_module'], workspace_parent=tmp_path)
    assert not list(tmp_path.iterdir())


def test_packaged_smoke_refuses_editor_missing_baseline_or_missing_port(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, 'ArkEnv', lambda cfg: pytest.fail('Player should not have started'))
    cfg = dict(env_path=sys.executable, mod_path=str(tmp_path), base_port=18111)
    with pytest.raises(ValueError, match='disposable'):
        probe.probe_unity_vision(_case(), env_cfg=cfg)
    (tmp_path / 'config.yaml.bak').write_text('{}')
    for key in ('env_path', 'mod_path', 'base_port'):
        with pytest.raises(ValueError, match='disposable'):
            probe.probe_unity_vision(_case(), env_cfg={**cfg, key: None})


@pytest.fixture
def player(tmp_path, rig, monkeypatch):
    # Keep the production ArkEnv delegation, worker, and handoff logic. Only
    # the creation, reset and close of the actual Unity process are replaced.
    (tmp_path / 'config.yaml.bak').write_text('{}')
    rig.cfg = dict(env_path=sys.executable, mod_path=str(tmp_path), base_port=18111)
    rig.closed = False

    def reset(**kwargs):
        assert kwargs['task_name'] == 'task-a' and kwargs['group_seed'] == 123
        obs, info = rig.env.sub_env.reset()
        rig.player.clock.set()
        rig.env._realtime_observation_epoch = info['realtime']['episode_epoch']
        return obs, info

    def create(cfg):
        assert cfg['base_port'] == 18111 and cfg['base_port_max_tries'] == cfg['unity_start_max_attempts'] == 1
        return rig.env

    monkeypatch.setattr(probe, 'ArkEnv', create)
    monkeypatch.setattr(rig.env, 'reset', reset)
    monkeypatch.setattr(rig.env, 'close', lambda: setattr(rig, 'closed', True))
    return rig


@pytest.mark.parametrize('mode,background', [('trigger', False), ('controller', False), ('controller', True)])
def test_real_publication_and_action_receipts(player, mode, background):
    case = _case(mode, background_controller=dict(enabled=background, max_actions=8))
    action = dict(name='Ping', arguments={})
    before = deepcopy((case, player.cfg))
    report = probe.probe_unity_vision(case, env_cfg=player.cfg, smoke_action=action)
    assert before == (case, player.cfg) and player.closed
    assert report['status'] == 'ok' and report['scored'] is False
    assert report['rgb_shape'] == [2, 2, 3] and report['smoke_action'] == action
    assert report['foreground']['command_seq'] == 1
    assert report['foreground']['policy_id'] == report['policy_id']
    assert report['foreground']['samples'] == 2 and report['foreground']['rgb_bytes'] == 24
    assert len(player.player.commands) == (2 if background else 1)
    assert ('background_controller' in report) == background
    if background:
        assert report['background_controller']['control_safe']
        assert report['background_controller']['command_seq'] == 2
    assert 'reward' not in json.dumps(report)


def test_only_scoped_wait_with_valid_arguments_can_be_automatic():
    tools = {'tools': [dict(name='Wait', arguments=[dict(name='s', required=True, type='float')]),
                       dict(name='NoOp', arguments=[])]}
    with pytest.raises(ValueError, match='smoke_action'):
        probe._smoke_action({'actions': ['Wait']}, tools, None)
    assert probe._smoke_action({'actions': ['Wait', 'NoOp']}, tools, None) == dict(name='NoOp', arguments={})


@pytest.mark.parametrize('action', [None, dict(name='Other', arguments={}), dict(name='Tap', arguments={})])
def test_no_implicit_gameplay_or_out_of_scope_action(player, action):
    with pytest.raises(ValueError):
        probe.probe_unity_vision(_case(), env_cfg=player.cfg, smoke_action=action)
    assert player.closed and not player.player.commands


def test_sent_without_completion_is_not_a_pass(player):
    player.player.close_status = 'dispatch_failed'
    with pytest.raises(RuntimeError, match='dispatch_failed'):
        probe.probe_unity_vision(_case(), env_cfg=player.cfg, smoke_action=dict(name='Ping', arguments={}))
    assert player.closed and len(player.player.commands) == 1
