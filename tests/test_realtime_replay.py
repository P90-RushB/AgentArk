"""Realtime record/replay using real ArkEnv, ArkSubEnv and worker ownership, without Unity."""

import json
import queue
import threading
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_ark.ark_env import ArkEnv, ArkSubEnv
from agent_ark.ark_env.realtime_replay import compact_realtime_record, validate_realtime_record
from agent_ark.ark_eval import run_api_agent, run_parallel_api_eval
from agent_ark.ark_eval.run_api_agent import build_error_result, evaluate_case
from agent_ark.ark_eval.run_replay import replay_record, run_replay


class Transport(ArkSubEnv):
    """One extra heartbeat before each live decision, with a deferred ack and late terminal."""

    def __init__(self, name='live', stride=5, steps=3):
        self.name = name
        self.stride = stride
        self.env = self._realtime_worker = None
        self._transition_frames = {}
        self.commands = []
        self.owners = set()
        self.resets = []
        self.ready = queue.Queue()
        self.ml_unity_id_map = {11: 0}
        self.env_info_mgr = SimpleNamespace(env_config={
            'execution_mode': 'realtime', 'engine_para': {'time_scale': 1},
            'realtime': {'transport_interval_seconds': .1, 'max_episode_sim_seconds': 30},
            'reroll_group_seed_on_same_task': True, 'max_steps_per_attempt': steps,
        })
        self.env_info_mgr.reset = self.env_info_mgr.env_config.update
        self._get_unity_start_config = lambda: {'timeout_wait_s': 30}

    def _reset_prepared(self):
        self.owners.add(threading.get_ident())
        self.resets.append(self.env_info_mgr.env_config['group_seed'])
        self.env = SimpleNamespace(close=lambda: self.owners.add(threading.get_ident()))
        self.index = self.applied = self.last = self.applied_tick = 0
        self.pending = None
        self.code_act_channels = [SimpleNamespace(realtime_snapshot=self.meta())]
        return {11: {'step_msg': 'start'}}, {}

    def meta(self):
        return {
            'protocol_version': 1, 'episode_epoch': f'{self.name}-{len(self.resets)}',
            'observation_seq': self.index + 1, 'simulation_tick': self.index * self.stride,
            'simulation_time': self.index / 10, 'last_command_seq': self.last,
            'last_applied_command_seq': self.applied, 'last_applied_command_tick': self.applied_tick,
            'command_status': ('idle', 'applied', 'rejected_empty_source')[self.last],
            'terminal': self.index >= 7, 'terminal_reward': 1.0 if self.index >= 7 else 0.0,
        }

    def _realtime_transport_step(self, command):
        self.owners.add(threading.get_ident())
        if command is not None:
            self.commands.append((self.index * self.stride, command))
            self.pending = command
        elif self.pending is not None:
            self.last = self.pending['command_seq']
            if self.pending['actions'][11]:
                self.applied = self.last
                self.applied_tick = self.index * self.stride
            self.pending = None
        elif not self.realtime_replay_enabled:
            # Let the foreground queue the next request while this heartbeat
            # is in flight. No sleeps, timing races or second transport driver.
            self.ready.put(True)
            requests = self._realtime_worker._requests
            with requests.not_empty:
                assert requests.not_empty.wait_for(lambda: bool(requests.queue), timeout=5)
        self.index += 1
        meta = self.meta()
        terminal = meta['terminal']
        return ({11: {'realtime': meta, 'step_msg': [f'tick {self.index}']}},
                {11: 1.0 if terminal else .25}, {11: terminal, '__all__': terminal},
                {'realtime': meta, 'truncated': {11: False}})


def environment(transport):
    with patch('agent_ark.ark_env.ark_env.ArkSubEnv', return_value=transport):
        return ArkEnv({})


class ScriptedAgent:
    def __init__(self, sub, fail):
        self.sub, self.fail = sub, fail

    def reset(self):
        self.turn = 0

    def forward_with_trace(self, obs):
        assert 'dispatch' not in obs[0].get('realtime', {})
        self.sub.ready.get(timeout=5)
        if self.turn == self.fail:
            raise TimeoutError('inference stopped')
        source = ('a' * 16000, None, 'late')[self.turn % 3]
        self.turn += 1
        return {0: {'action': source, 'assistant': 'assistant prose'}}, {0: {'action_extracted': 'wrong'}}


def record_case(*, fail=None, attempts=1, start=1, capture=True, steps=3, sub=None, **extra):
    sub = sub or Transport(steps=steps)
    env = environment(sub)
    runtime = dict(name='scripted', model='scripted', agent=ScriptedAgent(sub, fail),
                   base_url=None, api_key_env=None)
    case = dict(task_name='Clock', group_seed=7, env_id=0, case_id='time',
                max_attempts=attempts, start_attempt_index=start, **extra)
    if capture is not None:
        case['record_realtime_replay'] = capture
    try:
        record = evaluate_case(env, runtime, case)
    except TimeoutError as exc:
        if fail is None:
            raise
        record = build_error_result(runtime, case, exc)
    finally:
        env.close()
    return json.loads(json.dumps(record)), sub


def replay(record, sub=None, **cfg):
    env = environment(sub or Transport('replay'))
    try:
        return replay_record(env=env, record=record, replay_cfg={'realtime': True, 'require_match': True, **cfg})
    finally:
        env.close()


def receipt(record, turn):
    return record['steps'][turn]['info']['sub_env']['step']['realtime']


def test_exact_send_receipt_auto_reset_and_no_send():
    source, live = record_case(attempts=2)
    assert source['start_attempt_index'] == 1 and len(source['steps']) == 6
    assert receipt(source, 0)['dispatch'] == {'simulation_tick': 5, 'observation_seq': 2, 'sent': True}
    assert receipt(source, 0)['last_applied_command_tick'] == 10
    assert receipt(source, 0)['simulation_tick'] == 15
    assert receipt(source, 1)['command_status'] == 'rejected_empty_source'
    assert receipt(source, 2)['dispatch']['sent'] is False
    assert source['steps'][2]['info']['attempt']['auto_reset']
    sub = Transport('replay')
    result = replay(source, sub)
    assert result['replay']['match'] and result['total_reward'] == 5
    assert len(sub.owners) == 1 and threading.get_ident() not in sub.owners
    assert sub.resets == live.resets and sub.resets[1] != sub.resets[0]
    assert [tick for tick, _ in sub.commands] == [5, 20, 5, 20]
    assert [command['observation_seq'] for _, command in sub.commands] == [1, 4, 1, 4]
    assert [command['command_seq'] for _, command in sub.commands] == [1, 2, 1, 2]
    assert [command['actions'][11] for _, command in sub.commands] == ['a' * 16000, ''] * 2
    assert all(command['episode_epoch'].startswith('replay-') for _, command in sub.commands)
    assert sub.index == 7


@pytest.mark.parametrize('fail', [0, 1, 2])
def test_partial_stops_at_last_completed_cut_without_failed_turn(fail):
    source, _ = record_case(fail=fail)
    with pytest.raises(ValueError, match='allow_partial'):
        replay(source)
    for record in (source, compact_realtime_record(source)):
        sub = Transport('replay')
        result = replay(record, sub, allow_partial=True)
        assert result['replay']['match'] and result['replay']['partial']
        assert result['score_reward'] is None and result['turns'] == fail
        assert sub.index == fail * 3 and len(sub.commands) == fail


def test_full_cut_requires_terminal_or_genuine_budget_exhaustion():
    source, _ = record_case(attempts=2)
    for mutate in (
        lambda rec: rec.update(start_attempt_index=2),
        lambda rec: rec.update(turns=2, steps=rec['steps'][:2]),
        lambda rec: rec.update(turns=3, steps=rec['steps'][:3], rollout_budget_exhausted=True),
        lambda rec: rec.update(rollout_success=False),
    ):
        record = deepcopy(source)
        mutate(record)
        sub = Transport()
        with pytest.raises(ValueError, match='initial attempt|terminal outcome'):
            replay(record, sub)
        assert not sub.resets and not sub.commands
    budgeted = compact_realtime_record(record_case(steps=2)[0])
    assert budgeted['rollout_budget_exhausted'] and budgeted['rollout_step_budget'] == 2
    assert not budgeted['steps'][-1]['done']['__all__']
    sub = Transport('replay', steps=2)
    assert replay(budgeted, sub)['replay']['match'] and sub.index == 6


def test_compact_jsonl_standalone_start_attempt_and_no_images(tmp_path):
    source, live = record_case(attempts=2, start=2)
    source['model_trace_images'] = {'unreadable': 'discard me'}
    source['realtime_replay_request'] = {'start_attempt_index': '2', 'max_attempts': '2'}
    compact = compact_realtime_record(source)
    assert compact['realtime_replay_request'] == source['realtime_replay_request']
    assert validate_realtime_record(compact) == validate_realtime_record(source)
    path = tmp_path / 'compact.jsonl'
    encoded = json.dumps(compact)
    assert not any(key in encoded for key in ('model_trace', 'step_messages', 'assistant prose', 'wrong'))
    path.write_text(encoded + '\n', encoding='utf-8')
    sub = Transport('replay')
    results = run_replay({'replay': {'records_path': str(path), 'realtime': True, 'require_match': True}},
                         env_factory=lambda _: environment(sub))
    assert results[0]['replay']['match'] and results[0]['start_attempt_index'] == 2
    assert sub.resets == live.resets


@pytest.mark.parametrize('append', [False, True])
def test_output_cannot_replace_the_only_dispatch_record(tmp_path, append):
    path = tmp_path / 'realtime.jsonl'
    original = json.dumps(compact_realtime_record(record_case()[0])) + '\n'
    path.write_text(original, encoding='utf-8')
    with pytest.raises(ValueError, match='output_path'):
        run_replay({'replay': {'records_path': str(path), 'output_path': str(tmp_path / 'child' / '..' / path.name),
                               'realtime': True, 'append': append}})
    assert path.read_text(encoding='utf-8') == original


def test_unsupported_or_inconsistent_evidence_never_dispatches():
    source, _ = record_case()
    for mutate in (
        lambda rec: rec.pop('realtime_replay'),
        lambda rec: rec['realtime_replay'].update(version=True),
        lambda rec: rec['realtime_replay'].update(fast_policy_version=1),
        lambda rec: rec['steps'][1].update(fast_policy_selection={}),
        lambda rec: rec['steps'][1].pop('actions'),
        lambda rec: receipt(rec, 0).pop('dispatch'),
        lambda rec: receipt(rec, 1).pop('simulation_tick'),
        lambda rec: receipt(rec, 1).pop('last_applied_command_tick'),
        lambda rec: receipt(rec, 1).update(based_on_observation_seq=12345),
        lambda rec: receipt(rec, 2)['dispatch'].update(sent=True),
    ):
        record = deepcopy(source)
        mutate(record)
        sub = Transport()
        with pytest.raises(ValueError):
            replay(record, sub)
        assert sub.resets == [] and sub.commands == []
    with pytest.raises(ValueError, match='replay.realtime=true'):
        replay(source, realtime=False)
    sub = Transport('overshoot', stride=6)
    with pytest.raises(RuntimeError, match='Unreachable realtime dispatch'):
        replay(source, sub)
    assert not sub.commands


def test_per_step_mismatch_does_not_hide_behind_matching_totals():
    source, _ = record_case()
    source['steps'][0]['reward_total'] += .5
    source['steps'][1]['reward_total'] -= .5
    receipt(source, 1)['command_status'] = 'rejected_busy'
    with pytest.raises(RuntimeError, match='mismatch'):
        replay(source)
    report = replay(source, require_match=False)['replay']
    assert report['checks']['total_reward_match']
    assert not report['checks']['realtime_outcomes_match']
    assert not report['checks']['realtime_receipts_match']
    assert report['first_mismatch'] == {'turn_index': 0, 'field': 'reward_total'}


def test_default_recording_is_standalone_and_preserves_the_first_dispatch():
    source, live = record_case(capture=None, attempts=2)
    assert source['status'] == 'ok' and source['realtime_replay']['automatic'] is True
    assert source['start_attempt_index'] == 1
    assert [tick for tick, _ in live.commands] == [5, 20, 5, 20]
    assert replay(source)['replay']['match']
    assert replay(compact_realtime_record(source))['replay']['match']
    partial, _ = record_case(capture=None, fail=1, history_snapshot={0: []})
    assert replay(partial, allow_partial=True)['replay']['match']


@pytest.mark.parametrize('snapshot', [{}, {0: []}])
@pytest.mark.parametrize('capture', [True, None])
def test_empty_history_retains_exact_reset_metadata(snapshot, capture):
    source, _ = record_case(capture=capture, history_snapshot=snapshot)
    for record in (source, compact_realtime_record(source)):
        assert replay(record)['replay']['match']


@pytest.mark.parametrize('parallel', [False, True])
def test_default_runner_resume_recovers_sidecar_and_keeps_overrides_separate(tmp_path, parallel):
    module = run_parallel_api_eval if parallel else run_api_agent
    path, actions = tmp_path / 'results.jsonl', tmp_path / 'actions.jsonl'
    model = dict(name='scripted', provider='openai', model='scripted')
    case = dict(task_name='Clock', group_seed=7, env_id=0, case_id='time')
    config = {'env_cfg': {}, 'models': [model],
              'eval': {'output_path': str(path), 'cases': [case], 'skip_existing_results': True}}

    def run(expect_launch):
        sub = Transport()
        runtime = run_parallel_api_eval._model_stub(model, 0)
        runtime['agent'] = ScriptedAgent(sub, None)
        with (patch.object(run_api_agent, '_eval_env_uses_task_store', return_value=False),
              patch.object(module, 'load_eval_config', return_value=config),
              patch.object(module, 'build_model_runtimes', return_value=[runtime]),
              patch.object(module, 'ArkEnv', side_effect=lambda _: environment(sub)) as create):
            module.main(SimpleNamespace(config='fixture'))
        assert create.call_count == int(expect_launch)
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]

    original, = run(True)
    assert original['status'] == 'ok' and original['realtime_replay']['automatic']
    assert replay(original)['replay']['match']
    assert not actions.exists()
    config['eval']['realtime_replay_output_path'] = str(actions)
    assert run(False) == [original]
    assert replay(json.loads(actions.read_text(encoding='utf-8')))['replay']['match']
    case.update(max_attempts=2, start_attempt_index=2)
    assert len(run(True)) == 2
    assert len(run(False)) == 2
    case['record_realtime_replay'] = True
    assert len(run(True)) == 3
    assert len(run(False)) == 3
    config['eval'].pop('realtime_replay_output_path')
    case['record_realtime_replay'] = False
    results = run(True)
    assert len(results) == 4 and 'realtime_replay' not in results[-1]
    assert len(run(False)) == 4
    assert len(actions.read_text(encoding='utf-8').splitlines()) == 3


@pytest.mark.parametrize('parallel', [False, True])
def test_resume_honors_unmarked_results_but_checks_claimed_schedules(tmp_path, parallel):
    path = tmp_path / 'existing.jsonl'
    case = dict(task_name='Clock', group_seed=7, env_id=0, max_attempts=2, start_attempt_index=2)
    model = dict(name='scripted', provider='openai', model='scripted')
    source, _ = record_case(capture=None, attempts=2, start=2)
    runtime = run_parallel_api_eval._model_stub(model, 0)
    source['evaluation_identity'] = runtime['evaluation_identity']

    def resuming(row, **overrides):
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        cases = [{**case, **overrides}]
        if parallel:
            jobs = run_parallel_api_eval.build_parallel_eval_jobs(cases, [model])
            return bool(run_parallel_api_eval.load_existing_parallel_results(str(path), jobs))
        return bool(run_api_agent.load_existing_eval_results(str(path), cases, [runtime]))

    assert resuming(source)
    assert not resuming(source, start_attempt_index=1)
    receipt(source, 0).pop('dispatch')
    assert not resuming(source)
    source.pop('realtime_replay')
    source.pop('realtime_replay_request')
    assert resuming(source)
    assert not resuming(source, start_attempt_index=1)
    assert not resuming(source, record_realtime_replay=True)
    assert not resuming(source, record_realtime_replay=False)
    source.pop('reset_info')
    assert resuming(source)


def test_standard_sync_evaluation_and_replay_keep_the_previous_shape(tmp_path):
    class Synchronous(Transport):
        def __init__(self):
            super().__init__()
            self.env_info_mgr.env_config.pop('execution_mode')

        def _reset_prepared(self):
            self.ready.put(True)
            return super()._reset_prepared()

        def _step_sync(self, code_act, info=None):
            return {11: {'step_msg': ['done']}}, {11: 1.}, {11: True, '__all__': True}, {}

    with patch.object(Synchronous, 'try_enable_realtime_recording', side_effect=AssertionError):
        source, sub = record_case(capture=None, sub=Synchronous())
        assert source['status'] == 'ok' and sub._realtime_worker is None
        assert 'actions' not in source['steps'][0]
        path = tmp_path / 'sync.jsonl'
        path.write_text(json.dumps(source) + '\n', encoding='utf-8')
        result, = run_replay({'replay': {'records_path': str(path), 'require_match': True}},
                             env_factory=lambda _: environment(Synchronous()))
        assert result['replay']['match']
        for item in (source, result):
            assert not any('realtime_replay' in key for key in item)


@pytest.mark.parametrize('reason', ['profile', 'extension', 'eval', 'history', 'sampled'])
def test_auto_skips_nonordinary_realtime_runs(reason):
    class AlternatePlayer(Transport):
        def meta(self):
            meta = super().meta()
            if reason == 'extension':
                meta['fast_policy'] = {'version': 1}
            return meta

    sub = AlternatePlayer()
    if reason == 'profile':
        sub.env_info_mgr.env_config['realtime']['fast_policy_version'] = 1
        sub.env_info_mgr.env_config.update(action_mode='func', time_between_decisions=.25)
    case = dict(task_name='Clock', group_seed=7, env_id=0, case_id='time', max_attempts=1)
    if reason == 'eval':
        case['fast_policy_eval'] = {'tool_turn_budget': None}
    if reason == 'history':
        case['history_snapshot'] = {0: [[]]}
    runtime = dict(name='scripted', model='scripted', agent=ScriptedAgent(sub, None),
                   base_url=None, api_key_env=None)
    env = environment(sub)
    try:
        with patch.object(env.local_history_store, 'sample_snapshot',
                          return_value={0: [[]]} if reason == 'sampled' else {0: []}):
            record = evaluate_case(env, runtime, case)
            assert record['status'] == 'ok'
            assert 'realtime_replay' not in record and 'actions' not in record['steps'][0]
            assert 'dispatch' not in receipt(record, 0)
            with pytest.raises(ValueError, match='without fast policy|history prefixes|fast policy'):
                evaluate_case(env, runtime, {**case, 'record_realtime_replay': True})
    finally:
        env.close()


@pytest.mark.parametrize('missing', [0, 1, 3, 6])
def test_incomplete_auto_snapshot_keeps_the_live_rollout(missing):
    class OlderPlayer(Transport):
        def meta(self):
            value = super().meta()
            if self.index == missing:
                value.pop('last_applied_command_tick')
            return value

    source, live = record_case(capture=None, sub=OlderPlayer())
    assert source['status'] == 'ok' and len(live.commands) == 2
    assert 'realtime_replay' not in source and 'realtime_replay_request' not in source
    assert all('actions' not in step and 'dispatch' not in receipt(source, i)
               for i, step in enumerate(source['steps']))


@pytest.mark.parametrize('fail', [None, 1])
def test_direct_reuse_after_automatic_evaluation_has_no_dispatch(fail):
    sub = Transport()
    env = environment(sub)
    case = dict(task_name='Clock', group_seed=7, env_id=0, case_id='time', max_attempts=1)
    runtime = dict(name='scripted', model='scripted', agent=ScriptedAgent(sub, fail),
                   base_url=None, api_key_env=None)
    try:
        if fail is None:
            assert evaluate_case(env, runtime, case)['realtime_replay']['automatic']
        else:
            with pytest.raises(TimeoutError):
                evaluate_case(env, runtime, case)
        assert not sub.realtime_recording_enabled
        env.reset(task_name='Clock', group_seed=7, env_id=0, max_attempts=1)
        sub.ready.get(timeout=5)
        _, _, _, info = env.step({0: {'action': 'manual'}})
        assert 'dispatch' not in info['sub_env']['step']['realtime']
    finally:
        env.close()


def test_live_recording_can_be_disabled_and_strict_capture_requires_realtime():
    source, _ = record_case(capture=False)
    assert 'realtime_replay' not in source and 'dispatch' not in receipt(source, 0)
    assert 'actions' not in source['steps'][0]
    with pytest.raises(ValueError, match='version'):
        replay(source)
    for mode, fast in [('sync', 0), ('realtime', 2)]:
        sub = Transport()
        sub.env_info_mgr.env_config.update(execution_mode=mode, realtime={'fast_policy_version': fast})
        sub.enable_realtime_recording()
        with pytest.raises(ValueError, match='without fast policy'):
            sub.reset()
        assert sub.resets == []
