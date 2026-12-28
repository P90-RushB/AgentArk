"""Offline coverage for opt-in asynchronous ownership and its policy tools."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import yaml

from agent_ark.ark_env.realtime_replay_v2 import validate_replay_v2
from agent_ark.ark_env.vision_program import VisionWorkspace
from agent_ark.ark_eval.fast_policy import build_application_choices, eval_task_resume_name
from agent_ark.ark_eval.fast_replay import fast_replay_cut_counts
from agent_ark.ark_eval.run_api_agent import build_error_result, build_eval_cases, evaluate_case
from test_application_choices import EVALUATION, MANIFEST, OVERRIDES, options
from test_task_fast_policy_defaults import _mods, _preset, _task
from test_vision_controller import _INFO, _PING, rig, write  # noqa: F401


_BACKGROUND = dict(enabled=True, max_sim_seconds=120, max_wall_seconds=180, max_actions=128)
_COUNTING = """def on_sample(rgb, sample, state):
    count = state.get('count', 0)
    assert sample['seq'] > state.get('seq', -1)
    state.update(count=count + 1, seq=sample['seq'])
    if count == 0:
        return {'name': 'Ping', 'arguments': {}}
    return {'name': 'Tap', 'arguments': {'x': count % 4}}
"""
_REPLACEMENT = """def on_sample(rgb, sample, state):
    return {'name': 'Tap', 'arguments': {'x': 4}}
"""
_TAP_FOUR = '<tool_call>{"name":"Tap","arguments":{"x":4}}</tool_call>'
_END_ATTEMPT = '<tool_call>{"name":"EndAttempt","arguments":{}}</tool_call>'


def _evaluation(background, **overrides):
    program = {**EVALUATION['vision_program'], 'background_controller': background, **overrides}
    return options({**EVALUATION, 'vision_program': program})


def _start(rig, source=_COUNTING, **overrides):
    return rig.env.start_background_controller(**{
        'program': write(rig.work, source), 'camera_id': 0, 'max_sim_ms': 120000,
        'max_wall_seconds': 5, 'max_actions': 64, 'info': _INFO, **overrides,
    })


def _wait_for(predicate, timeout=3):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, 'The expected background event did not occur'
        time.sleep(.01)


def _actions(player):
    return [command['actions'][1] for command in player.commands]


def test_background_opt_in_advertises_tools_without_changing_default_profile():
    legacy = options()
    enabled = _evaluation(_BACKGROUND)
    assert _evaluation({'enabled': False}) == legacy
    assert eval_task_resume_name('Game', legacy) != eval_task_resume_name('Game', enabled)

    def tools(case):
        program = case['fast_policy_eval']['vision_program']
        return {choice.spec.name: choice for choice in build_application_choices(MANIFEST, program)}

    ordinary, opted_in = tools(legacy), tools(enabled)
    assert set(opted_in) - set(ordinary) == {
        'start_background_controller', 'background_controller_status',
        'replace_background_controller', 'stop_background_controller',
    }
    for name, choice in ordinary.items():
        assert opted_in[name].spec == choice.spec
    start, stop = opted_in['start_background_controller'], opted_in['stop_background_controller']
    selection = {'policy_id': 'a' * 64, 'camera_id': 0}
    assert start.normalize(selection) == (None, selection)
    assert opted_in['replace_background_controller'].normalize(selection) == (None, selection)
    assert opted_in['background_controller_status'].normalize({}) == (None, {})
    assert stop.normalize({}) == (None, {})
    with pytest.raises(ValueError):
        start.normalize({**selection, 'max_actions': 300})
    with pytest.raises(ValueError):
        stop.normalize({'action': _PING})


@pytest.mark.parametrize('override', [
    {'max_sim_seconds': 301}, {'max_wall_seconds': 601}, {'max_actions': 513}, {'max_actions': True},
])
def test_background_controller_requires_bounded_configuration(override):
    with pytest.raises(ValueError):
        _evaluation({**_BACKGROUND, **override})


def test_background_controller_is_unavailable_in_trigger_mode():
    with pytest.raises(ValueError):
        _evaluation(_BACKGROUND, mode='trigger', max_actions_per_delegation=1)


def test_background_is_inherited_only_by_the_selected_video_profile(tmp_path):
    mods = _mods(tmp_path)
    config_path = _task(mods, 'TestArcade', _preset('ordinary'))
    _task(mods, 'Legacy', 'task_name: Legacy\nmax_attempts: 1\nmax_steps_per_attempt: 5\n')
    original = {p.name: p.read_bytes() for p in mods.glob('config.*')}
    env = {'mod_path': str(mods)}
    evaluation = {'task_names': ['PublicArena'], 'group_seeds': [3],
                  'execution_profile': 'local_experimental'}
    evaluation_override = {'vision_program': {'background_controller': {'enabled': False}}}
    for mode in ('coin_transfer', 'claw', 'ball', 'pusher', 'orb', 'video', 'full'):
        ordinary = mode in ('coin_transfer', 'claw')
        cfg = yaml.safe_load(_preset('ordinary' if ordinary else 'vision'))
        cfg['task_params']['subtask'] = mode
        if not ordinary:
            cfg['eval']['vision_program'] = dict(EVALUATION['vision_program'])
            if mode == 'video':
                cfg['eval']['vision_program']['exercise_program'] = True
                cfg['eval']['vision_program']['background_controller'] = {'enabled': True}
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')

        case, = build_eval_cases(env, evaluation)
        if ordinary:
            assert 'fast_policy_eval' not in case
            continue
        disabled, = build_eval_cases(env, {**evaluation, **evaluation_override})
        program = case['fast_policy_eval']['vision_program']
        assert ('background_controller' in program) is (mode == 'video')
        previous_program = disabled['fast_policy_eval']['vision_program']
        assert 'background_prompt_version' not in previous_program
        assert {k: v for k, v in program.items() if k not in {
            'background_controller', 'background_model_turns_version', 'background_prompt_version',
        }} == previous_program
        if mode == 'video':
            assert program['background_model_turns_version'] == 1
            assert program['background_prompt_version'] == 1
            assert program['background_controller'] == {
                'max_sim_ms': 120000, 'max_wall_seconds': 180, 'max_actions': 128,
            }
            assert eval_task_resume_name('PublicArena', case) != eval_task_resume_name('PublicArena', disabled)
            shorter, = build_eval_cases(env, {**evaluation, 'vision_program': {
                'background_controller': {'max_wall_seconds': 60},
            }})
            assert shorter['fast_policy_eval']['vision_program']['background_controller'] == {
                **program['background_controller'], 'max_wall_seconds': 60,
            }
            trigger, = build_eval_cases(env, {**evaluation, 'vision_program': {'mode': 'trigger'}})
            trigger_program = trigger['fast_policy_eval']['vision_program']
            assert trigger_program['mode'] == 'trigger' and 'background_controller' not in trigger_program
            assert 'background_prompt_version' not in trigger_program
            inactive, = build_eval_cases(env, {**evaluation, 'vision_program': {'enabled': False}})
            assert 'vision_program' not in inactive['fast_policy_eval']
            with pytest.raises(ValueError, match='execution_profile=local_experimental'):
                build_eval_cases(env, {k: v for k, v in evaluation.items() if k != 'execution_profile'})
        else:
            assert case['fast_policy_eval'] == disabled['fast_policy_eval']

    legacy, = build_eval_cases(env, {**evaluation, 'task_names': ['Legacy']})
    assert 'fast_policy_eval' not in legacy
    assert {p.name: p.read_bytes() for p in mods.glob('config.*')} == original


@pytest.mark.parametrize('revision, status', [(1, 'armed'), (2, 'rejected_scope')])
def test_arming_takes_one_recorded_observation_without_dispatch(rig, revision, status):
    rig.owner.configure_recording_v2(True)
    rig.env.sub_env.reset()
    _, _, _, info = rig.env.arm_background_controller(
        workspace=rig.work, info={'fast_policy_scope_revision': revision},
    )
    assert info['background_controller']['status'] == status
    assert rig.env._attempt_step == 0 and not rig.player.commands
    events = validate_replay_v2(rig.owner.export_replay_v2(rig.owner.replay_v2_checkpoint()))
    assert [event['kind'] for event in events] == ['reset', 'cut']
    assert not events[-1]['sent_actions']


def test_arming_is_rejected_while_a_foreground_action_is_in_flight(rig):
    player = rig.player
    player.freeze_after_accept = True
    try:
        rig.env.step({1: _PING})
        assert player.acceptance_published.is_set() and player.completed is None
        _, _, _, info = rig.env.arm_background_controller(workspace=rig.work, info=_INFO)
        assert info['background_controller']['status'] == 'rejected_busy'
        assert _actions(player) == [_PING] and not player.subscriptions
    finally:
        player.freeze_after_accept = False


def test_background_controller_advances_same_policy_during_foreground_wait(rig):
    player = rig.player
    player.clock.clear()
    controller = _start(rig)
    try:
        # The call returned even though the player has not produced a new frame.
        assert not controller.done() and not player.commands
        with pytest.raises(RuntimeError, match='background controller'):
            rig.env.step({1: _PING})
        with pytest.raises(RuntimeError, match='background controller'):
            rig.env.reset()
        player.clock.set()
        # No model callback, step or poll of the environment is needed to advance.
        _wait_for(lambda: len(player.commands) >= 3)
    finally:
        player.clock.set()
        _, reward, done, info = rig.env.stop_background_controller()

    assert info['background_controller']['control_safe'] and not done['__all__']
    assert _actions(player)[:3] == [
        _PING, '<tool_call>{"name":"Tap","arguments":{"x":1}}</tool_call>',
        '<tool_call>{"name":"Tap","arguments":{"x":2}}</tool_call>',
    ]
    assert sum(subscription['active'] for subscription in player.subscriptions) == 1
    receipt = info['controller']
    assert receipt['sent'] == receipt['logical_actions_delta'] == len(player.commands) == rig.env._attempt_step
    deliveries = [step for step in receipt['steps'] if step['sent_to_unity']]
    assert [step['command_seq'] for step in deliveries] == list(range(1, len(player.commands) + 1))
    assert reward[1] == pytest.approx(sum(step['reward'].get(1, 0) for step in deliveries))
    assert not rig.work._workers


def test_takeover_waits_for_in_flight_action_then_accepts_foreground(rig):
    player = rig.player
    player.freeze_after_accept = True
    controller = _start(rig)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert player.acceptance_published.wait(timeout=3)
            assert player.completed is None
            controller.request_stop()
            takeover = pool.submit(rig.env.stop_background_controller)
            with pytest.raises(TimeoutError):
                takeover.result(timeout=.08)
            assert len(player.commands) == 1 and not controller.done()
        finally:
            player.freeze_after_accept = False
        _, reward, _, info = takeover.result(timeout=3)

    assert info['background_controller']['control_safe']
    assert info['controller']['sent'] == info['controller']['logical_actions_delta'] == 1
    assert reward == {1: .1} and rig.env._attempt_step == 1
    (sent,) = [step for step in info['controller']['steps'] if step['sent_to_unity']]
    assert sent['completion_tick'] > sent['dispatch_tick']
    assert len(player.commands) == 1 and not rig.work._workers
    rig.env.step({1: _PING})
    assert len(player.commands) == 2 and rig.env._attempt_step == 2


def test_background_snapshots_deliver_only_unseen_messages_without_consuming_reward(rig):
    env = rig.env
    env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=True, return_mode='delta')

    def finalize(obs, rollout_done):
        obs[1]['messages'] = [{'step': len(rig.transitions)}]
        return obs

    env.rollout_ctx.finalize_obs = finalize
    _start(rig)
    after = 0
    try:
        _wait_for(lambda: env.peek_background_controller() is not None)
        first = env.peek_background_controller()
        assert first.transition[0][1]['messages'] == [{'step': i} for i in range(1, first.cursor + 1)]
        # Mutating the returned model-facing maps must not change the live journal.
        first.transition[0][1]['messages'][0]['step'] = -1
        first.transition[3]['attempt']['index'] = -1
        fresh = env.peek_background_controller()
        assert fresh.transition[0][1]['messages'][0]['step'] == 1
        assert fresh.transition[3]['attempt']['index'] == 1

        _wait_for(lambda: env.peek_background_controller(after=first.cursor) is not None)
        second = env.peek_background_controller(after=first.cursor)
        assert second.transition[0][1]['messages'] == [
            {'step': i} for i in range(first.cursor + 1, second.cursor + 1)
        ]
        after = second.cursor
    finally:
        obs, reward, _, output = env.stop_background_controller(after=after)

    group = output['controller']
    assert group['sent'] == group['logical_actions_delta'] == len(rig.player.commands)
    assert reward[1] == pytest.approx(sum(step['reward'].get(1, 0) for step in group['steps']))
    assert output['background_controller']['cursor'] == len(group['steps'])
    assert obs[1]['messages'] == [
        {'step': i} for i in range(after + 1, output['background_controller']['cursor'] + 1)
    ]
    assert env.peek_background_controller() is None


def test_natural_terminal_stops_before_next_attempt(rig):
    rig.player.end_on_complete = True
    controller = _start(rig)
    _wait_for(controller.done)
    obs, reward, done, info = rig.env.stop_background_controller()

    assert info['background_controller']['control_safe']
    assert info['attempt']['auto_reset'] and not done['__all__']
    assert info['controller']['status'] == 'terminal'
    assert len(rig.player.commands) == 1 and reward == {1: .1}
    assert obs[1]['realtime']['episode_epoch'] == 'session-2'
    assert not rig.work._workers


def test_wall_deadline_leaves_no_unsent_action_or_worker(rig):
    rig.player.clock.clear()
    controller = _start(rig, 'def on_sample(*args): return "wait"', max_wall_seconds=1)
    try:
        # No simulation time elapses, yet the lease still comes to an end.
        _wait_for(controller.done, timeout=3)
    finally:
        _, _, _, info = rig.env.stop_background_controller()
        rig.player.clock.set()
    assert info['background_controller']['control_safe']
    assert info['controller']['status'] in ('wall_timeout', 'observation_stalled')
    assert info['controller']['sent'] == 0 and not rig.player.commands and not rig.work._workers


def test_unconfirmed_in_flight_action_blocks_takeover(rig):
    player = rig.player
    player.freeze_after_accept = True
    controller = _start(rig, max_wall_seconds=2)
    try:
        assert player.acceptance_published.wait(timeout=1.8)
        _wait_for(controller.done)
        _, _, _, info = rig.env.stop_background_controller()
        assert not info['background_controller']['control_safe']
        assert info['controller']['status'] == 'action_in_flight'
        assert len(player.commands) == 1
        with pytest.raises(RuntimeError):
            rig.env.step({1: _PING})
        with pytest.raises(RuntimeError):
            rig.env.reset()
    finally:
        player.freeze_after_accept = False


@pytest.fixture
def planner_rig(rig, monkeypatch):
    env, player = rig.env, rig.player
    env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=False, return_mode='full')
    env.sub_env.env_info_mgr.env_config.update(OVERRIDES, max_steps_per_attempt=64)
    env.sub_env._record_realtime = False
    env.sub_env._auto_record_realtime = False
    env.sub_env._replay_realtime_v2 = None
    tick = rig.owner._tick
    reset = env.sub_env.reset

    def decision_tick(command):
        # A Player replay exchange must advance its observation sequence.
        # The shared fake otherwise takes three heartbeats to produce one observation.
        if player.clock.is_set():
            player.advance_count += 2
        return tick(command)

    def clocked_reset(**kwargs):
        result = reset(**kwargs)
        player.clock.set()
        return result

    monkeypatch.setattr(env.sub_env, 'reset', clocked_reset)
    monkeypatch.setattr(rig.owner, '_tick', decision_tick)
    rig.published = {}
    publish = VisionWorkspace.publish

    def publish_and_remember(workspace, entrypoint, *args, **kwargs):
        if entrypoint == 'replacement.py':
            # Stand in for a slow publication. The old policy must still
            # dispatch from fresh frames while the host is staging files.
            count = len(player.commands)
            _wait_for(lambda: len(player.commands) > count)
        program = publish(workspace, entrypoint, *args, **kwargs)
        rig.published[entrypoint] = program.policy_id
        return program

    monkeypatch.setattr(VisionWorkspace, 'publish', publish_and_remember)
    return rig


def _choice(name, **arguments):
    return {1: {'action': None, 'action_selection': {'name': name, 'arguments': arguments}}}


def _planner_inputs(agent, budget):
    model = dict(agent=agent, model='script', name='script', provider=None,
                 base_url=None, api_key_env=None, agent_type='simple')
    case = dict(case_id='background-controller-fake', task_name='Game', group_seed=1,
                max_attempts=1, record_realtime_replay=True, **_evaluation(_BACKGROUND))
    case['fast_policy_eval']['tool_turn_budget'] = budget
    return model, case


class _ScriptedPlanner:
    def __init__(self, rig):
        self.rig = rig
        self.player = rig.player

    def reset(self):
        self.turn = 0

    def enable_application_choices(self, choices):
        assert {
            'start_background_controller', 'background_controller_status',
            'replace_background_controller', 'stop_background_controller',
        } <= {item.spec.name for item in choices}

    @contextmanager
    def application_workspace(self, directory, **_):
        self.directory = Path(directory)
        (self.directory / 'policy.py').write_text(_COUNTING, encoding='utf-8')
        yield

    def forward_with_details(self, obs):
        self.turn += 1
        if self.turn == 1:
            return _choice('publish_policy', entrypoint='policy.py')
        if self.turn == 2:
            return _choice('start_background_controller', policy_id=self.rig.published['policy.py'], camera_id=0)
        return self.respond(obs)

    def wait_for_progress(self):
        command_count = len(self.player.commands)
        _wait_for(lambda: len(self.player.commands) > command_count)


@pytest.mark.parametrize('return_mode', ['full', 'delta'])
def test_runner_keeps_policy_across_status_publication_and_rejected_choices(planner_rig, return_mode):
    rig = planner_rig
    observed_messages = []
    if return_mode == 'delta':
        rig.env.rollout_ctx.msg_ctx = SimpleNamespace(append_only=True, return_mode='delta')
        next_message = 0

        def finalize_obs(obs, rollout_done):
            nonlocal next_message
            obs[1]['messages'] = [{'role': 'user', 'content': f'observation {next_message}'}]
            next_message += 1
            return obs

        rig.env.rollout_ctx.finalize_obs = finalize_obs

    class ReplaceThenStop(_ScriptedPlanner):
        def forward_with_details(self, obs):
            observed_messages.extend(msg['content'] for msg in obs[1].get('messages', ()))
            return super().forward_with_details(obs)

        def respond(self, obs):
            if self.turn == 3:
                self.stale_seq = obs[1]['realtime']['observation_seq']
                _wait_for(lambda: self.rig.env.peek_background_controller() is not None)
                return _choice('background_controller_status')
            if self.turn == 4:
                assert obs[1]['realtime']['observation_seq'] > self.stale_seq
                self.wait_for_progress()
                return {1: {'action': _END_ATTEMPT}}
            if self.turn == 5:
                self.wait_for_progress()
                (self.directory / 'replacement.py').write_text(_REPLACEMENT, encoding='utf-8')
                self.wait_for_progress()
                return _choice('publish_policy', entrypoint='replacement.py')
            if self.turn == 6:
                assert 'replacement.py' in self.rig.published
                assert _TAP_FOUR not in _actions(self.player)
                self.wait_for_progress()
                return _choice('replace_background_controller', policy_id='a' * 64, camera_id=0)
            if self.turn == 7:
                assert _TAP_FOUR not in _actions(self.player)
                (self.directory / 'missing_callback.py').write_text('setting = 1\n', encoding='utf-8')
                self.wait_for_progress()
                return _choice('publish_policy', entrypoint='missing_callback.py')
            if self.turn == 8:
                self.wait_for_progress()
                return _choice('replace_background_controller',
                               policy_id=self.rig.published['missing_callback.py'], camera_id=0)
            if self.turn == 9:
                assert _TAP_FOUR not in _actions(self.player)
                self.wait_for_progress()
                return _choice('replace_background_controller',
                               policy_id=self.rig.published['replacement.py'], camera_id=0)
            if self.turn == 10:
                _wait_for(lambda: _TAP_FOUR in _actions(self.player))
                self.wait_for_progress()
                return _choice('background_controller_status')
            if self.turn == 11:
                self.wait_for_progress()
                return _choice('stop_background_controller')
            assert self.turn == 12 and _END_ATTEMPT not in _actions(self.player)
            return {1: {'action': _PING}}

    result = evaluate_case(rig.env, *_planner_inputs(ReplaceThenStop(rig), 12))

    assert result['background_model_turns_version'] == 1
    assert result['model_turn_count'] == len(result['model_turns']) == 12
    assert [turn['turn_index'] for turn in result['model_turns']] == list(range(12))
    first_status, rejected, publication, unknown = result['model_turns'][2:6]
    another_publication, invalid, replace, second_status, stop = result['model_turns'][6:11]
    assert first_status['background_status'] == second_status['background_status'] == 'running'
    assert rejected['background_status'] == 'rejected_active'
    assert publication['background_status'] == 'published'
    assert publication['published_program']['policy_id'] == rig.published['replacement.py']
    assert unknown['background_status'] == 'unknown_policy'
    assert another_publication['background_status'] == 'published'
    assert invalid['background_status'] == 'invalid_program'
    assert replace['background_status'] == 'replaced'
    assert stop['background_status'] == 'stopped'

    groups = [step['info']['controller'] for step in result['steps'] if 'controller' in step['info']]
    old, new = groups
    assert [group['policy_id'] for group in groups] == [rig.published[name] for name in ('policy.py', 'replacement.py')]
    old_actions, new_actions = [
        [step['action'] for step in group['steps'] if step['sent_to_unity']] for group in groups
    ]
    assert old_actions[0] == _PING and len(old_actions) >= 5
    assert [json.loads(action.removeprefix('<tool_call>').removesuffix('</tool_call>'))['arguments']['x']
            for action in old_actions[1:]] == [count % 4 for count in range(1, len(old_actions))]
    assert new_actions == [_TAP_FOUR] * len(new_actions) and len(new_actions) >= 2
    last_old = [step for step in old['steps'] if step['sent_to_unity']][-1]
    first_new = next(step for step in new['steps'] if step['sent_to_unity'])
    assert last_old['completion_tick'] <= first_new['dispatch_tick']
    assert _actions(rig.player) == old_actions + new_actions + [_PING]
    assert sum(sub['active'] for sub in rig.player.subscriptions) == 2
    assert result['attempt_rewards'][0]['logical_actions'] == len(rig.player.commands)
    assert result['turns'] == len(result['steps']) < result['model_turn_count']
    assert sum(fast_replay_cut_counts(result)) == sum(
        event['kind'] == 'cut' for event in result['realtime_replay']['events']
    )
    if return_mode == 'delta':
        assert len(observed_messages) >= len(old_actions) + len(new_actions)
        assert observed_messages == [f'observation {i}' for i in range(len(observed_messages))]


@pytest.mark.parametrize('reply', ['timeout', 'budget'])
def test_active_runner_settles_confirmed_actions_on_model_failure_or_budget(planner_rig, reply):
    rig = planner_rig

    class TimeoutOrBudget(_ScriptedPlanner):
        def respond(self, obs):
            assert self.turn == 3
            _wait_for(lambda: len(self.player.commands) >= 2)
            if reply == 'timeout':
                raise TimeoutError('scripted model timeout')
            return _choice('background_controller_status')

    model, case = _planner_inputs(TimeoutOrBudget(rig), 3)
    if reply == 'timeout':
        with pytest.raises(TimeoutError, match='scripted model timeout') as error:
            evaluate_case(rig.env, model, case)
        result = build_error_result(model, case, error.value)
        assert result['status'] == 'error' and result['rollout_complete'] is False
    else:
        result = evaluate_case(rig.env, model, case)
        assert result['rollout_budget_exhausted']
        assert result['model_turn_count'] == len(result['model_turns']) == 3
        assert result['model_turns'][-1]['background_status'] == 'running'

    assert result['background_model_turns_version'] == 1
    assert len(result['steps']) == 3
    controller = result['steps'][-1]['info']['controller']
    assert controller['logical_actions_delta'] == len(rig.player.commands) >= 2
    assert result['total_reward'] == pytest.approx(sum(step['reward_total'] for step in result['steps']))
    assert fast_replay_cut_counts(result) == (1, 1, len(controller['steps']))
    assert _END_ATTEMPT not in _actions(rig.player)


def test_quota_failure_reports_reason_without_interrupting_background_policy(planner_rig):
    rig = planner_rig

    class TryOverQuota(_ScriptedPlanner):
        def respond(self, obs):
            if self.turn == 3:
                self.wait_for_progress()
                self.previous_commands = len(self.player.commands)
                (self.directory / 'over_limit.py').write_text(_REPLACEMENT, encoding='utf-8')
                return _choice('publish_policy', entrypoint='over_limit.py')
            assert self.turn == 4
            assert '1 of 1 unique programs' in obs[1]['decision_context']
            assert 'still running' in obs[1]['decision_context']
            _wait_for(lambda: len(self.player.commands) > self.previous_commands)
            return _choice('stop_background_controller')

    model, case = _planner_inputs(TryOverQuota(rig), 4)
    case['fast_policy_eval']['vision_program']['max_unique_publications'] = 1
    result = evaluate_case(rig.env, model, case)
    failure = result['model_turns'][2]
    assert failure['background_status'] == 'invalid_program'
    assert '1 of 1 unique programs' in failure['runtime_error']
    assert 'over_limit.py' not in rig.published
    assert result['steps'][-1]['info']['controller']['policy_id'] == rig.published['policy.py']
    assert result['steps'][-1]['info']['controller']['sent'] >= 2
    assert fast_replay_cut_counts(result) == (1, 1, len(result['steps'][-1]['info']['controller']['steps']))


def test_natural_terminal_discards_model_response_based_on_old_attempt(planner_rig):
    rig = planner_rig
    rig.player.end_on_complete = True

    class ReturnOldAction(_ScriptedPlanner):
        def respond(self, obs):
            assert self.turn == 3
            _wait_for(self.rig.env.background_controller_done)
            return {1: {'action': _END_ATTEMPT}}

    result = evaluate_case(rig.env, *_planner_inputs(ReturnOldAction(rig), 4))

    assert result['model_turn_count'] == 3
    assert _actions(rig.player) == [_PING]
    controller = result['steps'][-1]['info']['controller']
    assert controller['status'] == 'terminal' and controller['sent'] == 1
    assert fast_replay_cut_counts(result) == (1, 1, len(controller['steps']))


def test_scope_change_after_arming_prevents_start(planner_rig, monkeypatch):
    rig = planner_rig
    arm = rig.env.arm_background_controller

    def arm_then_change_scope(**kwargs):
        result = arm(**kwargs)
        rig.player.revision = 2
        _wait_for(lambda: rig.env.fast_policy_manifest()['scope_revision'] == 2)
        return result

    monkeypatch.setattr(rig.env, 'arm_background_controller', arm_then_change_scope)

    class MoveInNewScope(_ScriptedPlanner):
        def respond(self, obs):
            assert self.turn == 3 and not self.player.commands and not self.player.subscriptions
            return {1: {'action': _PING}}

    result = evaluate_case(rig.env, *_planner_inputs(MoveInNewScope(rig), 3))
    assert _actions(rig.player) == [_PING] and not rig.player.subscriptions
    assert result['steps'][1]['info']['background_controller']['status'] == 'armed'
    assert 'controller' not in result['steps'][-1]['info']
    assert fast_replay_cut_counts(result) == (1, 1, 1)
