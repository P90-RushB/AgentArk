"""The evaluator owns all environment steps even during a continuous SDK turn."""

from copy import deepcopy

import pytest

from agent_ark.ark_eval.run_api_agent import build_error_result, evaluate_case
from agent_ark.ark_eval.trajectory_io import build_eval_trajectory_record
from test_partial_rollout_failure import CASE, Env, observation


class ContinuousAgent:
    def reset(self):
        self.events = ['reset']
        self.observations = []
        self.terminal_observation = None
        self.last_trace_by_agent = {}

    def enable_continuous_interaction(self):
        self.events.append('enable')

    def forward_with_trace(self, obs):
        self.events.append('decision')
        self.observations.append(deepcopy(obs[0]))
        skipped = obs[0].get('skip_infer', False)
        action = None if skipped else 'action'
        trace = {0: {'skipped': skipped, 'model_requests': [] if skipped else [{
            'purpose': 'action', 'request_messages': obs[0]['messages'],
            'request_transport': {'boundary': 'sdk_tool_result'},
        }]}}
        self.last_trace_by_agent = trace
        return {0: {'action': action, 'assistant': action}}, trace

    def finish_continuous_interaction(self, obs, *, terminal_reason):
        self.events.append(('finish', terminal_reason))
        self.terminal_observation = deepcopy(obs[0])
        return {0: {'model_requests': [{
            'purpose': 'terminal', 'request_messages': obs[0]['messages'],
            'request_transport': {'boundary': 'sdk_tool_result'},
        }]}}

    def abort_continuous_interaction(self):
        self.events.append('cleanup')


def runtime(agent):
    return dict(name='model', model='fixture', provider='codex', agent_type='codex',
                base_url=None, api_key_env=None, agent=agent, codex_action_transport='native',
                codex_action_transport_version=2, codex_interaction_mode='continuous')


class AttemptEnv(Env):
    max_attempts = 2
    max_steps_per_attempt = 3

    def step(self, actions, info=None):
        self.actions.append(actions[0]['action'])
        index = len(self.actions)
        auto_reset = index == 2
        terminal = index == 4
        obs = observation(index)
        if index == 1:
            obs[0]['skip_infer'] = True
        return obs, {0: float(index)}, {0: auto_reset or terminal, '__all__': terminal}, {
            'attempt': {'index': 1 if index <= 2 else 2, 'done': auto_reset or terminal,
                        'auto_reset': auto_reset, 'group_seed': 7},
            'rollout': {'success': terminal, 'truncated': False},
        }


def test_continuous_rollout_keeps_skip_auto_reset_and_final_result_boundaries():
    env, agent = AttemptEnv(), ContinuousAgent()
    result = evaluate_case(env, runtime(agent), CASE)
    assert result['status'] == 'ok' and result['rollout_success'] is True
    assert result['turns'] == 4 and result['total_reward'] == 10
    assert env.actions == ['action', None, 'action', 'action']
    assert agent.events == ['reset', 'enable', 'decision', 'decision', 'decision', 'decision',
                            ('finish', 'rollout_success'), 'cleanup']
    # A skip-infer transition keeps the preceding observation result pending;
    # the next inferable decision receives both settlements and the auto-reset.
    first, skipped, next_attempt, following = agent.observations
    assert 'continuous_step_result' not in first
    assert skipped['continuous_step_result']['transitions'][0]['reward_by_agent'] == {'0': 1.0}
    transitions = next_attempt['continuous_step_result']['transitions']
    assert [entry['reward_by_agent'] for entry in transitions] == [{'0': 1.0}, {'0': 2.0}]
    assert transitions[-1]['attempt']['auto_reset'] is True
    assert following['continuous_step_result']['transitions'][0]['reward_by_agent'] == {'0': 3.0}
    terminal = agent.terminal_observation['continuous_step_result']['transitions']
    assert terminal[0]['reward_by_agent'] == {'0': 4.0} and terminal[0]['rollout_success'] is True
    assert 'codex_continuous_terminal_trace' in result
    # Three inferable observations plus actual terminal image, never a synthetic screenshot.
    assert len(result['model_trace_images']) == 4


def test_continuous_env_failure_never_dispatches_again_and_releases_pending_callback():
    env, agent = Env(fail_step=2), ContinuousAgent()
    model = runtime(agent)
    with pytest.raises(TimeoutError) as caught:
        evaluate_case(env, model, CASE)
    result = build_error_result(model, CASE, caught.value)
    assert agent.events[-1] == 'cleanup' and agent.terminal_observation is None
    assert len(env.actions) == 2 and result['turns'] == 1
    assert result['partial_rollout']['failed_turn']['env_action_status'] == 'unknown'
    coverage = result['partial_rollout']['observation_coverage']
    assert coverage['completed_model_requests'] is False
    assert coverage['completed_sdk_observation_boundaries'] is True
    assert 'codex_continuous_terminal_trace' not in result


def test_continuous_prefix_stops_without_claiming_success():
    env, agent = Env(), ContinuousAgent()
    result = evaluate_case(env, runtime(agent), CASE, _completed_steps_limit=2)
    assert result['status'] == 'error' and result['error_type'] == 'PartialRolloutReplay'
    assert result['turns'] == 2 and result['rollout_complete'] is False
    assert ('finish', 'completed_prefix_limit') in agent.events


@pytest.mark.parametrize('event_kind,valid', [
    ('codex_continuous_terminal_cleanup', True),
    ('codex_continuous_terminal_integrity', False),
])
def test_terminal_cleanup_does_not_change_score_but_completed_item_mismatch_fails_audit(event_kind, valid):
    class TerminalAgent(ContinuousAgent):
        def finish_continuous_interaction(self, obs, *, terminal_reason):
            trace = super().finish_continuous_interaction(obs, terminal_reason=terminal_reason)
            trace[0]['agent_events'] = [{'kind': event_kind, 'status': 'error'}]
            return trace

    env, agent = Env(), TerminalAgent()
    model = runtime(agent)
    if valid:
        result = evaluate_case(env, model, CASE)
        assert result['status'] == 'ok' and result['score_reward'] == 5
    else:
        with pytest.raises(RuntimeError, match='evidence did not match') as caught:
            evaluate_case(env, model, CASE)
        result = build_error_result(model, CASE, caught.value)
        assert result['status'] == 'error' and result['turns'] == 5
        assert result['partial_rollout']['failed_turn']['phase'] == 'codex_terminal_integrity'
    assert result['codex_continuous_terminal_trace']['0']['agent_events'][0]['kind'] == event_kind
    assert len(env.actions) == 5


def test_full_trajectory_preserves_terminal_tool_observation_without_leaking_into_prefix():
    env, agent = Env(), ContinuousAgent()
    model = runtime(agent)
    result = evaluate_case(env, model, CASE)
    params = dict(result=result, case=CASE, model_runtime=model, history_snapshot={0: []},
                  include_images=True)
    full = build_eval_trajectory_record(**params, prefix_attempts=None)
    assert full['agent_trace']['codex_continuous_terminal_trace'] == result['codex_continuous_terminal_trace']
    assert full['agent_trace']['model_trace_images'] == result['model_trace_images']
    prefix = build_eval_trajectory_record(**params, prefix_attempts=0)
    assert 'codex_continuous_terminal_trace' not in prefix['agent_trace']
    assert prefix['agent_trace']['model_trace_images'] == {}
