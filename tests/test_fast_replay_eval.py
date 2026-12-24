"""Validate the evaluation-level replay contract independently of the transport."""

from copy import deepcopy
import json
from unittest.mock import Mock

import pytest

from agent_ark.ark_eval.fast_replay import compact_fast_replay_record, fast_replay_cut_counts
from agent_ark.ark_eval.run_api_agent import (_finalize_realtime_record, _realtime_evidence,
                                              summarize_attempt_rewards)
from agent_ark.ark_eval.run_replay import replay_record


def _state(tick, seq, *, terminal=False):
    return {
        'realtime': {
            'protocol_version': 1, 'simulation_tick': tick, 'observation_seq': seq,
            'simulation_time': tick / 200, 'logical_actions': 0, 'last_command_seq': 0,
            'last_applied_command_seq': 0, 'last_applied_command_tick': 0,
            'command_status': 'idle', 'terminal': terminal,
        },
        'fast': {'version': 2},
    }


def _record(*, partial=False, controller=False, history_seeded=False):
    reset_state = _state(40, 1)
    final_state = _state(120, 3, terminal=not partial)
    reset = {'kind': 'reset', 'clock': [40, 1], 'state': reset_state}
    attempt = {'index': 1, 'done': not partial, 'success': not partial, 'auto_reset': False}
    reset_info = {
        'attempt': {'index': 1}, 'rollout': {'history_snapshot_seeded': history_seeded},
        'sub_env': {'reset': {'realtime': reset_state['realtime']}},
        'truncated': {'0': False, '__all__': False},
    }
    cut = {
        'kind': 'cut', 'clock': [120, 3], 'delivery': 'ordinary', 'state': final_state,
        'outcome': {
            'reward': {'0': 1.0}, 'done': {'0': not partial, '__all__': not partial},
            'truncated': {}, 'func_render_errors': {},
        },
        'sent_actions': {},
    }
    info = {
        'attempt': attempt, 'rollout': {'success': not partial, 'truncated': False},
        'sub_env': {'step': {'realtime': final_state['realtime']}},
        'truncated': {'0': False, '__all__': False},
    }
    events = [reset, cut]
    if controller:
        receipt = {
            'version': 2, 'status': 'no_trigger', 'sent_to_unity': False,
            'logical_actions_delta': 0, 'observation_seq': 3, 'vision_op': 'run_controller',
            'policy_id': 'script', 'started_sim_time': 0.2, 'ended_sim_time': 0.6,
        }
        cut.update(delivery='fast', fast_policy=receipt)
        earlier = {**deepcopy(cut), 'clock': [80, 2], 'state': _state(80, 2)}
        earlier['fast_policy']['observation_seq'] = 2
        earlier['outcome']['done'] = {'0': False, '__all__': False}
        info['controller'] = {'steps': [earlier['fast_policy'], receipt]}
        events.insert(1, earlier)
    step = {
        'turn_index': 0, 'realtime_replay_event_end': len(events),
        'actions': {'0': {'action': None}}, 'reward_total': 1.0, 'reward_by_agent': {'0': 1.0},
        'done': cut['outcome']['done'], 'info': info, 'request_messages': ['IMAGE_BYTES_TEST'],
    }
    result = {
        'status': 'ok', 'requested_task_name': 'Test', 'requested_group_seed': 46,
        'start_attempt_index': 1, 'max_attempts': 1, 'max_steps_per_attempt': 5,
        'rollout_step_budget': 5, 'fast_policy_eval': {'effective_tool_turn_budget': 5},
        'turns': 1, 'steps': [step], 'reset_info': reset_info,
        'rollout_terminal': not partial, 'rollout_success': not partial, 'rollout_truncated': False,
        'score_reward': 1.0, 'total_reward': 1.0,
        'attempt_rewards': summarize_attempt_rewards([step], reset_info)['attempts'],
        'realtime_replay': {'version': 2, 'fast_policy_version': 2, 'events': events},
    }
    if partial:
        step['partial_step_version'] = 1
        result.update(status='error', rollout_complete=False, score_reward=None,
                      partial_rollout={'version': 1, 'complete': False})
    return result


def _stub_env(record):
    env = Mock(max_attempts=1, max_steps_per_attempt=5, current_attempt_index=1)
    env.sub_env.realtime_replay_v2_checkpoint.side_effect = [1, len(record['realtime_replay']['events'])]
    env.reset.return_value = {}, deepcopy(record['reset_info'])
    step = record['steps'][0]
    info = deepcopy(step['info'])
    info['truncated'][0] = info['truncated'].pop('0')
    env.replay_realtime_v2_turn.return_value = {}, {0: 1.0}, step['done'], info
    return env


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('history_seeded', [False, True])
def test_compact_v2_replay_keeps_controller_cuts_and_empty_history(partial, history_seeded):
    record = _record(partial=partial, controller=True, history_seeded=history_seeded)
    wire = json.dumps(compact_fast_replay_record(record))
    assert 'IMAGE_BYTES_TEST' not in wire
    source = json.loads(wire)
    env = _stub_env(source)
    result = replay_record(env=env, record=source,
                           replay_cfg={'realtime': True, 'allow_partial': partial, 'require_match': True})
    assert result['replay']['match']
    assert env.reset.call_args.kwargs['history_snapshot'] == ({0: []} if history_seeded else {})
    env.replay_realtime_v2_turn.assert_called_once_with(source['steps'][0], 2)
    assert result['score_reward'] == (None if partial else 1.0)
    assert result['rollout_terminal'] is (not partial)


def test_v2_rejects_split_controller_and_nonterminal_complete_record_before_reset():
    record = _record(controller=True)
    env = Mock()
    record['steps'][0]['realtime_replay_event_end'] -= 1
    with pytest.raises(ValueError, match='delivered observations'):
        replay_record(env=env, record=record, replay_cfg={'realtime': True})
    env.reset.assert_not_called()

    record = _record()
    record['steps'][0]['info']['rollout']['success'] = False
    with pytest.raises(ValueError, match='terminal rollout outcome'):
        fast_replay_cut_counts(record)


def test_v2_budget_termination_and_unsealed_automatic_record():
    record = _record()
    record['steps'][0]['info']['rollout']['success'] = False
    record['fast_policy_eval']['effective_tool_turn_budget'] = 1
    record.update(rollout_budget_exhausted=True, rollout_success=False, rollout_truncated=True)
    env = _stub_env(record)
    result = replay_record(env=env, record=record, replay_cfg={'realtime': True, 'require_match': True})
    assert result['rollout_budget_exhausted']
    assert result['done_all'] and result['truncated_all']

    record['realtime_replay']['automatic'] = True
    record['steps'][0]['realtime_replay_event_end'] = 1
    _finalize_realtime_record(record, {'fast_policy_eval': {}})
    assert 'realtime_replay' not in record
    assert record['status'] == 'ok' and record['score_reward'] == 1.0


def test_v2_missing_evidence_does_not_replace_live_evaluation_or_existing_error():
    sub = Mock()
    sub.export_realtime_replay_v2.side_effect = ValueError('recorder not available')
    steps = [{'realtime_replay_event_end': 10, 'reward_total': 0.5}]
    assert _realtime_evidence(sub, {}, False, 10, True, steps) == {}
    assert steps == [{'reward_total': 0.5}]
    assert _realtime_evidence(sub, {}, False, 10, False, steps, failed=True) == {}
    with pytest.raises(ValueError, match='recorder not available'):
        _realtime_evidence(sub, {}, False, 10, False, steps)
