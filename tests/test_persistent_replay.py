"""Persistent background decisions do not fabricate v2 transport deliveries."""

import json

import pytest

from agent_ark.ark_eval.fast_replay import compact_fast_replay_record, fast_replay_cut_counts
from agent_ark.ark_eval.run_replay import replay_record
from test_fast_replay_eval import _record, _stub_env


def _persistent_record(count=3, *, budget_exhausted=False, partial=False):
    record = _record(partial=partial or budget_exhausted, controller=True)
    record['fast_policy_eval']['vision_program'] = {'background_controller': {'max_actions': 10}}
    record.update(
        background_model_turns_version=1,
        model_turn_count=count,
        model_turns=[{'index': index, 'audit': 'MODEL_IMAGE_REFERENCE'} for index in range(count)],
    )
    if budget_exhausted:
        record.pop('partial_rollout')
        record.pop('rollout_complete')
        record['steps'][0].pop('partial_step_version')
        record.update(status='ok', rollout_budget_exhausted=True, rollout_truncated=True,
                      rollout_terminal=True, score_reward=1.0)
    return record


def test_persistent_compact_replay_exhausts_model_budget_not_transport_group_count():
    record = _persistent_record(count=5, budget_exhausted=True)
    wire = json.dumps(compact_fast_replay_record(record))
    assert 'MODEL_IMAGE_REFERENCE' not in wire
    compact = json.loads(wire)
    assert compact['turns'] == 1
    assert compact['model_turn_count'] == 5
    assert 'model_turns' not in compact
    assert fast_replay_cut_counts(compact) == (2,)

    env = _stub_env(compact)
    replay = replay_record(env=env, record=compact, replay_cfg={'realtime': True, 'require_match': True})
    assert replay['replay']['match']
    assert replay['rollout_budget_exhausted']
    assert replay['model_turn_count'] == 5
    assert replay['turns'] == 1
    env.replay_realtime_v2_turn.assert_called_once_with(compact['steps'][0], 2)


@pytest.mark.parametrize('partial', [False, True])
def test_persistent_background_replays_one_completed_group_even_with_passive_model_decisions(partial):
    record = _persistent_record(partial=partial)
    if partial:
        del record['fast_policy_eval']['effective_tool_turn_budget']
    env = _stub_env(record)
    replay = replay_record(env=env, record=record,
                           replay_cfg={'realtime': True, 'allow_partial': partial, 'require_match': True})
    assert replay['replay']['match']
    assert not replay['rollout_budget_exhausted']
    assert replay['model_turn_count'] == 3
    assert replay['turns'] == 1
    env.replay_realtime_v2_turn.assert_called_once_with(record['steps'][0], 2)


@pytest.mark.parametrize('invalid', [
    {'background_model_turns_version': True},
    {'background_model_turns_version': 2},
    {'model_turn_count': 0, 'model_turns': []},
    {'model_turn_count': 6, 'model_turns': [{}] * 6},
    {'model_turns': []},
    {'fast_policy_eval': {'effective_tool_turn_budget': 5}},
])
def test_persistent_replay_rejects_invalid_model_metadata_before_reset(invalid):
    record = _persistent_record()
    record.update(invalid)
    env = _stub_env(record)
    with pytest.raises(ValueError, match='Realtime replay v2'):
        replay_record(env=env, record=record, replay_cfg={'realtime': True})
    env.reset.assert_not_called()


def test_old_background_record_still_checks_the_budget_against_original_turns():
    record = _persistent_record(count=5, budget_exhausted=True)
    for field in ('background_model_turns_version', 'model_turn_count', 'model_turns'):
        record.pop(field)
    with pytest.raises(ValueError, match='number of complete turns'):
        fast_replay_cut_counts(record)
    record['fast_policy_eval']['effective_tool_turn_budget'] = 1
    assert fast_replay_cut_counts(record) == (2,)
