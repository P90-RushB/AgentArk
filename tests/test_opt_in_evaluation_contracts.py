import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_ark.ark_env.context_manager import MessageContext
from agent_ark.ark_eval.fast_policy import realtime_replay_request
from agent_ark.ark_eval.run_api_agent import (
    JsonlWriter,
    _eval_case_model_resume_key,
    _eval_result_resume_key,
    _validate_codex_player_delta_contract,
    build_eval_cases,
    build_realtime_replay_writer,
    maybe_write_realtime_replay_record,
    preserve_realtime_result_on_save_failure,
    write_result_with_realtime_evidence,
)


def test_codex_feedback_requires_effective_incremental_messages():
    settings = {
        'enabled': True,
        'only_return_messages': True,
        'append_only': True,
        'return_mode': 'delta',
        'history_only_on_attempt_start': True,
    }
    runtime = {
        'provider': 'codex',
        'thread_mode': 'per_agent',
        'player_feedback': {'enabled': True},
    }

    def environment(cfg):
        return SimpleNamespace(rollout_ctx=SimpleNamespace(msg_ctx=MessageContext(cfg)))

    _validate_codex_player_delta_contract(environment(settings), runtime)
    for key, invalid in {
        'enabled': False,
        'only_return_messages': False,
        'append_only': False,
        'return_mode': 'full',
        'history_only_on_attempt_start': False,
    }.items():
        env = environment({**settings, key: invalid})
        with pytest.raises(ValueError, match=key):
            _validate_codex_player_delta_contract(env, runtime)

    # Normal evaluations keep their original message settings. The SimpleAgent
    # Codex transport is a different harness with its own contract.
    full = environment({**settings, 'return_mode': 'full'})
    _validate_codex_player_delta_contract(full, {**runtime, 'player_feedback': {'enabled': False}})
    _validate_codex_player_delta_contract(full, {**runtime, 'agent_type': 'simple'})


def test_record_realtime_replay_defaults_to_auto_and_can_be_overridden_per_case():
    with patch('agent_ark.ark_eval.run_api_agent._eval_env_uses_task_store', return_value=False):
        implicit = {'task_names': ['TaskA'], 'group_seeds': [3, 4]}
        assert all('record_realtime_replay' not in case for case in build_eval_cases({}, implicit))
        recorded = build_eval_cases({}, {**implicit, 'record_realtime_replay': True})
        assert all(case['record_realtime_replay'] is True for case in recorded)

        explicit = {'record_realtime_replay': True, 'cases': [
            {'task_name': 'TaskA', 'group_seed': 3},
            {'task_name': 'TaskA', 'group_seed': 4, 'record_realtime_replay': False},
        ]}
        first, second = build_eval_cases({}, explicit)
        assert first['record_realtime_replay'] is True
        assert second['record_realtime_replay'] is False
        disabled = build_eval_cases({}, {**implicit, 'record_realtime_replay': False})
        assert all(case['record_realtime_replay'] is False for case in disabled)
        with pytest.raises(ValueError, match='record_realtime_replay'):
            build_eval_cases({}, {**implicit, 'record_realtime_replay': 'true'})


def test_replay_capture_does_not_reuse_a_result_without_dispatch_evidence():
    case = {'task_name': 'TaskA', 'group_seed': 7, 'env_id': 0}
    result = {'requested_task_name': 'TaskA', 'requested_group_seed': 7, 'requested_env_id': 0,
              'model_name': 'model'}
    legacy = _eval_case_model_resume_key(case, 'model')
    captured = _eval_case_model_resume_key({**case, 'record_realtime_replay': True}, 'model')
    assert legacy == _eval_result_resume_key(result)
    assert captured != legacy
    assert captured == _eval_result_resume_key({
        **result, 'realtime_replay': {'version': 1, 'fast_policy_version': 0},
    })
    budgeted = {**case, 'record_realtime_replay': True, 'max_attempts': 2, 'start_attempt_index': 1}
    other_budget = {**budgeted, 'start_attempt_index': 2}
    key = _eval_case_model_resume_key(budgeted, 'model')
    assert key != captured
    assert key != _eval_case_model_resume_key(other_budget, 'model')
    assert key == _eval_result_resume_key({
        **result, 'realtime_replay': {'version': 1, 'fast_policy_version': 0},
        'realtime_replay_request': realtime_replay_request(budgeted),
        'max_attempts': 2, 'start_attempt_index': 1,
    })


def test_optional_action_record_has_separate_output_and_preserves_old_files(tmp_path):
    output = tmp_path / 'results.jsonl'
    output.write_text('kept\n', encoding='utf-8')
    actions = tmp_path / 'actions.jsonl'
    base = {'output_path': str(output), 'record_realtime_replay': True}
    assert build_realtime_replay_writer(base) is None
    with pytest.raises(ValueError, match='separate'):
        build_realtime_replay_writer({**base, 'realtime_replay_output_path': str(output)})
    with pytest.raises(ValueError, match='separate'):
        build_realtime_replay_writer({
            **base, 'realtime_replay_output_path': str(actions),
            'trajectory_save': {'enabled': True, 'output_path': ' ' + str(actions) + ' '},
        })
    with pytest.raises(ValueError, match='disabled'):
        build_realtime_replay_writer({**base, 'realtime_replay_output_path': str(output)},
                                     cases=[{'task_name': 'TaskA', 'record_realtime_replay': False}])
    history_file = tmp_path / 'history.jsonl'
    history_file.write_text('prefix\n', encoding='utf-8')
    with pytest.raises(ValueError, match='separate'):
        build_realtime_replay_writer({**base, 'realtime_replay_output_path': str(history_file)},
                                     cases=[{'record_realtime_replay': True,
                                             'trajectory_ref_resolved': {'path': str(history_file)}}])
    assert history_file.read_text(encoding='utf-8') == 'prefix\n'
    actions.write_text('previous\n', encoding='utf-8')
    writer = build_realtime_replay_writer({'output_path': str(output), 'realtime_replay_output_path': str(actions)})
    maybe_write_realtime_replay_record(writer, {'status': 'ok'})
    assert actions.read_text(encoding='utf-8') == 'previous\n'
    result = {'requested_task_name': 'TaskA', 'requested_group_seed': 7, 'requested_env_id': 0,
              'model_name': 'model', 'status': 'ok',
              'realtime_replay': {'version': 1, 'fast_policy_version': 0}}
    with patch('agent_ark.ark_env.realtime_replay.compact_realtime_record', return_value=result):
        maybe_write_realtime_replay_record(writer, {**result, 'model_trace_images': {'x': 'large'}})
        maybe_write_realtime_replay_record(writer, result, replace_existing_by_resume_key=True)
    assert [json.loads(line) for line in actions.read_text(encoding='utf-8').splitlines()] == [result]
    assert output.read_text(encoding='utf-8') == 'kept\n'


def test_independent_output_failure_preserves_other_result_and_schedule(tmp_path):
    output = JsonlWriter(str(tmp_path / 'results.jsonl'))
    replay = JsonlWriter(str(tmp_path / 'replay.jsonl'))
    result = {'status': 'ok', 'realtime_replay': {'version': 1}, 'steps': [{'action': 'move'}]}
    with patch('agent_ark.ark_eval.run_api_agent.maybe_write_realtime_replay_record',
               side_effect=OSError('sidecar disk error')):
        with pytest.raises(OSError, match='sidecar disk error'):
            write_result_with_realtime_evidence(output, replay, result)
    assert json.loads(output.path.read_text(encoding='utf-8')) == result
    assert not preserve_realtime_result_on_save_failure({'status': 'ok'}, OSError('trajectory error'))
    assert preserve_realtime_result_on_save_failure(result, OSError('trajectory error'))
    assert result['status'] == 'error'
    assert result['steps'] == [{'action': 'move'}]
