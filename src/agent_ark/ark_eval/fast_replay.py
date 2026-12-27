"""Evaluation-level boundaries for the realtime v2 transport recording."""

from copy import deepcopy
from math import isfinite
import time

from agent_ark.ark_env.realtime_replay_v2 import validate_replay_v2


def _fields(value, keys):
    return {key: value[key] for key in keys if key in value}


def _budgeted_turns(record, steps, profile):
    """Distinguish model decisions from settlement groups only for persistent control."""
    if 'background_model_turns_version' not in record:
        return len(steps)
    version = record['background_model_turns_version']
    program = profile.get('vision_program')
    if (type(version) is not int or version != 1 or not isinstance(program, dict)
            or not isinstance(program.get('background_controller'), dict)):
        raise ValueError('Realtime replay v2 has invalid persistent background turn metadata')
    count = record.get('model_turn_count')
    if type(count) is not int or count < 0 or (steps and count == 0):
        raise ValueError('Realtime replay v2 has an invalid background model turn count')
    audit = record.get('model_turns')
    if 'model_turns' in record and (not isinstance(audit, list) or len(audit) != count):
        raise ValueError('Realtime replay v2 background model turn audit does not match its count')
    return count


def fast_replay_cut_counts(record):
    """Validate the turn boundaries before a replay can start the Player."""
    events = validate_replay_v2(record['realtime_replay'])
    if record.get('loaded_history_attempt_count') or record['realtime_replay'].get('reset_history_snapshot'):
        raise ValueError('Realtime replay v2 does not support a loaded history prefix')
    if type(record.get('start_attempt_index')) is not int or record['start_attempt_index'] != 1:
        raise ValueError('Realtime replay v2 requires a rollout beginning at attempt 1')
    reset_info = record.get('reset_info')
    if (not isinstance(reset_info, dict) or not isinstance(reset_info.get('attempt'), dict)
            or not isinstance(reset_info.get('rollout'), dict) or not isinstance(reset_info.get('truncated'), dict)):
        raise ValueError('Realtime replay v2 is missing its initial reset outcome')
    budgets = (record.get('max_attempts'), record.get('max_steps_per_attempt'), record.get('rollout_step_budget'))
    if any(type(value) is not int or value < 1 for value in budgets):
        raise ValueError('Realtime replay v2 requires the recorded attempt and step budgets')
    steps = record.get('steps')
    if not isinstance(steps, list) or type(record.get('turns')) is not int or record['turns'] != len(steps):
        raise ValueError('Realtime replay v2 requires complete ordered turns')
    profile = record.get('fast_policy_eval')
    if not isinstance(profile, dict):
        raise ValueError('Realtime replay v2 requires the recorded fast policy evaluation profile')
    budgeted_turns = _budgeted_turns(record, steps, profile)
    partial_info = record.get('partial_rollout')
    if partial_info is not None and not isinstance(partial_info, dict):
        raise ValueError('Realtime replay v2 has invalid partial rollout evidence')
    partial = isinstance(partial_info, dict) and partial_info.get('complete') is False
    if not partial:
        budget = profile.get('effective_tool_turn_budget')
        if type(budget) is not int or budget < 1:
            raise ValueError('Realtime replay v2 requires the recorded tool turn budget')
        if (not steps or budgeted_turns > budget
                or (record.get('rollout_budget_exhausted') and budgeted_turns != budget)):
            raise ValueError('Realtime replay v2 has an invalid number of complete turns')

    cursor = 1  # The first event is the initial reset.
    cut_counts = []
    for turn, step in enumerate(steps):
        if not isinstance(step, dict) or type(step.get('turn_index')) is not int or step['turn_index'] != turn:
            raise ValueError('Realtime replay v2 has invalid turn ordering')
        end = step.get('realtime_replay_event_end')
        if type(end) is not int or not cursor < end <= len(events):
            raise ValueError(f'Realtime replay v2 turn {turn} has an invalid event boundary')
        actions = step.get('actions')
        if (not isinstance(actions, dict) or len(actions) != 1
                or any(not isinstance(action, dict) or 'action' not in action
                       or (action['action'] is not None and not isinstance(action['action'], str))
                       for action in actions.values())):
            raise ValueError(f'Realtime replay v2 turn {turn} is missing its original action selection')
        if not all(str(seat).isdigit() for seat in actions):
            raise ValueError(f'Realtime replay v2 turn {turn} has an invalid action seat')
        info = step.get('info')
        reward = step.get('reward_total')
        if (not isinstance(info, dict) or not isinstance(info.get('attempt'), dict)
                or not isinstance(info.get('rollout'), dict) or type(reward) not in (int, float)
                or not isfinite(reward)):
            raise ValueError(f'Realtime replay v2 turn {turn} is missing its outcome')

        deliveries = events[cursor:end]
        kinds = [event['kind'] for event in deliveries]
        reset = int(bool(info['attempt'].get('auto_reset')))
        if (kinds.count('reset') != reset
                or kinds[-1] != ('reset' if reset else 'cut')
                or (reset and (len(kinds) < 2 or kinds[-2] != 'cut'))):
            raise ValueError(f'Realtime replay v2 turn {turn} has an invalid reset or delivery boundary')
        controller = info.get('controller')
        if controller is not None and (not isinstance(controller, dict)
                                       or not isinstance(controller.get('steps'), list)):
            raise ValueError(f'Realtime replay v2 turn {turn} has invalid controller receipts')
        cuts = [event for event in deliveries if event['kind'] == 'cut']
        count = len(cuts)
        if count == 0 or count != (len(controller['steps']) if controller is not None else 1):
            raise ValueError(f'Realtime replay v2 turn {turn} has an invalid number of delivered observations')
        if any((cut.get('fast_policy', {}).get('vision_op') == 'run_controller') != (controller is not None)
               for cut in cuts):
            raise ValueError(f'Realtime replay v2 turn {turn} has an inconsistent controller delivery')
        if any(cut['state']['realtime']['terminal'] or cut['outcome']['done'].get('__all__')
               or cut['outcome']['truncated'].get('__all__') for cut in cuts[:-1]):
            raise ValueError(f'Realtime replay v2 turn {turn} continues after a terminal delivery')
        if turn + 1 < len(steps) and (info['rollout'].get('success') or info['rollout'].get('truncated')):
            raise ValueError(f'Realtime replay v2 turn {turn} continues after the rollout ended')
        cut_counts.append(count)
        cursor = end
    if cursor != len(events):
        raise ValueError('Realtime replay v2 contains unconfirmed events past the last turn')
    if not partial and not record.get('rollout_budget_exhausted'):
        rollout = steps[-1]['info']['rollout']
        if not (rollout.get('success') or rollout.get('truncated')):
            raise ValueError('Realtime replay v2 completed record has no terminal rollout outcome')
    return tuple(cut_counts)


def transport_outcome(info):
    """Keep observation boundaries and gameplay outcomes, without observation assets."""
    result = _fields(info, ('attempt', 'rollout', 'truncated', 'fast_policy', 'controller'))
    sub = info.get('sub_env', {})
    result['sub_env'] = _fields(sub, ('attempt_done', 'attempt_truncated'))
    for name in ('step', 'reset'):
        if isinstance(sub.get(name), dict):
            result['sub_env'][name] = _fields(sub[name], ('realtime', 'func_render_errors'))
    return result


def compact_fast_replay_record(record):
    """Copy the confirmed schedule and outcome data without model or image audits."""
    fast_replay_cut_counts(record)
    payload = _fields(record, (
        'status', 'case_id', 'job_id', 'model_name', 'model', 'provider', 'agent_type', 'evaluation_identity',
        'unity_id', 'requested_task_name', 'requested_group_seed', 'requested_env_id', 'actual_task_name',
        'actual_group_seed', 'actual_rollout_group_seed', 'actual_env_id', 'start_attempt_index',
        'max_attempts', 'max_steps_per_attempt', 'rollout_step_budget', 'turns', 'rollout_budget_exhausted',
        'realtime_replay', 'realtime_replay_request', 'fast_policy_eval', 'score_reward', 'total_reward',
        'attempt_rewards', 'rollout_success', 'rollout_truncated', 'rollout_terminal', 'rollout_complete',
        'done_all', 'truncated_all',
    ))
    if 'background_model_turns_version' in record:
        payload.update(_fields(record, ('background_model_turns_version', 'model_turn_count')))
    payload['reset_info'] = transport_outcome(record['reset_info'])
    if 'partial_rollout' in record:
        payload['partial_rollout'] = _fields(record['partial_rollout'], ('version', 'complete'))
    payload['steps'] = [
        {**_fields(step, (
            'turn_index', 'partial_step_version', 'realtime_replay_event_end', 'actions',
            'reward_total', 'reward_by_agent', 'done', 'logical_actions_delta',
        )), 'info': transport_outcome(step['info'])}
        for step in record['steps']
    ]
    return deepcopy(payload)


def _json_outcome(value, *, ignore_session_values=False):
    if isinstance(value, dict):
        return {
            str(key): _json_outcome(item, ignore_session_values=ignore_session_values)
            for key, item in value.items()
            if not ignore_session_values
            or key not in ('episode_epoch', 'expected_epoch', 'received_monotonic', 'delivered_monotonic')
        }
    if isinstance(value, (list, tuple)):
        return [_json_outcome(item, ignore_session_values=ignore_session_values) for item in value]
    return value


def _stable_outcome(info):
    return _json_outcome(transport_outcome(info), ignore_session_values=True)


def replay_fast_rollout(env, record, case, *, partial):
    """Drive one v2 record through the ordinary ArkEnv settlement code."""
    from .run_api_agent import collect_step_messages, summarize_attempt_rewards

    counts = fast_replay_cut_counts(record)
    player = env.sub_env
    player.enable_realtime_replay_v2(record['realtime_replay'])
    started = time.monotonic()
    reset_history = {}
    if record['reset_info']['rollout'].get('history_snapshot_seeded'):
        # Preserve an empty per-seat snapshot without sampling a history bucket.
        reset_history = {int(key): [] for key in record['reset_info']['truncated'] if key != '__all__'}
    _, reset_info = env.reset(
        task_name=case['task_name'], group_seed=case['group_seed'], env_id=case.get('env_id'),
        history_snapshot=reset_history,
        max_attempts=case.get('max_attempts'), start_attempt_index=case.get('start_attempt_index'),
    )
    if (env.max_attempts != record['max_attempts']
            or env.max_steps_per_attempt != record['max_steps_per_attempt']
            or env.current_attempt_index != record['start_attempt_index']):
        raise ValueError('Realtime replay v2 effective attempt or step budget differs from the source')
    if player.realtime_replay_v2_checkpoint() != 1:
        raise RuntimeError('Realtime replay v2 did not reach the recorded initial reset')

    steps = []
    first_mismatch = None
    reset_match = _stable_outcome(reset_info) == _stable_outcome(record['reset_info'])
    if not reset_match:
        first_mismatch = {'turn_index': None, 'field': 'initial_reset'}
    for source, cut_count in zip(record['steps'], counts):
        next_obs, rewards, done, info = env.replay_realtime_v2_turn(source, cut_count)
        if player.realtime_replay_v2_checkpoint() != source['realtime_replay_event_end']:
            raise RuntimeError(f"Realtime replay v2 did not reach the end of turn {source['turn_index']}")
        step = {
            'turn_index': source['turn_index'],
            'realtime_replay_event_end': source['realtime_replay_event_end'],
            'actions': deepcopy(source['actions']),
            'reward_total': sum(float(reward) for reward in rewards.values()),
            'reward_by_agent': _json_outcome(rewards),
            'done': _json_outcome(done),
            'info': _json_outcome(info),
            'step_messages': collect_step_messages(next_obs),
        }
        if partial:
            step['partial_step_version'] = 1
        if 'logical_actions_delta' in source:
            receipt = info.get('controller') or info.get('fast_policy') or {}
            # Ordinary actions use Unity's observed progression, including the
            # completed attempt's last step when the wrapper auto-resets.
            if 'logical_actions_delta' in receipt:
                step['logical_actions_delta'] = receipt['logical_actions_delta']
            else:
                where = (steps[-1]['info'] if steps else reset_info)['sub_env']
                previous = (where.get('reset') or where.get('step') or {}).get('realtime', {})
                current = info['sub_env']['step']['realtime']
                step['logical_actions_delta'] = current['logical_actions'] - previous['logical_actions']
        if first_mismatch is None:
            for field in ('reward_total', 'reward_by_agent', 'done', 'logical_actions_delta'):
                if step.get(field) != source.get(field):
                    first_mismatch = {'turn_index': source['turn_index'], 'field': field}
                    break
            if first_mismatch is None and _stable_outcome(info) != _stable_outcome(source['info']):
                first_mismatch = {'turn_index': source['turn_index'], 'field': 'receipts_or_outcome'}
        steps.append(step)

    rollout = (steps[-1]['info'].get('rollout') if steps else reset_info.get('rollout')) or {}
    success = bool(rollout.get('success'))
    truncated = bool(rollout.get('truncated'))
    profile = record['fast_policy_eval']
    exhausted = (not partial and not (success or truncated)
                 and _budgeted_turns(record, steps, profile) == profile['effective_tool_turn_budget'])
    if not partial and not (success or truncated or exhausted):
        raise RuntimeError('Realtime replay v2 did not reach a terminal outcome or exhaust its tool budget')
    truncated = truncated or exhausted
    attempts = summarize_attempt_rewards(steps, reset_info)
    result = {
        'case_id': case['case_id'],
        'model_name': record.get('model_name'),
        'model': record.get('model'),
        'provider': 'replay',
        'requested_task_name': case['task_name'],
        'requested_group_seed': case['group_seed'],
        'requested_env_id': case.get('env_id'),
        'actual_task_name': rollout.get('task_name', case['task_name']),
        'actual_group_seed': rollout.get('group_seed', case['group_seed']),
        'actual_env_id': rollout.get('env_id', case.get('env_id')),
        'start_attempt_index': record['start_attempt_index'],
        'max_attempts': env.max_attempts,
        'max_steps_per_attempt': env.max_steps_per_attempt,
        'status': 'error' if partial else 'ok',
        'steps': steps,
        'turns': len(steps),
        'reset_info': reset_info,
        'duration_s': round(time.monotonic() - started, 4),
        'rollout_budget_exhausted': exhausted,
        'rollout_success': success,
        'rollout_truncated': truncated,
        'rollout_terminal': success or truncated,
        'done_all': success or truncated,
        'truncated_all': truncated,
        'score_reward': None if partial else attempts['last_attempt_reward'],
        'total_reward': sum(step['reward_total'] for step in steps),
        'attempt_count': attempts['attempt_count'],
        'attempt_rewards': attempts['attempts'],
        'final_attempt_success': attempts['final_attempt_success'],
        'ever_attempt_success': attempts['ever_attempt_success'],
    }
    if partial:
        result.update(rollout_complete=False, partial_rollout={'version': 1, 'complete': False},
                      error_type='PartialRolloutReplay',
                      error='Replay of an incomplete rollout; no complete evaluation score')
    if 'background_model_turns_version' in record:
        result.update(_fields(record, ('background_model_turns_version', 'model_turn_count')))
    return result, reset_match, first_mismatch
