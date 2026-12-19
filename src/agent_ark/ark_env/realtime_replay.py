"""Validate a realtime recording and extract only the worker's clock schedule."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Dispatch:
    decision: tuple[int, int]
    boundary: tuple[int, int]
    sent: bool


def _counter(value):
    return type(value) is int and value >= 0


def clock(meta):
    """The Unity fixed tick and transport sequence together identify a snapshot."""
    if not isinstance(meta, dict) or not all(_counter(meta.get(key)) for key in ('simulation_tick', 'observation_seq')):
        raise ValueError('Realtime replay requires integer simulation_tick and observation_seq')
    return meta['simulation_tick'], meta['observation_seq']


def validate_snapshot(meta):
    cut = clock(meta)
    if (type(meta.get('protocol_version')) is not int or meta['protocol_version'] != 1
            or not isinstance(meta.get('episode_epoch'), str) or not meta['episode_epoch']
            or not all(_counter(meta.get(key)) for key in (
                'last_command_seq', 'last_applied_command_seq', 'last_applied_command_tick'))
            or not isinstance(meta.get('command_status'), str) or type(meta.get('terminal')) is not bool
            or 'fast_policy' in meta):
        raise ValueError('Realtime replay requires a plain v1 snapshot with command sequence, status and applied tick')
    return cut


def supports_snapshot(meta, *, reset=False):
    """Older realtime Players can run live without all v1 replay counters."""
    try:
        validate_snapshot(meta)
    except ValueError:
        return False
    return not reset or not any(meta[key] for key in (
        'last_command_seq', 'last_applied_command_seq', 'last_applied_command_tick'))


def _metadata(info, key):
    sub = info.get('sub_env') if isinstance(info, dict) else None
    part = sub.get(key) if isinstance(sub, dict) else None
    if not isinstance(part, dict) or 'fast_policy' in part or 'fast_policy' in info:
        raise ValueError(f'Realtime replay requires plain sub_env.{key} evidence without fast policy')
    meta = part.get('realtime')
    validate_snapshot(meta)
    if key == 'reset' and (meta['last_command_seq'] or meta['last_applied_command_seq']
                            or meta['last_applied_command_tick']):
        raise ValueError('Realtime replay requires a fresh command sequence at reset')
    return meta


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def validate_realtime_record(record):
    """Reject incomplete schedules before sending any commands, even for partial replays."""
    header = record.get('realtime_replay')
    if not isinstance(header, dict) or type(header.get('version')) is not int or header['version'] != 1:
        raise ValueError('Realtime replay requires realtime_replay.version=1 and recorded dispatch boundaries')
    if (type(header.get('fast_policy_version')) is not int or header['fast_policy_version'] != 0
            or 'fast_policy_eval' in record):
        raise ValueError('Realtime replay v1 does not support fast policy')
    if record.get('loaded_history_attempt_count') or header.get('reset_history_snapshot'):
        raise ValueError('Realtime replay v1 does not support a loaded history prefix')
    steps = record.get('steps')
    if (not isinstance(steps, list) or not _counter(record.get('turns')) or record['turns'] != len(steps)
            or not _number(record.get('total_reward'))):
        raise ValueError('Realtime replay requires complete ordered steps, turns and total_reward')
    if 'partial_rollout' in record:
        partial = record['partial_rollout']
        if (not isinstance(partial, dict) or type(partial.get('version')) is not int or partial['version'] != 1
                or partial.get('complete') is not False or record.get('rollout_complete') is not False
                or record.get('status') != 'error'):
            raise ValueError('Inconsistent realtime partial rollout marker')
    elif (not steps or not _number(record.get('score_reward'))
          or any(type(record.get(key)) is not bool for key in ('rollout_success', 'rollout_truncated'))):
        raise ValueError('Realtime replay requires a complete outcome or explicit partial evidence')
    if (not all(_counter(record.get(key)) and record[key] > 0 for key in (
            'max_attempts', 'max_steps_per_attempt', 'start_attempt_index'))
            or record['start_attempt_index'] > record['max_attempts']
            or len(steps) > record['max_attempts'] * record['max_steps_per_attempt']):
        raise ValueError('Realtime replay requires a valid attempt and step budget')

    reset = record.get('reset_info')
    previous = _metadata(reset, 'reset')
    expected_attempt = record['start_attempt_index']
    budget = record['max_attempts'] * record['max_steps_per_attempt']
    if (not isinstance(reset.get('attempt'), dict) or reset['attempt'].get('index') != expected_attempt
            or not isinstance(reset.get('rollout'), dict)
            or reset['rollout'].get('current_attempt_index') != expected_attempt
            or reset['rollout'].get('max_rollout_steps') != budget
            or record.get('rollout_step_budget', budget) != budget
            or any(reset['attempt'].get(key) != record[key] for key in ('max_attempts', 'max_steps_per_attempt'))):
        raise ValueError('Realtime replay initial attempt or budget differs from reset_info')
    schedule = []
    for index, step in enumerate(steps):
        if (not isinstance(step, dict) or not _counter(step.get('turn_index')) or step['turn_index'] != index
                or 'fast_policy_selection' in step
                or ('partial_rollout' in record and step.get('partial_step_version') != 1)):
            raise ValueError(f'Realtime replay requires ordered ordinary actions at turn {index}')
        actions = step.get('actions')
        payload = next(iter(actions.values())) if isinstance(actions, dict) and len(actions) == 1 else None
        if (not isinstance(payload, dict) or 'action' not in payload or 'action_selection' in payload
                or (payload['action'] is not None and not isinstance(payload['action'], str))):
            raise ValueError(f'Realtime replay requires one exact submitted action at turn {index}')
        seat = next(iter(actions))
        if (not isinstance(seat, str) or not seat.isdecimal() or seat != str(record.get('unity_id', seat))
                or not _number(step.get('reward_total')) or not isinstance(step.get('reward_by_agent'), dict)
                or not all(_number(value) for value in step['reward_by_agent'].values())
                or not isinstance(step.get('done'), dict) or type(step['done'].get('__all__')) is not bool
                or type(step['done'].get(seat)) is not bool):
            raise ValueError(f'Realtime replay requires reward and done evidence at turn {index}')

        info = step.get('info')
        receipt = _metadata(info, 'step')
        dispatch = receipt.get('dispatch')
        if not isinstance(dispatch, dict) or type(dispatch.get('sent')) is not bool:
            raise ValueError(f'Missing realtime dispatch boundary at turn {index}')
        start = clock(previous)
        boundary = clock(dispatch)
        end = clock(receipt)
        if (previous['episode_epoch'] != receipt['episode_epoch']
                or any(not a <= b <= c for a, b, c in zip(start, boundary, end))
                or type(receipt.get('action_applied')) is not bool):
            raise ValueError(f'Inconsistent realtime episode, dispatch or receipt at turn {index}')
        if dispatch['sent']:
            seq = receipt.get('submitted_command_seq')
            if (not _counter(seq) or seq != previous['last_command_seq'] + 1
                    or not _counter(receipt.get('based_on_observation_seq'))
                    or receipt['based_on_observation_seq'] != previous['observation_seq']
                    or receipt['action_applied'] != (receipt['last_applied_command_seq'] == seq)
                    or (not receipt['terminal'] and receipt['last_command_seq'] != seq)
                    or previous['terminal'] or end[1] <= boundary[1]):
                raise ValueError(f'Inconsistent realtime submission at turn {index}')
        elif (boundary != end or not receipt['terminal'] or receipt['action_applied']
              or receipt.get('action_rejected') != 'terminal' or 'submitted_command_seq' in receipt
              or 'based_on_observation_seq' in receipt):
            raise ValueError(f'Invalid realtime terminal no-send at turn {index}')
        schedule.append(Dispatch(start, boundary, dispatch['sent']))

        attempt = info.get('attempt')
        auto_reset = receipt['terminal'] and expected_attempt < record['max_attempts']
        done = receipt['terminal'] and not auto_reset
        next_attempt = expected_attempt + 1 if auto_reset else expected_attempt
        rollout = info.get('rollout')
        if (not isinstance(attempt, dict) or attempt.get('index') != expected_attempt
                or attempt.get('done') is not receipt['terminal']
                or attempt.get('auto_reset') is not auto_reset or auto_reset != ('reset' in info['sub_env'])
                or step['done']['__all__'] is not done or step['done'][seat] is not done
                or not isinstance(rollout, dict) or rollout.get('current_attempt_index') != next_attempt
                or type(rollout.get('success')) is not bool or type(rollout.get('truncated')) is not bool
                or (rollout['success'] and rollout['truncated'])
                or (rollout['success'] or rollout['truncated']) != done):
            raise ValueError(f'Inconsistent realtime attempt boundary at turn {index}')
        previous = receipt
        if auto_reset:
            expected_attempt = next_attempt
            previous = _metadata(info, 'reset')
            if attempt.get('next_index') != expected_attempt or previous['episode_epoch'] == receipt['episode_epoch']:
                raise ValueError(f'Inconsistent realtime reset at turn {index}')
        elif receipt['terminal'] and index + 1 < len(steps):
            raise ValueError(f'Realtime episode continued after terminal at turn {index}')
    if 'partial_rollout' not in record:
        final = steps[-1]
        exhausted = not final['done']['__all__']
        if (record.get('rollout_budget_exhausted', False) is not exhausted
                or (exhausted and (len(steps) != budget or record.get('rollout_step_budget') != budget))
                or record['rollout_success'] != final['info']['rollout']['success']
                or record['rollout_truncated'] != (exhausted or final['info']['rollout']['truncated'])):
            raise ValueError('Complete realtime replay requires a terminal outcome or an exhausted rollout budget')
    return tuple(schedule)


def compact_realtime_record(record):
    """Build a standalone replay input without images, messages or inference traces."""
    validate_realtime_record(record)

    def fields(source, names):
        return {key: deepcopy(source[key]) for key in names if key in source}

    def info(source):
        result = fields(source, ('attempt', 'rollout', 'truncated'))
        sub = source['sub_env']
        result['sub_env'] = fields(sub, ('attempt_done', 'attempt_truncated'))
        for part in ('step', 'reset'):
            if part in sub:
                meta = sub[part]['realtime']
                result['sub_env'][part] = {'realtime': fields(meta, (
                    'protocol_version', 'episode_epoch', 'observation_seq', 'simulation_tick', 'simulation_time',
                    'logical_actions', 'last_command_seq', 'last_applied_command_seq', 'last_command_observation_seq',
                    'last_applied_command_tick', 'last_applied_command_time', 'command_status', 'terminal',
                    'terminal_reward', 'truncated', 'terminal_origin', 'unity_terminal', 'submitted_command_seq',
                    'based_on_observation_seq', 'action_applied', 'action_rejected', 'dispatch',
                ))}
        return result

    compact = fields(record, (
        'status', 'case_id', 'job_id', 'model_name', 'model', 'provider', 'agent_type', 'evaluation_identity',
        'unity_id', 'requested_task_name', 'requested_group_seed',
        'requested_env_id', 'actual_task_name', 'actual_group_seed', 'actual_rollout_group_seed', 'actual_env_id',
        'start_attempt_index', 'max_attempts', 'max_steps_per_attempt', 'realtime_replay', 'turns',
        'rollout_step_budget', 'rollout_budget_exhausted', 'realtime_replay_request',
        'score_reward', 'total_reward', 'rollout_success', 'rollout_truncated', 'rollout_complete',
    ))
    compact['reset_info'] = info(record['reset_info'])
    if 'partial_rollout' in record:
        compact['partial_rollout'] = fields(record['partial_rollout'], ('version', 'complete'))
    compact['steps'] = []
    for step in record['steps']:
        item = fields(step, ('turn_index', 'partial_step_version', 'reward_total', 'reward_by_agent', 'done'))
        item['info'] = info(step['info'])
        item['actions'] = {str(uid): {'action': payload['action']} for uid, payload in step['actions'].items()}
        compact['steps'].append(item)
    return compact
