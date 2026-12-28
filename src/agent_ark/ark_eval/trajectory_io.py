from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

from agent_ark.utils.image_utils import env_arr_to_pil_image, pil_image_to_base64
from .evaluation_identity import CODEX_ACTION_METADATA_KEYS
from .model_trace import referenced_image_assets


TRAJECTORY_FORMAT_VERSION = 1
_IMAGE_MARKER = 'agentark.pil_image_png_base64.v1'
_BYTES_MARKER = 'agentark.bytes_base64.v1'
_IMAGE_OMITTED_MARKER = 'agentark.image_omitted.v1'


def _is_pil_image(value: Any) -> bool:
    return Image is not None and isinstance(value, Image.Image)


def _is_numpy_array(value: Any) -> bool:
    return np is not None and isinstance(value, np.ndarray)


def _encode_image(value: Any, *, source_type: str) -> Dict[str, Any]:
    if _is_pil_image(value):
        img = value
    else:
        img = env_arr_to_pil_image(value)
    return {
        '__agentark_type__': _IMAGE_MARKER,
        'mime_type': 'image/png',
        'source_type': source_type,
        'mode': getattr(img, 'mode', None),
        'size': list(getattr(img, 'size', []) or []),
        'data': pil_image_to_base64(img),
    }


def _encode_omitted_image(value: Any, *, source_type: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        '__agentark_type__': _IMAGE_OMITTED_MARKER,
        'source_type': source_type,
    }
    size = getattr(value, 'size', None)
    if size is not None:
        try:
            out['size'] = list(size)
        except Exception:
            out['size'] = str(size)
    shape = getattr(value, 'shape', None)
    if shape is not None:
        try:
            out['shape'] = list(shape)
        except Exception:
            out['shape'] = str(shape)
    return out


def encode_trajectory_value(value: Any, *, include_images: bool = True) -> Any:
    if _is_pil_image(value):
        return _encode_image(value, source_type='pil') if include_images else _encode_omitted_image(value, source_type='pil')

    if _is_numpy_array(value):
        if include_images:
            try:
                return _encode_image(value, source_type='ndarray')
            except Exception:
                pass
        return _encode_omitted_image(value, source_type='ndarray')

    if np is not None and isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {str(key): encode_trajectory_value(item, include_images=include_images) for key, item in value.items()}
    if isinstance(value, list):
        return [encode_trajectory_value(item, include_images=include_images) for item in value]
    if isinstance(value, tuple):
        return [encode_trajectory_value(item, include_images=include_images) for item in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {
            '__agentark_type__': _BYTES_MARKER,
            'data': base64.b64encode(bytes(value)).decode('utf-8'),
        }

    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _decode_image(payload: Dict[str, Any]) -> Any:
    data = payload.get('data', '')
    if Image is None or not isinstance(data, str):
        return data
    raw = base64.b64decode(data)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img


def decode_trajectory_value(value: Any) -> Any:
    if isinstance(value, dict):
        marker = value.get('__agentark_type__')
        if marker == _IMAGE_MARKER:
            return _decode_image(value)
        if marker == _BYTES_MARKER:
            data = value.get('data', '')
            return base64.b64decode(data) if isinstance(data, str) else b''
        if marker == _IMAGE_OMITTED_MARKER:
            return None
        return {key: decode_trajectory_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_trajectory_value(item) for item in value]
    return value


def normalize_history_snapshot(history_snapshot: Optional[Dict[Any, Any]]) -> Dict[int, list]:
    if not isinstance(history_snapshot, dict):
        return {}
    out: Dict[int, list] = {}
    for raw_unity_id, attempts in history_snapshot.items():
        try:
            unity_id = int(raw_unity_id)
        except Exception:
            continue
        out[unity_id] = deepcopy(attempts) if isinstance(attempts, list) else []
    return out


def encode_history_snapshot(history_snapshot: Optional[Dict[Any, Any]], *, include_images: bool = True) -> Dict[str, Any]:
    return encode_trajectory_value(normalize_history_snapshot(history_snapshot), include_images=include_images)


def decode_history_snapshot(history_snapshot: Optional[Dict[Any, Any]]) -> Dict[int, list]:
    return normalize_history_snapshot(decode_trajectory_value(history_snapshot or {}))


def slice_history_snapshot(history_snapshot: Optional[Dict[Any, Any]], prefix_attempts: Optional[int]) -> Dict[int, list]:
    snapshot = normalize_history_snapshot(history_snapshot)
    if prefix_attempts is None:
        return snapshot
    limit = max(0, int(prefix_attempts))
    return {unity_id: deepcopy(attempts[:limit]) for unity_id, attempts in snapshot.items()}


def count_history_prefix_attempts(history_snapshot: Optional[Dict[Any, Any]]) -> int:
    snapshot = normalize_history_snapshot(history_snapshot)
    if not snapshot:
        return 0
    return max((len(attempts) for attempts in snapshot.values() if isinstance(attempts, list)), default=0)


def _stable_record_hash(parts: Iterable[Any]) -> str:
    material = json.dumps(encode_trajectory_value(list(parts), include_images=False), ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(material.encode('utf-8')).hexdigest()[:12]


def _program_receipts(info: dict, *, trim_reset: bool) -> dict:
    receipts = {key: deepcopy(info[key]) for key in ('controller', 'capture_frames', 'publish_policy')
                if key in info}
    if trim_reset:
        for item in receipts.get('controller', {}).get('steps', []):
            attempt = item.get('attempt', {})
            for key in ('next_index', 'next_group_seed', 'next_attempt_group_seed'):
                attempt.pop(key, None)
    return receipts


def _prefix_agent_trace_steps(steps: list, attempt_count: int) -> list:
    selected = []
    for source in steps:
        info = source.get('info') if isinstance(source, dict) else None
        attempt = info.get('attempt') if isinstance(info, dict) else None
        index = attempt.get('index') if isinstance(attempt, dict) else None
        if type(index) is not int or not 1 <= index <= attempt_count:
            continue
        step = deepcopy(source)
        if index == attempt_count and attempt.get('auto_reset'):
            # ArkEnv reports the completed attempt's index, but step_messages
            # and reset/rollout metadata already describe the next attempt.
            # Keep only pre-action audit and the completed action's outcome;
            # its terminal observation remains in history_snapshot.
            fields = ('turn_index', 'action_preview', 'assistant_preview',
                      'reward_total', 'reward_by_agent', 'done', 'request_messages',
                      'raw_request_by_agent', 'raw_response_by_agent', 'fast_policy_selection',
                      'logical_actions_delta', 'published_program')
            step = {key: step[key] for key in fields if key in step}
            step['info'] = {'attempt': {key: deepcopy(attempt[key]) for key in (
                'index', 'group_seed', 'attempt_group_seed', 'max_attempts',
                'max_steps_per_attempt', 'done', 'success') if key in attempt}}
            if 'fast_policy' in info:
                step['info']['fast_policy'] = deepcopy(info['fast_policy'])
            step['info'].update(_program_receipts(info, trim_reset=True))
        selected.append(step)
    return selected


def build_eval_trajectory_record(
    *,
    result: Dict[str, Any],
    case: Dict[str, Any],
    model_runtime: Dict[str, Any],
    history_snapshot: Dict[int, list],
    prefix_attempts: Optional[int],
    include_images: bool = True,
    include_agent_trace: bool = True,
    terminal_transition_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    prefix_snapshot = slice_history_snapshot(history_snapshot, prefix_attempts)
    prefix_attempt_count = count_history_prefix_attempts(prefix_snapshot)
    source_case_id = str(result.get('case_id', case.get('case_id', 'case')))
    model_name = str(result.get('model_name', model_runtime.get('name', 'model')))
    trajectory_id = 'traj-' + _stable_record_hash([
        source_case_id,
        model_name,
        result.get('requested_task_name', case.get('task_name')),
        result.get('requested_group_seed', case.get('group_seed')),
        result.get('requested_env_id', case.get('env_id')),
        result.get('attempt_group_seed_history'),
        prefix_attempt_count,
        time.time_ns(),
    ])

    record = {
        'format': 'agentark_trajectory',
        'version': TRAJECTORY_FORMAT_VERSION,
        'trajectory_id': trajectory_id,
        'created_at_unix_s': round(time.time(), 6),
        'source': {
            'kind': 'ark_eval',
            'case_id': source_case_id,
            'model_name': model_name,
            'model': result.get('model', model_runtime.get('model')),
            'provider': result.get('provider', model_runtime.get('provider')),
            **({'agent_type': result.get('agent_type', model_runtime.get('agent_type'))}
               if result.get('agent_type', model_runtime.get('agent_type')) is not None else {}),
            **({'evaluation_identity': deepcopy(result['evaluation_identity'])}
               if isinstance(result.get('evaluation_identity'), dict) else {}),
            **{key: result.get(key, model_runtime.get(key))
               for key in CODEX_ACTION_METADATA_KEYS if key in result or key in model_runtime},
        },
        'task': {
            'task_name': result.get('actual_task_name', result.get('requested_task_name', case.get('task_name'))),
            'requested_task_name': result.get('requested_task_name', case.get('task_name')),
            'group_seed': result.get('actual_rollout_group_seed', result.get('requested_group_seed', case.get('group_seed'))),
            'requested_group_seed': result.get('requested_group_seed', case.get('group_seed')),
            'env_id': result.get('actual_env_id', result.get('requested_env_id', case.get('env_id'))),
            'requested_env_id': result.get('requested_env_id', case.get('env_id')),
        },
        'rollout': {
            'max_attempts': result.get('max_attempts'),
            'max_steps_per_attempt': result.get('max_steps_per_attempt'),
            'rollout_step_budget': result.get('rollout_step_budget'),
            'attempt_group_seed_history': result.get('attempt_group_seed_history', []),
            'score_reward': result.get('score_reward'),
            'last_attempt_reward': result.get('last_attempt_reward'),
            'best_attempt_reward': result.get('best_attempt_reward'),
            'rollout_success': result.get('rollout_success'),
            'ever_attempt_success': result.get('ever_attempt_success'),
            'rollout_truncated': result.get('rollout_truncated'),
            'attempt_rewards': result.get('attempt_rewards', []),
        },
        'prefix': {
            'requested_attempts': prefix_attempts,
            'attempt_count': prefix_attempt_count,
            'target_attempt_index': prefix_attempt_count + 1,
            'include_images': bool(include_images),
        },
        'history_snapshot': encode_history_snapshot(prefix_snapshot, include_images=include_images),
    }
    if isinstance(result.get('fast_policy_eval'), dict):
        record['fast_policy_eval'] = deepcopy(result['fast_policy_eval'])
        delegations = []
        for step in result.get('steps', []):
            selection = step.get('fast_policy_selection')
            if not isinstance(selection, dict):
                continue
            info = step.get('info', {})
            attempt = info.get('attempt', {}).get('index')
            if prefix_attempts is not None and (type(attempt) is not int or not 1 <= attempt <= prefix_attempt_count):
                continue
            delegations.append(deepcopy({
                'turn_index': step['turn_index'], 'attempt': attempt, 'selection': selection,
                'receipt': info.get('fast_policy'),
                **_program_receipts(info, trim_reset=prefix_attempts is not None and attempt == prefix_attempt_count),
                **({'published_program': step['published_program']} if 'published_program' in step else {}),
            }))
        record['fast_policy_delegations'] = delegations
    # Audit only: never merge this into history_snapshot or a resumed prompt.
    # Old v1 readers ignore the optional field. Prefix exports must not carry
    # decisions from later attempts, even as out-of-band audit information.
    if include_agent_trace and isinstance(result.get('steps'), list):
        steps = (_prefix_agent_trace_steps(result['steps'], prefix_attempt_count)
                 if prefix_attempts is not None else deepcopy(result['steps']))
        # Terminal SDK tool delivery is separate from environment decisions.
        # Keep it only in full exports so it cannot leak later-attempt evidence
        # into a deliberately truncated trajectory prefix.
        terminal_trace = (deepcopy(result.get('codex_continuous_terminal_trace'))
                          if prefix_attempts is None else None)
        record['agent_trace'] = {
            'version': 1,
            'steps': steps,
            **({'codex_continuous_terminal_trace': terminal_trace} if terminal_trace else {}),
            'model_trace_images': (referenced_image_assets([steps, terminal_trace], result.get('model_trace_images', {}) or {})
                                   if include_images else {}),
        }
    if include_images and terminal_transition_records:
        transitions = [transition for transition in terminal_transition_records
                       if prefix_attempts is None or 1 <= transition['attempt'] <= prefix_attempt_count]
        if transitions:
            record['terminal_transition_records'] = deepcopy(transitions)
    return record


class TrajectoryJsonlWriter:
    def __init__(self, path: str, *, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not append:
            self.path.unlink()
        self._lock = threading.Lock()

    def write(self, record: Dict[str, Any]) -> None:
        with self._lock:
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(encode_trajectory_value(record, include_images=True), ensure_ascii=False) + '\n')


def load_trajectory_records(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Trajectory file not found: {path}')
    with p.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                records.append(decode_trajectory_value(json.loads(text)))
            except Exception as exc:
                raise ValueError(f'Failed to parse trajectory JSONL {path}:{line_no}: {exc}') from exc
    return records


def select_trajectory_record(
    records: List[Dict[str, Any]],
    *,
    trajectory_id: Optional[str] = None,
    case_id: Optional[str] = None,
    model_name: Optional[str] = None,
    index: Optional[int] = None,
) -> Dict[str, Any]:
    if not records:
        raise ValueError('Trajectory file has no records')
    if index is not None:
        idx = int(index)
        try:
            return records[idx]
        except IndexError as exc:
            raise IndexError(f'Trajectory record index out of range: {idx}') from exc

    candidates = list(records)
    if trajectory_id:
        candidates = [record for record in candidates if str(record.get('trajectory_id', '')) == str(trajectory_id)]
    if case_id:
        candidates = [
            record for record in candidates
            if str((record.get('source') or {}).get('case_id', '')) == str(case_id)
        ]
    if model_name:
        candidates = [
            record for record in candidates
            if str((record.get('source') or {}).get('model_name', '')) == str(model_name)
        ]

    if not candidates:
        raise ValueError(
            'No trajectory record matched '
            f'trajectory_id={trajectory_id!r} case_id={case_id!r} model_name={model_name!r}'
        )
    if len(candidates) > 1 and trajectory_id is None and index is None:
        return candidates[-1]
    return candidates[0]


def load_trajectory_record(
    path: str,
    *,
    trajectory_id: Optional[str] = None,
    case_id: Optional[str] = None,
    model_name: Optional[str] = None,
    index: Optional[int] = None,
) -> Dict[str, Any]:
    return select_trajectory_record(
        load_trajectory_records(path),
        trajectory_id=trajectory_id,
        case_id=case_id,
        model_name=model_name,
        index=index,
    )


def history_snapshot_from_record(record: Dict[str, Any], *, prefix_attempts: Optional[int] = None) -> Dict[int, list]:
    snapshot = decode_history_snapshot(record.get('history_snapshot', {}))
    if prefix_attempts is None:
        return snapshot
    return slice_history_snapshot(snapshot, prefix_attempts)


def target_attempt_index_from_record(record: Dict[str, Any], history_snapshot: Dict[int, list]) -> int:
    prefix = record.get('prefix', {}) if isinstance(record.get('prefix', {}), dict) else {}
    target = prefix.get('target_attempt_index', None)
    if target is not None:
        try:
            return max(1, int(target))
        except Exception:
            pass
    return count_history_prefix_attempts(history_snapshot) + 1
