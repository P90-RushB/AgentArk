"""Capability-aware, model-free checks before a CodexAgent evaluation.

Run explicitly with ``python -m agent_ark.ark_eval.preflight --config ...`` or
enable ``eval.preflight`` in the serial/parallel evaluation runner. The report
is separate from evaluation identities and action/replay records.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Mapping

from .evaluation_identity import codex_action_metadata, resolved_agent_name


class PreflightError(RuntimeError):
    """Infrastructure is not ready for a scored evaluation."""


def preflight_options(eval_cfg: Mapping, *, explicit: bool = False) -> dict | None:
    value = eval_cfg.get('preflight', explicit)
    if value is False or value is None:
        return None
    if value is True:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError('eval.preflight must be a boolean or mapping')
    extra = set(value) - {'enabled', 'required_imports', 'timeout_s', 'report_path'}
    if extra:
        raise ValueError(f'Unknown eval.preflight options: {sorted(extra)}')
    enabled = value.get('enabled', True)
    if type(enabled) is not bool:
        raise ValueError('eval.preflight.enabled must be boolean')
    if not enabled:
        return None
    imports = value.get('required_imports', ['numpy'])
    if not isinstance(imports, (tuple, list)) or any(
        not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', name, re.ASCII)
        for name in imports
    ):
        raise ValueError('eval.preflight.required_imports must contain module names')
    timeout = value.get('timeout_s', 90)
    if type(timeout) not in (int, float) or not 1 <= timeout <= 600:
        raise ValueError('eval.preflight.timeout_s must be between 1 and 600 seconds')
    path = value.get('report_path')
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError('eval.preflight.report_path must be a nonempty path')
    return {'required_imports': tuple(dict.fromkeys(['numpy', *imports])),
            'timeout_s': timeout, 'report_path': path}


def _report_path(eval_cfg: Mapping, options: dict, override=None, *, cases=(), config_path=None) -> Path | None:
    output = eval_cfg.get('output_path')
    value = override or options.get('report_path') or (f'{output}.preflight.json' if output else None)
    if not value:
        return None
    destination = Path(str(value).strip()).resolve()
    protected = [config_path, eval_cfg.get('output_path'), eval_cfg.get('realtime_replay_output_path')]
    trajectory = eval_cfg.get('trajectory_save', {})
    if isinstance(trajectory, Mapping):
        protected.append(trajectory.get('output_path'))
    trajectory = eval_cfg.get('trajectory_load', {})
    if isinstance(trajectory, Mapping):
        protected.append(trajectory.get('path', trajectory.get('input_path')))
    for case in cases:
        for key in ('trajectory_ref_resolved', 'trajectory_ref'):
            ref = case.get(key)
            if isinstance(ref, Mapping):
                protected.append(ref.get('path'))
        protected.append(case.get('trajectory_path'))
    for value in protected:
        if value and (Path(value).resolve() == destination or Path(str(value).strip()).resolve() == destination):
            raise ValueError('Preflight report must be separate from config, result, replay and history files')
    return destination


def _write_report(path: Path | None, report: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.preflight-', delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _package_provenance() -> dict:
    package_root = Path(__file__).resolve().parents[1]
    files = sorted({*package_root.rglob('*.py'), *package_root.rglob('*.txt')})
    hashes = {path.relative_to(package_root).as_posix(): hashlib.sha256(
        path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for path in files}
    material = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
    packages = sorted({(dist.metadata['Name'], dist.version) for dist in importlib.metadata.distributions()
                       if dist.metadata['Name'] and dist.version})
    return {'platform': platform.system(), 'architecture': platform.machine(),
            'python': platform.python_version(), 'python_executable': sys.executable,
            'sdk_source_sha256': hashlib.sha256(material).hexdigest(),
            'packages': [{'name': name, 'version': version} for name, version in packages]}


def _program_for(case: Mapping) -> dict:
    policy = case.get('fast_policy_eval') or {}
    return policy.get('vision_program') or {}


def _python_bases(case: Mapping, program: Mapping) -> tuple:
    if 'python_environment' not in program:
        return ()
    return tuple(case['_vision_python_files']['base_executables'])


def _stable_key(value) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(',', ':'))


def run_preflight_jobs(eval_cfg: Mapping, jobs, *, receipt_path=None, explicit=False,
                       cases=None, config_path=None) -> dict:
    """Check resolved (case, model_cfg) pairs. Never read observations or score.

    Only actual CodexAgent jobs are probed. The shell and vision worker are
    exercised when the effective case has enabled a Python vision program.
    """
    options = preflight_options(eval_cfg, explicit=explicit)
    if options is None:
        return {'status': 'disabled', 'real_model_requests': 0}
    jobs = list(jobs)
    path = _report_path(eval_cfg, options, receipt_path, cases=cases if cases is not None else
                        [case for case, _ in jobs], config_path=config_path)
    resolved = [(case, model) for case, model in jobs if resolved_agent_name(model) == 'codex']
    report = {'schema_version': 1, 'status': 'passed' if resolved else 'skipped',
              'real_model_requests': 0, 'job_count': len(resolved), 'checks': []}
    if not resolved:
        _write_report(path, report)
        return report
    from .preflight_codex import probe_codex
    from .preflight_vision import probe_vision
    from .run_api_agent import _normalize_player_feedback_cfg

    report['environment'] = _package_provenance()
    cli_cache = {}
    vision_cache = {}
    for case, model in resolved:
        program = _program_for(case)
        metadata = codex_action_metadata(model)
        mode = metadata.get('codex_interaction_mode', 'single_step')
        cell = {'case_id': case.get('case_id'), 'model': model.get('name'),
                'action_transport': metadata.get('codex_action_transport', 'legacy'),
                'interaction_mode': mode, 'vision_program': program.get('mode') if program else None}
        report['checks'].append(cell)
        try:
            bases = _python_bases(case, program)
            shell_python = str(bases[0]) if bases else sys.executable
            require_shell = bool(program)
            feedback_enabled = _normalize_player_feedback_cfg(model.get('player_feedback'))['enabled']
            if require_shell and feedback_enabled:
                raise ValueError('Python vision programs cannot use Codex player_feedback')
            key = _stable_key((metadata, model.get('codex_bin'), model.get('sandbox', model.get('codex_sandbox')),
                               model.get('reasoning_effort', model.get('effort', 'medium')),
                               model.get('codex_context_mode'), model.get('thread_mode'),
                               model.get('codex_disabled_mcp_servers'), model.get('cwd'), feedback_enabled,
                               bases, require_shell))
            if key not in cli_cache:
                cli_cache[key] = probe_codex(
                    model, require_shell=require_shell,
                    required_imports=options['required_imports'] if require_shell else (),
                    expected_python=shell_python if require_shell else None,
                    windows_sandbox=model.get('codex_windows_sandbox'),
                    timeout_s=options['timeout_s'], base_executables=bases)
            cell['codex'] = cli_cache[key]
            if cell['codex'].get('status') not in ('passed', 'ok'):
                raise RuntimeError('Codex probe did not report success')
            if program:
                key = _stable_key((program, case.get('_vision_python_files'), case.get('max_attempts'),
                                   case['fast_policy_eval'].get('publication_budget_basis'),
                                   case['fast_policy_eval'].get('tool_turn_budget')))
                if key not in vision_cache:
                    vision_cache[key] = probe_vision(case, required_imports=options['required_imports'])
                cell['vision'] = vision_cache[key]
                if cell['vision'].get('status') not in ('passed', 'ok'):
                    raise RuntimeError('Vision probe did not report success')
            cell['status'] = 'passed'
        except Exception as exc:
            report['status'] = cell['status'] = 'failed'
            cell['error_type'] = type(exc).__name__
            cell['stage'] = getattr(exc, 'stage', 'vision' if 'codex' in cell else 'codex')
            # The probe's structured failures contain only locally generated,
            # safe diagnostics; avoid dumping model configs or process env.
            cell['error'] = str(exc)[:1000]
            if isinstance(getattr(exc, 'details', None), dict):
                cell['details'] = exc.details
            _write_report(path, report)
            raise PreflightError(f'Codex preflight failed ({cell["stage"]}): {cell["error"]}') from exc
    _write_report(path, report)
    return report


def run_preflight_config(cfg_or_path, *, receipt_path=None) -> dict:
    """Plan and probe a config without constructing Unity or contacting models."""
    from .run_api_agent import (_coerce_bool, apply_trajectory_load_to_cases, build_eval_cases, load_eval_config,
                                resolve_eval_model_contexts, validate_command_workspaces,
                                validate_player_feedback_eval_contract)

    cfg = load_eval_config(str(cfg_or_path)) if not isinstance(cfg_or_path, Mapping) else cfg_or_path
    env_cfg, eval_cfg = cfg['env_cfg'], cfg['eval']
    model_cfgs = list(cfg.get('models') or [])
    validate_player_feedback_eval_contract(model_cfgs, eval_cfg, cfg.get('hooks') or {})
    cases = apply_trajectory_load_to_cases(build_eval_cases(env_cfg, eval_cfg), eval_cfg)
    models = resolve_eval_model_contexts(model_cfgs, cases)
    validate_command_workspaces(cases, models)
    human = (cfg.get('hooks') or {}).get('human_interaction') or {}
    if isinstance(human, Mapping) and _coerce_bool(human.get('enabled', False), default=False):
        models = []
    return run_preflight_jobs(eval_cfg, ((case, model) for case in cases for model in models),
                              receipt_path=receipt_path, explicit=True, cases=cases,
                              config_path=None if isinstance(cfg_or_path, Mapping) else cfg_or_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--report')
    args = parser.parse_args()
    try:
        result = run_preflight_config(args.config, receipt_path=args.report)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'Preflight failed: {exc}\n')
    print(f'Preflight {result["status"]}. Real model requests: {result["real_model_requests"]}.')


if __name__ == '__main__':
    main()
