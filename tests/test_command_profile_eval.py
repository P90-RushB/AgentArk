"""Offline serial and parallel command profiles and vision policy interpreters."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from agent_ark.agent.simple_agent.types import ModelCompletion, ToolCall
from agent_ark.ark_env.fast_policy_rules import FastPolicyError, FastPolicyRgbFrame
from agent_ark.ark_env.vision_program import VisionWorkspace
from agent_ark.ark_eval import run_api_agent as serial
from agent_ark.ark_eval import run_parallel_api_eval as parallel
from agent_ark.ark_eval.fast_policy import build_application_choices, eval_task_resume_name, vision_workspace
from test_application_choices import COMMAND, EVALUATION, MANIFEST, OVERRIDES, ProgramEnv, options
from test_vision_program_runtime import _PYTHON, _create_env, _install_numpy


CASE = dict(case_id='case', task_name='Game', group_seed=1)


def planner(name='planner', **profile):
    return dict(name=name, agent_type='simple', provider='codex',
                simple_agent={'tools': {'command': dict(COMMAND, profile=profile)}})


def program_case(executable, **extra):
    program = dict(EVALUATION['vision_program'], python_executable=executable, **extra)
    return dict(CASE, **options(dict(EVALUATION, vision_program=program)))


@pytest.mark.parametrize('runner', ['serial', 'parallel'])
def test_fixed_workspace_rejected_before_batch_resume(tmp_path, monkeypatch, runner):
    output = tmp_path / 'results.jsonl'
    output.write_text('preserve')
    cfg = {'env_cfg': {}, 'models': [planner(workspace=str(tmp_path))],
           'eval': {'cases': [CASE, dict(CASE, group_seed=2)], 'output_path': str(output),
                    'skip_existing_results': True, 'max_parallel_envs': 1}}
    monkeypatch.setattr(serial, '_eval_env_uses_task_store', lambda env: False)
    monkeypatch.setattr(serial, 'load_eval_config', lambda path: cfg)
    monkeypatch.setattr(serial, 'ensure_runtime_pool_range', lambda *args, **kwargs: None)
    monkeypatch.setattr(serial, 'resolve_runtime_sandbox_cfg', lambda env: env)
    with pytest.raises(ValueError, match='single case'):
        if runner == 'serial':
            serial.main(SimpleNamespace(config='test.yaml'))
        else:
            parallel.run_parallel_evaluation(cfg)
    assert output.read_text() == 'preserve'


def test_workspace_isolation_across_models_and_case_modes(tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    nested = first / 'nested'
    nested.mkdir(parents=True)
    second.mkdir()
    monkeypatch.setenv('TEST_COMMAND_ROOT', str(first))
    fixed = planner(workspace='${TEST_COMMAND_ROOT}')
    for sibling in (planner(workspace=str(first)), planner(workspace=str(nested)),
                    planner(workspace_parent=str(nested))):
        with pytest.raises(ValueError, match='disjoint'):
            parallel.build_parallel_eval_jobs([CASE], [sibling, fixed])
    with pytest.raises(ValueError, match='vision_program'):
        parallel.build_parallel_eval_jobs([dict(CASE, **options())], [fixed])

    separate = planner('second', workspace=str(second))
    assert len(parallel.build_parallel_eval_jobs([CASE], [fixed, separate])) == 2
    private = [planner(name, workspace_parent=str(tmp_path)) for name in ('a', 'b')]
    assert len(parallel.build_parallel_eval_jobs([CASE, dict(CASE, group_seed=2)], private)) == 4
    online = planner(allow_network=True, package_policy='online')
    offline = dict(CASE, fast_policy_eval={'vision_program': {'python_environment': {'version': 1}}})
    with pytest.raises(ValueError, match='offline'):
        parallel.build_parallel_eval_jobs([offline], [online])
    assert not serial.validate_command_workspaces([CASE, CASE], [dict(fixed, agent_type='api')])


def test_parallel_profile_drift_preserves_planned_error_and_resume_key(tmp_path, monkeypatch):
    root = tmp_path / 'private'
    root.mkdir()
    monkeypatch.setenv('TEST_ROOT', str(root))
    job, = parallel.build_parallel_eval_jobs([CASE], [planner(workspace='${TEST_ROOT}')])
    key = parallel._parallel_job_resume_key(job)
    run = parallel.make_parallel_job_runner(env_cfg={}, eval_cfg={}, hooks_cfg={}, hook_manager=None)
    monkeypatch.setattr(parallel, 'ArkEnv', lambda *_: pytest.fail('Stale job started an environment'))
    monkeypatch.setenv('TEST_ROOT', str(tmp_path))
    changed = run(job, 0, 0)
    assert 'changed' in changed['error']
    monkeypatch.setenv('TEST_ROOT', str(root))
    root.rmdir()
    missing = run(job, 0, 0)
    fallback = parallel._fallback_error_result(job, RuntimeError('test'), worker_index=0, slot_index=0)
    for record in (changed, missing, fallback):
        assert record['status'] == 'error' and tmp_path.name not in str(record)
        assert parallel._parallel_result_resume_key(record) == key
    output = tmp_path / 'results.jsonl'
    output.write_text(json.dumps(dict(changed, status='ok')) + '\n')
    assert parallel.filter_existing_parallel_jobs([job], str(output))[0] == []
    assert '_planned_model' not in parallel.build_parallel_eval_jobs([CASE], [{'model': 'legacy'}])[0]


def test_selected_python_runs_in_private_case_and_keeps_paths_out_of_results(tmp_path, monkeypatch):
    executable = sys.executable
    monkeypatch.setenv('TEST_POLICY_PYTHON', executable)
    monkeypatch.setenv('TEST_PRIVATE_KEY', 'must-not-be-inherited')
    monkeypatch.setenv('TEST_PARENT', str(tmp_path))
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'missing-default-python'))
    cfg = {'env_cfg': {'env_config_overrides': OVERRIDES, 'runtime_sandbox': {'enabled': True}},
           'eval': dict(EVALUATION, cases=[CASE],
                        vision_program=dict(EVALUATION['vision_program'], python_executable='${TEST_POLICY_PYTHON}')),
           'models': [planner(workspace_parent='${TEST_PARENT}', python_executable='${TEST_POLICY_PYTHON}')]}
    path = tmp_path / 'profile.yaml'
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    loaded = serial.load_eval_config(str(path))
    monkeypatch.setattr(serial, '_eval_env_uses_task_store', lambda env: False)
    case, = serial.build_eval_cases(loaded['env_cfg'], loaded['eval'])
    job, = parallel.build_parallel_eval_jobs([case], loaded['models'])
    model, = serial.build_model_runtimes(loaded['models'])
    runtime = case['fast_policy_eval']['vision_program']['python_executable']
    assert runtime['sha256'] == hashlib.sha256(Path(executable).read_bytes()).hexdigest()
    assert runtime['numpy_version'] == np.__version__
    assert runtime['python_version'] == sys.version.split()[0]
    assert len(runtime['packages_sha256']) == 64
    assert eval_task_resume_name('Game', case) != eval_task_resume_name('Game', options())
    choices = build_application_choices(MANIFEST, case['fast_policy_eval']['vision_program'])
    publish = next(choice for choice in choices if choice.spec.name == 'publish_policy')
    assert 'python_executable' not in publish.spec.schema['properties']
    with pytest.raises(ValueError):
        publish.normalize(dict(entrypoint='run.py', python_executable=executable))

    roots = []

    class Env(ProgramEnv):
        def capture_frames(self, workspace, info, **kwargs):
            assert workspace.root.parent == tmp_path and workspace.python_executable == Path(executable)
            assert model['agent']._states[1].commands.root == workspace.root
            roots.append(workspace.root)
            (workspace.root / 'run.py').write_text("""import sys, os
assert sys.flags.isolated and sys.flags.no_site
assert 'TEST_PRIVATE_KEY' not in os.environ
def on_sample(rgb, sample, state):
    return 'finish' if rgb[0, 0, 0] == 65 else 'wait'
""")
            with workspace.worker(workspace.publish('run.py')) as worker:
                result = worker.evaluate(dict(seq=1, skipped=0, time_s=0),
                                         rgb=FastPolicyRgbFrame(1, 1, b'ABC'), timeout_s=.5)
                assert result == 'finish'
            return self.transition(4, 'done', 1)

    async def complete(request):
        args = dict(camera_id=0, max_frames=2, max_sim_ms=500)
        return ModelCompletion('Capture.', tool_calls=(ToolCall('a', 'capture_frames', json.dumps(args)),))

    model['agent']._backend.complete = complete
    try:
        for _ in range(2):
            result = serial.evaluate_case(Env(), model, case)
            assert not roots[-1].exists()
            assert result['status'] == 'ok'
        assert roots[0] != roots[1]
        error = serial.build_error_result(model, case, TimeoutError())
        expected = parallel._parallel_job_resume_key(job)
        for record in (result, error):
            assert executable not in str(record) and tmp_path.name not in str(record)
            assert serial._eval_result_resume_key(record) == expected
    finally:
        model['agent'].close()


def test_python_selection_is_explicit_and_rechecked(tmp_path):
    for invalid in (None, '', True, ['python'], 'python', str(tmp_path), str(tmp_path / 'missing')):
        with pytest.raises(ValueError):
            program_case(invalid)
    with pytest.raises(ValueError, match='either'):
        program_case(sys.executable, python_environment={})
    case = program_case(sys.executable)
    program = case['fast_policy_eval']['vision_program']
    with pytest.raises(ValueError, match='Missing'), vision_workspace(object(), program):
        pytest.fail('Missing executable should never reach the agent')
    for key in ('sha256', 'packages_sha256'):
        changed = deepcopy(program)
        changed['python_executable'][key] = '0' * 64
        with pytest.raises(ValueError, match='changed'), vision_workspace(
                object(), changed, python_files=case['_vision_python_files']):
            pytest.fail('A stale environment should never reach the agent')
        with VisionWorkspace(tmp_path, python_executable=sys.executable,
                             python_fingerprint=changed['python_executable']) as workspace:
            (tmp_path / 'run.py').write_text('raise RuntimeError("must not start")')
            with pytest.raises(FastPolicyError) as exc, workspace.worker(workspace.publish('run.py')):
                pytest.fail('A stale environment should never run the policy')
            assert exc.value.code == 'invalid_runtime'


def test_existing_venv_uses_own_packages_and_closes_worker(tmp_path):
    site = _create_env(tmp_path)
    _install_numpy(site)
    (site / 'only_here.py').write_text('VALUE = 17')
    (site / 'ignored.pth').write_text('import os; os.environ["UNEXPECTED"] = "1"\n')
    executable = str(tmp_path / _PYTHON)
    case = program_case(executable)
    runtime = case['fast_policy_eval']['vision_program']['python_executable']
    root = tmp_path / 'work'
    root.mkdir()
    with VisionWorkspace(root, python_executable=executable, python_fingerprint=runtime) as workspace:
        (root / 'run.py').write_text("""import os, only_here
assert only_here.VALUE == 17 and 'UNEXPECTED' not in os.environ
def on_sample(rgb, sample, state):
    return {'name':'Pid', 'arguments':{'pid':os.getpid()}}
""")
        program = workspace.publish('run.py')
        with workspace.worker(program) as worker:
            response = worker.evaluate(dict(seq=1, skipped=0, time_s=0),
                                       rgb=FastPolicyRgbFrame(1, 1, b'ABC'), timeout_s=.5)
            pid = response['arguments']['pid']
            if sys.platform == 'win32':
                import ctypes
                from ctypes.wintypes import HANDLE
                kernel = ctypes.WinDLL('kernel32', use_last_error=True)
                kernel.OpenProcess.restype = HANDLE
                handle = HANDLE(kernel.OpenProcess(0x00100000, False, pid))  # SYNCHRONIZE
                assert handle and pid != worker._process.pid
        if sys.platform == 'win32':
            try:
                assert kernel.WaitForSingleObject(handle, 2000) == 0
            finally:
                kernel.CloseHandle(handle)
        assert worker._process.wait(timeout=2) is not None and not workspace._workers
        metadata = site / 'only_here-1.0.dist-info'
        metadata.mkdir()
        (metadata / 'METADATA').write_text('Name: only-here\nVersion: 1.0\n')
        with pytest.raises(FastPolicyError) as exc, workspace.worker(program):
            pytest.fail('Package changes after publication must invalidate the policy')
        assert exc.value.code == 'invalid_runtime'
