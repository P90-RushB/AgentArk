import json
import os
import sys

import pytest

from agent_ark.agent.codex_agent import CodexAgent
from agent_ark.ark_eval.evaluation_identity import build_evaluation_identity, codex_action_metadata
from agent_ark.ark_eval import preflight


def _model(**overrides):
    return dict(agent_type='codex', provider='codex', name='probe', model='reference',
                codex_context_mode='lean', sandbox='read_only', **overrides)


def _workspace_model():
    model = _model()
    model.update(codex_context_mode='default', sandbox='workspace_write')
    return model


def _case(name='fixture', program=None, files=None):
    case = {'case_id': name, 'max_attempts': 1,
            'fast_policy_eval': {'vision_program': program} if program else {}}
    if files is not None:
        case['_vision_python_files'] = files
    return case


@pytest.fixture
def probes(monkeypatch):
    from agent_ark.ark_eval import preflight_codex, preflight_vision
    calls = []

    def codex(model, **kwargs):
        calls.append(('codex', kwargs))
        return {'status': 'passed'}

    def vision(case, **kwargs):
        calls.append(('vision', kwargs))
        return {'status': 'ok'}

    monkeypatch.setattr(preflight_codex, 'probe_codex', codex)
    monkeypatch.setattr(preflight_vision, 'probe_vision', vision)
    monkeypatch.setattr(preflight, '_package_provenance', lambda: {'test': True})
    return calls


def test_disabled_and_non_codex_are_skipped_without_probes(probes, tmp_path):
    case = _case(program={'mode': 'controller'})
    other = {'agent_type': 'simple', 'provider': 'codex'}
    assert preflight.run_preflight_jobs({}, [(case, _model())])['status'] == 'disabled'
    receipt = tmp_path / 'skipped.json'
    assert preflight.run_preflight_jobs({'preflight': True}, [(case, other)], receipt_path=receipt)['status'] == 'skipped'
    assert json.loads(receipt.read_text())['job_count'] == 0
    assert probes == []


def test_lean_and_fast_rule_only_have_no_shell_or_worker(probes):
    fast = {'case_id': 'fast', 'fast_policy_eval': {'version': 2}}
    result = preflight.run_preflight_jobs({'preflight': True}, [(fast, _model()), (_case(), _model())])
    assert result['status'] == 'passed'
    assert len(probes) == 1
    assert probes[0][1]['require_shell'] is False
    assert probes[0][1]['required_imports'] == ()


def test_controller_program_shell_and_worker_deduplicated(probes, tmp_path):
    program = {'mode': 'controller', 'python_executable': {'sha256': 'fingerprint'}}
    a = _case('one', program, {'python_executable': 'worker-python'})
    b = _case('two', program, {'python_executable': 'worker-python'})
    receipt = tmp_path / 'preflight.json'
    result = preflight.run_preflight_jobs({'preflight': {'required_imports': ['cv2']}},
                                         [(a, _workspace_model()), (b, _workspace_model())],
                                         receipt_path=receipt)
    assert result['job_count'] == 2
    assert [call[0] for call in probes] == ['codex', 'vision']
    assert probes[0][1]['expected_python'] == sys.executable
    assert probes[0][1]['required_imports'] == ('numpy', 'cv2')
    assert probes[1][1]['required_imports'] == ('numpy', 'cv2')
    assert json.loads(receipt.read_text())['real_model_requests'] == 0


def test_approved_base_executable_used_for_shell(probes):
    case = _case(program={'mode': 'trigger', 'python_environment': {}},
                 files={'base_executables': ['approved-python']})
    preflight.run_preflight_jobs({'preflight': True}, [(case, _workspace_model())])
    assert probes[0][1]['expected_python'] == 'approved-python'
    assert probes[0][1]['base_executables'] == ('approved-python',)


def test_feedback_normalization_and_cwd_are_not_hidden_by_cache(probes):
    case = _case(program={'mode': 'controller'})
    first = _workspace_model()
    second = dict(first, cwd='different', player_feedback={'enabled': 'false'})
    preflight.run_preflight_jobs({'preflight': True}, [(case, first), (case, second)])
    assert [call[0] for call in probes] == ['codex', 'vision', 'codex']
    with pytest.raises(preflight.PreflightError, match='player_feedback'):
        preflight.run_preflight_jobs({'preflight': True}, [(case, dict(first, player_feedback=True))])


def test_failed_probe_receipt_does_not_touch_outcome(monkeypatch, probes, tmp_path):
    from agent_ark.ark_eval import preflight_codex

    def broken(*args, **kwargs):
        raise RuntimeError('synthetic shell failure')

    monkeypatch.setattr(preflight_codex, 'probe_codex', broken)
    outcome = tmp_path / 'results.jsonl'
    outcome.write_text('preserve\n')
    with pytest.raises(preflight.PreflightError, match='synthetic shell failure'):
        preflight.run_preflight_jobs({'preflight': True, 'output_path': str(outcome)},
                                     [(_case(), _model())])
    assert outcome.read_text() == 'preserve\n'
    report = json.loads((tmp_path / 'results.jsonl.preflight.json').read_text())
    assert report['status'] == 'failed'
    assert report['checks'][0]['stage'] == 'codex'
    assert report['real_model_requests'] == 0


@pytest.mark.parametrize('bad', ['true', {'required_imports': ['cv2..x']}, {'timeout_s': 0}, {'enabled': 1}])
def test_bad_preflight_options(bad):
    with pytest.raises(ValueError):
        preflight.preflight_options({'preflight': bad})


def test_report_cannot_replace_record(probes, tmp_path):
    path = tmp_path / 'record.jsonl'
    with pytest.raises(ValueError, match='separate'):
        preflight.run_preflight_jobs({'preflight': True, 'output_path': str(path)}, [], receipt_path=path)
    assert not path.exists()


def test_report_cannot_replace_config_or_history_even_when_all_jobs_resumed(probes, tmp_path):
    source = tmp_path / 'input.jsonl'
    source.write_text('preserved\n')
    config = tmp_path / 'configuration.yaml'
    config.write_text('preserved\n')
    with pytest.raises(ValueError, match='separate'):
        preflight.run_preflight_jobs({'preflight': True}, [], receipt_path=source,
                                     cases=[{'trajectory_ref_resolved': {'path': str(source)}}])
    with pytest.raises(ValueError, match='separate'):
        preflight.run_preflight_jobs({'preflight': True}, [], receipt_path=config, config_path=config)
    with pytest.raises(ValueError, match='separate'):
        preflight.run_preflight_jobs({'preflight': True, 'trajectory_load': {'path': str(source)}},
                                     [], receipt_path=source)
    assert source.read_text() == config.read_text() == 'preserved\n'


def test_older_legacy_sdk_config_read_remains_optional():
    from types import SimpleNamespace

    def unsupported(*args, **kwargs):
        raise RuntimeError('unsupported')

    codex = SimpleNamespace(_client=SimpleNamespace(request=unsupported))
    cfg = {'mcp_servers': {'node_repl': {'enabled': False}}}
    CodexAgent._filter_native_mcp_overrides(codex, '.', cfg, strict=False)
    assert cfg['mcp_servers'] == {'node_repl': {'enabled': False}}
    with pytest.raises(RuntimeError):
        CodexAgent._filter_native_mcp_overrides(codex, '.', cfg)


def test_windows_backend_explicit_identity_and_config():
    model = _model()
    old_identity = build_evaluation_identity(model)
    assert 'codex_windows_sandbox' not in codex_action_metadata(model)
    model['codex_windows_sandbox'] = 'mxc'
    assert build_evaluation_identity(model) != old_identity
    assert codex_action_metadata(model)['codex_windows_sandbox'] == 'mxc'
    if os.name == 'nt':
        assert CodexAgent(windows_sandbox='mxc')._codex_config_overrides() == ('windows.sandbox="mxc"',)
    else:
        with pytest.raises(ValueError, match='Windows'):
            CodexAgent(windows_sandbox='mxc')
