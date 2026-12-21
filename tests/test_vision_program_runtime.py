"""Per-publication CPython venv selection. No package downloads or host installs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import venv

import numpy as np
import pytest

from agent_ark.ark_env.fast_policy_rules import FastPolicyError, FastPolicyRgbFrame
from agent_ark.ark_env.vision_program import (
    VisionRuntimeError, VisionWorkspace, validate_python_executable_path,
)


_BASE = Path(sys._base_executable)
_PYTHON = '.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python'


def _create_env(root):
    prefix = root / '.venv'
    venv.EnvBuilder(with_pip=False, symlinks=os.name != 'nt').create(prefix)
    return next(prefix.glob('Lib/site-packages' if os.name == 'nt' else 'lib/python*/site-packages'))


def _install_numpy(site):
    # Use a real native NumPy in a test-local environment without pip or system site access.
    package = Path(np.__file__).parent
    for folder in (package, package.with_name('numpy.libs'), *package.parent.glob('numpy-*.dist-info')):
        if folder.is_dir():
            shutil.copytree(folder, site / folder.name, ignore=shutil.ignore_patterns('tests', '__pycache__'))


def _publish(work):
    return work.publish('policy.py', python_executable=_PYTHON)


def _assert_stale(work, program):
    with pytest.raises(FastPolicyError) as error:
        with work.worker(program):
            pytest.fail('A changed environment reached the policy')
    assert error.value.code == 'invalid_runtime'
    assert not work._workers


def test_runtime_selection_is_opt_in_and_relative(tmp_path):
    (tmp_path / 'policy.py').write_text('def on_sample(*args): return "wait"')
    assert validate_python_executable_path('scratch/' + _PYTHON) == 'scratch/' + _PYTHON
    for value in ('', None, True, [], str(_BASE), '/' + _PYTHON, 'C:/' + _PYTHON,
                  '../' + _PYTHON, 'a/../' + _PYTHON, './' + _PYTHON, 'a//' + _PYTHON,
                  _PYTHON.replace('/', '\\'), 'nul/' + _PYTHON, _PYTHON + ':ads', 'launcher.exe'):
        with pytest.raises(VisionRuntimeError):
            validate_python_executable_path(value)
    with VisionWorkspace(tmp_path) as work:
        with pytest.raises(VisionRuntimeError, match='disabled'):
            _publish(work)
    with VisionWorkspace(tmp_path, base_executables=[_BASE]) as work:
        with pytest.raises(VisionRuntimeError, match='intact'):
            _publish(work)
    for unapproved in ('python', tmp_path / 'missing'):
        with pytest.raises(ValueError):
            VisionWorkspace(tmp_path, base_executables=[unapproved])


def test_publication_rejects_changed_or_unapproved_venv(tmp_path):
    site = _create_env(tmp_path)
    (tmp_path / 'policy.py').write_text('raise RuntimeError("never import while probing")')
    config = tmp_path / '.venv' / 'pyvenv.cfg'
    launcher = tmp_path / _PYTHON
    with VisionWorkspace(tmp_path, base_executables=[_BASE]) as work:
        with pytest.raises(VisionRuntimeError, match='NumPy'):
            _publish(work)
        (site / 'numpy.py').write_text('raise RuntimeError("private detail")')
        with pytest.raises(VisionRuntimeError, match='NumPy') as failure:
            _publish(work)
        assert 'private detail' not in str(failure.value) and str(tmp_path) not in str(failure.value)
        original = config.read_text(encoding='utf-8')
        for changed in (original.replace('false', 'true'), original + 'home = /elsewhere\n',
                        original.replace('home = ', 'home = not-approved-')):
            config.write_text(changed, encoding='utf-8')
            with pytest.raises(VisionRuntimeError, match='intact'):
                _publish(work)
        config.write_text(original, encoding='utf-8')
        launcher.unlink()
        if os.name != 'nt':
            launcher.symlink_to('/bin/sh')
            with pytest.raises(VisionRuntimeError, match='intact'):
                _publish(work)
            launcher.unlink()
        launcher.write_bytes(b'not a venv launcher')
        launcher.chmod(0o755)
        with pytest.raises(VisionRuntimeError, match='intact'):
            _publish(work)
        assert not work._workers


def test_selected_venv_is_bound_to_the_publication_and_rechecked(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'dummy')
    monkeypatch.setenv('PYTHONPATH', 'unexpected')
    site = _create_env(tmp_path)
    _install_numpy(site)
    (site / 'only_here.py').write_text('VALUE = 42')
    (site / 'hooks.pth').write_text('import os; os.environ["HOOK"] = "1"\n')
    policy = tmp_path / 'policy.py'
    policy.write_text("""import os, sys, numpy, only_here
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site
assert not {'OPENAI_API_KEY', 'PYTHONPATH', 'HOOK'}.intersection(os.environ)
assert sys.exec_prefix == sys.prefix == os.environ['VIRTUAL_ENV']
assert Path(numpy.__file__).is_relative_to(sys.prefix)
assert Path(sys.executable).parent.parent == Path(sys.prefix)
def on_sample(rgb, sample, state):
    assert only_here.VALUE == 42 and rgb.dtype == numpy.uint8 and int(rgb[0, 0, 2]) == 67
    return {'name': 'Version', 'arguments': {'exe': sys.executable, 'version': sys.version.split()[0]}}
""")
    with VisionWorkspace(tmp_path, base_executables=[_BASE]) as work:
        default = work.publish('policy.py')
        manifest = [('policy.py', hashlib.sha256(policy.read_bytes()).hexdigest())]
        assert default.policy_id == hashlib.sha256(json.dumps(manifest, separators=(',', ':')).encode()).hexdigest()
        assert 'runtime' not in default.audit()
        selected = _publish(work)
        assert _publish(work) is selected and selected.policy_id != default.policy_id
        audit = selected.audit()['runtime']
        assert audit['python_version'] == sys.version.split()[0] and audit['numpy_version'] == np.__version__
        assert audit['python_executable'] == _PYTHON and str(tmp_path) not in json.dumps(audit)
        assert len(audit['sha256']) == len(audit['packages_sha256']) == 64
        metadata = site / 'only_here-1.0.dist-info'
        metadata.mkdir()
        (metadata / 'METADATA').write_text('Name: only-here\nVersion: 1.0\n')
        _assert_stale(work, selected)
        updated = _publish(work)
        assert updated.policy_id != selected.policy_id
        assert updated.audit()['runtime']['packages_sha256'] != audit['packages_sha256']
        policy.write_text('raise RuntimeError("changed")')
        with work.worker(updated) as worker:
            result = worker.evaluate(dict(seq=1, time_s=0, skipped=0),
                                     rgb=FastPolicyRgbFrame(1, 1, b'ABC'), timeout_s=.5)
            assert result['arguments'] == dict(exe=str(work.root / _PYTHON), version=audit['python_version'])
        assert worker._process.wait(timeout=1) is not None
        config = tmp_path / '.venv' / 'pyvenv.cfg'
        contents = config.read_bytes()
        config.write_bytes(contents + b'prompt = changed\n')
        _assert_stale(work, updated)
        config.write_bytes(contents)
        (tmp_path / _PYTHON).unlink()
        _assert_stale(work, updated)
        assert selected.audit()['runtime'] == audit
