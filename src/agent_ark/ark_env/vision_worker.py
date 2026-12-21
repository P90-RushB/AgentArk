"""Child-side runner. Executed with -I -S -B in a disposable program snapshot."""
import json
import os
from pathlib import Path
import runpy
import sys
import sysconfig


def _package_versions(np, sites):
    from hashlib import sha256
    from importlib.metadata import distributions

    np.frombuffer(b'RGB', dtype=np.uint8).reshape(1, 1, 3)
    packages = sorted((dist.metadata['Name'], dist.version) for dist in distributions(path=sites))
    # The package roster is a drift check, not a hash of all installed bytes.
    digest = sha256(json.dumps(packages, separators=(',', ':')).encode('ascii')).hexdigest()
    return dict(numpy_version=np.__version__, packages_sha256=digest)


def _select_venv(executable, expected):
    # The parent starts the approved base directly, with -S. Configure only
    # the venv's ordinary package directories, never .pth files or site hooks.
    if (sys.implementation.name != 'cpython' or sys.version_info < (3, 9)
            or sys.version.split()[0] != expected['python_version']):
        raise ValueError()
    prefix = Path(executable).parent.parent
    sys.executable = executable
    sys.prefix = sys.exec_prefix = os.environ['VIRTUAL_ENV'] = str(prefix)
    paths = sysconfig.get_paths(scheme='nt' if os.name == 'nt' else 'posix_prefix',
                                vars={'base': str(prefix), 'platbase': str(prefix)})
    sites = []
    for name in ('purelib', 'platlib'):
        site = Path(paths[name])
        if site.is_dir():
            site = site.resolve(strict=True)
            site.relative_to(prefix)
            if str(site) not in sites:
                sites.append(str(site))
    if not sites:
        raise ValueError()
    sys.path.extend(sites)
    import numpy as np
    Path(np.__file__).resolve(strict=True).relative_to(prefix)
    return np, _package_versions(np, sites)


def main():
    # Ordinary prints (including native stdout) cannot accidentally become decisions.
    source = sys.stdin.buffer
    sink = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)

    def send(value):
        sink.write(json.dumps(value, allow_nan=False, separators=(',', ':')).encode('ascii') + b'\n')
        sink.flush()

    try:
        # The supervisor attaches process containment before sending this handshake.
        entrypoint, venv, expected = json.loads(source.readline())
        if venv:
            try:
                np, versions = _select_venv(venv, expected)
                if entrypoint is None:
                    send(versions)
                    return
                if any(value != expected[key] for key, value in versions.items()):
                    raise ValueError()
            except Exception:
                send({'invalid_runtime': True})
                return
        else:
            # Skip .pth hooks, editable installs, legacy PYTHONPATH and user site.
            prefix = Path(sys.executable).parent.parent
            if (prefix / 'pyvenv.cfg').is_file():
                paths = sysconfig.get_paths(vars={'base': str(prefix), 'platbase': str(prefix)})
            else:
                paths = sysconfig.get_paths()
            sites = list(dict.fromkeys([paths['purelib'], paths['platlib']]))
            sys.path.extend(sites)
            import numpy as np
            if entrypoint is None or expected is not None:
                versions = dict(_package_versions(np, sites), python_version=sys.version.split()[0])
                if entrypoint is None:
                    send(versions)
                    return
                if any(value != expected[key] for key, value in versions.items()):
                    send({'invalid_runtime': True})
                    return
        sys.path[:0] = [str(Path.cwd()), str(Path(entrypoint).resolve().parent)]
        callback = runpy.run_path(entrypoint, run_name='vision_policy')['on_sample']
        if not callable(callback):
            raise ValueError()
        state = {}
        send({'ready': True})
        while line := source.readline():
            sample, width, height = json.loads(line)
            rgb = np.frombuffer(source.read(width * height * 3), dtype=np.uint8).reshape(height, width, 3)
            send({'decision': callback(rgb, sample, state)})
    except Exception:
        send({'failed': True})


if __name__ == '__main__':
    main()
