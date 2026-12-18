#!/usr/bin/env python3
"""Install the course arena's runtime for the home arena, without root.

The course runtime (starter kit README) provides: Python 3.14.8, NumPy 2.3.5, python-chess 1.999 (chess 1.11.2),
PyTorch 2.10.0+cpu, JAX/jaxlib 0.11.2, ONNX Runtime 1.24.2 (Python package and native C/C++ SDK at
/opt/onnxruntime), ONNX 1.20.1, g++ 12 and rustc 1.85.1. This script puts the same versions into one folder
(default: arena/data/runtime, about 2.3 GB). The C/C++ SDK cannot go to /opt without root; the sandbox points the
compiler and the loader at this folder instead (CPLUS_INCLUDE_PATH, LIBRARY_PATH, LD_LIBRARY_PATH), so the course's
build command with -I/opt/onnxruntime/include still works.

    python3 arena/setup_runtime.py [--target DIR]

Needs Linux x86_64, Python 3.8 or newer, network access and a C/C++ compiler (gcc/g++, version 12 preferred, as in
the course). uv is used when it is installed (faster); otherwise pip. Safe to run again: finished steps are skipped.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

ARENA = os.path.dirname(os.path.abspath(__file__))
PYTHON_VERSION = '3.14.8'
# the course's packages, and every package they need, at the versions this arena was tested with (2026-12-18), so
# that an install years later gets the same runtime; torch comes from its CPU index without dependencies
PACKAGES = ['numpy==2.3.5', 'chess==1.11.2', 'python-chess==1.999', 'onnxruntime==1.24.2', 'onnx==1.20.1',
            'jax==0.11.2', 'jaxlib==0.11.2',
            'filelock==4.6.1', 'flatbuffers==26.12.11', 'fsspec==2026.9.0', 'jinja2==3.1.6', 'markupsafe==3.0.3',
            'ml-dtypes==0.7.0', 'mpmath==1.3.0', 'networkx==3.7', 'opt-einsum==3.4.0', 'packaging==26.4',
            'protobuf==7.37.0', 'scipy==1.18.1', 'setuptools==78.1.0', 'sympy==1.14.0', 'typing-extensions==4.16.0']
TORCH = 'torch==2.10.0+cpu'
TORCH_INDEX = 'https://download.pytorch.org/whl/cpu'
RUST_VERSION = '1.85.1'
ORT_VERSION = '1.24.2'
ORT_URL = (f'https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/'
           f'onnxruntime-linux-x64-{ORT_VERSION}.tgz')
RUSTUP_URL = 'https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init'
PBS_TAGS = 'https://api.github.com/repos/astral-sh/python-build-standalone/tags?per_page=30'
# compiler commands the course image has, and the programs that can provide them (first found wins)
COMPILERS = {'g++': ['g++-12', 'g++'], 'c++': ['g++-12', 'c++', 'g++'], 'gcc': ['gcc-12', 'gcc'],
             'cc': ['gcc-12', 'cc', 'gcc']}


def log(msg):
    print(msg, flush=True)


def run(cmd, env=None, cwd=None):
    log('$ ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=cwd)


def fetch(url, method='GET', attempts=4):
    """urlopen with retries for transient errors; returns (status, body), or (404, None)."""
    last = None
    for i in range(attempts):
        req = urllib.request.Request(url, method=method, headers={'Accept': 'application/vnd.github+json',
                                                                  'User-Agent': 'fow-home-arena-setup'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, (r.read() if method == 'GET' else None)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return 404, None
            last = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        time.sleep(5 * (i + 1))
    raise last


def download(url, path, attempts=4):
    """Download url to path (skipped when path exists), with retries."""
    if os.path.exists(path):
        return path
    log(f'download {url}')
    tmp = path + '.part'
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'fow-home-arena-setup'})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, path)
            return path
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log(f'  attempt {i + 1} failed: {exc}')
            time.sleep(5 * (i + 1))
    raise SystemExit(f'Could not download {url}')


def extract(archive, target):
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(target, filter='data')
        except TypeError:          # Python without extraction filters
            tar.extractall(target)


def extract_folder(archive, target, name):
    """Extract an archive whose top folder is `name` so that target/name appears only once it is complete (an
    interrupted extraction is started again at the next run)."""
    part = os.path.join(target, name + '.part')
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    extract(archive, part)
    final = os.path.join(target, name)
    shutil.rmtree(final, ignore_errors=True)
    os.rename(os.path.join(part, name), final)
    shutil.rmtree(part, ignore_errors=True)


def find_python_build(version):
    """URL of python-build-standalone's install_only build of `version` for x86_64 Linux, or None.
    Release tags are dates; assets are named cpython-<version>+<tag>-<target>-install_only.tar.gz."""
    try:
        status, body = fetch(PBS_TAGS)
    except Exception as exc:        # GitHub API unavailable: try the known release instead
        log(f'GitHub tags unavailable ({exc})')
        status, body = 0, None
    tags = [t['name'] for t in json.loads(body)] if status == 200 else []
    for tag in tags + ['20261020']:   # the release used when this arena was set up
        if not re.fullmatch(r'\d{8}', tag):
            continue
        url = (f'https://github.com/astral-sh/python-build-standalone/releases/download/{tag}/'
               f'cpython-{version}+{tag}-x86_64-unknown-linux-gnu-install_only.tar.gz')
        if fetch(url, method='HEAD')[0] == 200:
            return url
    return None


def setup_python(target, downloads):
    python = os.path.join(target, 'python', 'bin', 'python3')
    if os.path.exists(python) and subprocess.run([python, '-c', 'import encodings, ssl'],
                                                 capture_output=True).returncode == 0:
        return python
    url = find_python_build(PYTHON_VERSION)
    if url:
        extract_folder(download(url, os.path.join(downloads, os.path.basename(url))), target, 'python')
        return python
    if not shutil.which('uv'):
        raise SystemExit(f'No Python {PYTHON_VERSION} build found; install uv and run again to use its newest 3.14.')
    log(f'python-build-standalone has no {PYTHON_VERSION} build; using uv\'s newest 3.14 instead')
    run(['uv', 'python', 'install', '3.14'])
    found = subprocess.run(['uv', 'python', 'find', '3.14'], capture_output=True, text=True, check=True).stdout.strip()
    os.makedirs(os.path.join(target, 'python', 'bin'), exist_ok=True)
    os.symlink(found, python)
    return python


def setup_venv(target, python):
    venv = os.path.join(target, 'venv')
    vpy = os.path.join(venv, 'bin', 'python')
    uv = shutil.which('uv')
    if not os.path.exists(vpy):
        run(['uv', 'venv', '--python', python, venv] if uv else [python, '-m', 'venv', venv])
    if uv:
        run(['uv', 'pip', 'install', '--python', vpy, *PACKAGES])
        run(['uv', 'pip', 'install', '--python', vpy, '--no-deps', '--index-url', TORCH_INDEX, TORCH])
    else:
        run([vpy, '-m', 'pip', 'install', '--disable-pip-version-check', *PACKAGES])
        run([vpy, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps', '--index-url', TORCH_INDEX,
             TORCH])
    # bots cannot write the runtime, so Python could never cache bytecode there: compile it once now
    run([vpy, '-m', 'compileall', '-q', '-j', '0', os.path.join(target, 'venv', 'lib'),
         os.path.join(target, 'python', 'lib')])
    return vpy


def setup_rust(target, downloads):
    rust = os.path.join(target, 'rust')
    toolchain = os.path.join(rust, 'rustup', 'toolchains', f'{RUST_VERSION}-x86_64-unknown-linux-gnu', 'bin')
    if os.path.exists(os.path.join(toolchain, 'rustc')):
        return toolchain
    init = download(RUSTUP_URL, os.path.join(downloads, 'rustup-init'))
    os.chmod(init, 0o755)
    env = dict(os.environ, RUSTUP_HOME=os.path.join(rust, 'rustup'), CARGO_HOME=os.path.join(rust, 'cargo'))
    run([init, '-y', '--no-modify-path', '--profile', 'minimal', '--default-toolchain', RUST_VERSION], env=env)
    return toolchain


def setup_onnxruntime(target, downloads):
    link = os.path.join(target, 'onnxruntime')
    if os.path.exists(os.path.join(link, 'include', 'onnxruntime_cxx_api.h')) and \
            os.path.exists(os.path.join(link, 'lib', 'libonnxruntime.so')):
        return link
    name = f'onnxruntime-linux-x64-{ORT_VERSION}'
    extract_folder(download(ORT_URL, os.path.join(downloads, os.path.basename(ORT_URL))), target, name)
    folder = os.path.join(target, name)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.basename(folder), link)
    return link


def setup_bin(target):
    """The compiler commands of the course image (g++, c++, gcc, cc; rustc links with cc), pointing at version 12
    when this machine has it. Returns the folder and the commands that could not be provided."""
    bindir = os.path.join(target, 'bin')
    os.makedirs(bindir, exist_ok=True)
    missing = []
    for name, candidates in COMPILERS.items():
        path = os.path.join(bindir, name)
        real = next((shutil.which(c) for c in candidates if shutil.which(c)), None)
        if os.path.lexists(path):
            if os.path.exists(path):
                continue
            os.remove(path)        # a dangling link from another machine
        if real is None:
            missing.append(name)
            continue
        os.symlink(real, path)
    return bindir, missing


def version_of(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = os.environ.get('FOW_ARENA_DATA', os.path.join(ARENA, 'data'))
    ap.add_argument('--target', default=os.environ.get('FOW_ARENA_RUNTIME', os.path.join(data, 'runtime')),
                    help='where to install (default: the folder the arena uses, arena/data/runtime)')
    args = ap.parse_args()
    if platform.machine() != 'x86_64' or sys.platform != 'linux':
        raise SystemExit('The course runtime is Linux x86_64.')
    target = os.path.abspath(args.target)
    downloads = os.path.join(target, 'downloads')
    os.makedirs(downloads, exist_ok=True)
    python = setup_python(target, downloads)
    vpy = setup_venv(target, python)
    toolchain = setup_rust(target, downloads)
    setup_onnxruntime(target, downloads)
    bindir, missing = setup_bin(target)
    if shutil.which('uv'):
        freeze = subprocess.run(['uv', 'pip', 'freeze', '--python', vpy], capture_output=True, text=True).stdout
    else:
        freeze = subprocess.run([vpy, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
    manifest = {
        'python': version_of([vpy, '--version']),
        'packages': sorted(freeze.split()),
        'g++': version_of([os.path.join(bindir, 'g++'), '--version']),
        'rustc': version_of([os.path.join(toolchain, 'rustc'), '--version']),
        'onnxruntime_sdk': ORT_VERSION,
        # PATH and compiler/loader variables the sandbox gives bots and builds (relative to the target)
        'path': ['bin', 'venv/bin', os.path.relpath(toolchain, target)],
        'onnxruntime': 'onnxruntime',
    }
    with open(os.path.join(target, 'runtime.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    log(json.dumps(manifest, indent=2))
    if missing:
        log(f'WARNING: no compiler for {", ".join(missing)}: C/C++ and Rust bots cannot be built. '
            'Install gcc and g++ (version 12 if possible) and run this again.')
    log(f'runtime ready in {target}')


if __name__ == '__main__':
    main()
