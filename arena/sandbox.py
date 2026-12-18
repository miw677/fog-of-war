#!/usr/bin/env python3
"""Home arena sandbox: bots and builds run as in the course arena, with standard Linux tools and without root.

The course arena ran every build and game in gVisor (starter kit README): 2 physical cores / 4 hardware threads per
game, 4 GiB of memory and 64 processes per bot, no network, a read-only filesystem except a fresh workspace and
/tmp, the opponent paused outside its turn, 10 s for sandbox setup and 15 s for initialization. Here:

  - a systemd user scope per bot (and per build): MemoryMax=4G, MemorySwapMax=0, TasksMax=64, OOMPolicy=kill. Each
    scope sits in its own slice, which keeps the kernel's oom_kill count after the bot is gone: "Memory limit
    exceeded" needs a kernel-confirmed OOM kill, as in the course arena;
  - the cgroup v2 freezer pauses a bot outside its turn (the referee's turn_control_factory hook);
  - CPU slots from the machine's topology: 2 physical cores with all their hardware threads per slot and one game
    (or build) per slot; its bots, its build and its referee are pinned to the slot;
  - unshare --user --net: no network;
  - Landlock: writes only to the workspace, its tmp, /tmp, /dev/shm and /dev/null; reads only those, the system
    folders (/usr, /etc, /proc, ...) and the course runtime, so a bot cannot read the arena's database, other teams'
    bots or the user's files; TCP connect and bind are denied; signals and abstract unix sockets cannot leave the bot;
  - a fresh copy of the bot for every game, started with cwd = the workspace, and a clean environment with the course
    runtime (arena/setup_runtime.py). Workspaces are in RAM, in the user's runtime folder (/run/user/<uid>), outside
    /tmp and /dev/shm, which every bot may write: so no bot can change another bot's files or the arena's. Without a
    suitable runtime folder they go to the arena's data folder on disk.

Every feature is detected once at start; a missing one is skipped and named in fidelity_report(). Not reproduced:
gVisor itself, the 768 MiB workspace and 128 MiB /tmp caps (both count toward the memory limit only), and a
private /tmp and /dev/shm (bots share them). The bots run as the arena's user: this is a sandbox for the course
limits, not a security boundary against deliberately malicious code (see arena/README.md).

Unit names nest by their dashes: fow.slice / fow-<instance>.slice / fow-<instance>-<worker>.slice /
fow-<instance>-<worker>-<run>.slice / fow-<instance>-<worker>-<run>-<side>.slice holds the scope of one bot
(<side> is white, black or build). Stopping fow-<instance>.slice stops everything of one arena.

    python3 arena/sandbox.py                 print what this machine supports (the fidelity report)
    python3 -I arena/sandbox.py adapter ...  (internal) the adapter that starts a bot inside its sandbox
"""
import ctypes
import json
import os
import resource
import secrets
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time

SANDBOX_PY = os.path.abspath(__file__)
MEMORY_MAX = '4G'                # per bot and per build
TASKS_MAX = 64
SETUP_SECONDS = 10               # sandbox setup, before the protocol headers (the referee's startup_timeout)
INIT_SECONDS = 15                # from the protocol headers to "ready"
BUILD_SECONDS = 300
OUTPUT_TAIL = 16384              # bytes of build output kept (the referee keeps 16 KiB of each bot's stderr)
STANDARD_PATH = ['/usr/local/bin', '/usr/bin', '/bin']
CGROUP_ROOT = '/sys/fs/cgroup'
SHARED = ('/tmp', '/dev/shm')    # every bot may write here (the course runtime's /tmp, POSIX semaphores)
RAM_FOLDER_MIN = 2 << 30         # a RAM folder for workspaces must hold at least this much (two games' bots)

_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446          # Landlock system calls (same on every architecture)
_FS_READ = (1 << 0) | (1 << 2) | (1 << 3)                       # execute, read_file, read_dir
_FS_WRITE = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12))   # write_file, remove_*, make_*
_FS_REFER, _FS_TRUNCATE = 1 << 13, 1 << 14
_FILE_RIGHTS = (1 << 0) | (1 << 1) | (1 << 2) | _FS_TRUNCATE     # the rights a rule on a single file may hold
# folders every bot may read (and run programs from): the system's, as in the course's runtime image
SYSTEM_READ = ('/usr', '/lib', '/lib32', '/lib64', '/libx32', '/bin', '/sbin', '/etc', '/opt', '/proc', '/sys',
               '/dev/zero', '/dev/full', '/dev/random', '/dev/urandom')     # no GPU, sound or KVM devices
FREEZE_SECONDS = 30              # a bot that cannot be paused for this long (e.g. stuck in disk I/O) is stopped


def public_reason(reason, oom=False):
    """A game's reason as the course arena shows it (seen in 29,840 real replays); the referee's own text stays
    private (games.raw_reason)."""
    if oom:
        return 'Memory limit exceeded'
    if reason.startswith('Illegal move'):
        return 'Illegal move'
    if reason.startswith(('Bot exited', 'Bot input pipe', 'Invalid output or closed pipe')):
        return 'Bot stopped responding'
    return reason


# --- inside the sandbox ---------------------------------------------------------------------------------------
def landlock_abi():
    """The kernel's Landlock ABI version; 0 when Landlock is unavailable."""
    if not sys.platform.startswith('linux'):
        return 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    except (OSError, AttributeError):
        return 0
    return max(0, abi)


def landlock_ruleset(writable, abi, readable=()):
    """A Landlock ruleset that allows reading only `readable` and `writable`, writing only `writable`, denies TCP
    connect and bind (ABI 4+) and keeps signals and abstract unix sockets inside the sandbox (ABI 6+). Folders in
    `readable` that do not exist are skipped. Returns (libc, ruleset fd)."""
    libc = ctypes.CDLL(None, use_errno=True)
    fs = _FS_READ | _FS_WRITE | (_FS_REFER if abi >= 2 else 0) | (_FS_TRUNCATE if abi >= 3 else 0)
    net = 3 if abi >= 4 else 0
    scoped = 3 if abi >= 6 else 0
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8
    attr = ctypes.create_string_buffer(struct.pack('=QQQ', fs, net, scoped)[:size], size)
    fd = libc.syscall(_SYS_CREATE, attr, ctypes.c_size_t(size), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'landlock_create_ruleset failed')
    rules = [(path, fs, True) for path in writable] + [(path, _FS_READ, False) for path in readable]
    for path, allowed, required in rules:
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            if required:
                raise
            continue
        try:
            rights = allowed if os.path.isdir(path) else allowed & _FILE_RIGHTS
            rule = ctypes.create_string_buffer(struct.pack('=Qi', rights, pfd), 12)
            if libc.syscall(_SYS_ADD, fd, ctypes.c_int(1), rule, ctypes.c_uint32(0)) != 0:
                raise OSError(ctypes.get_errno(), f'landlock_add_rule failed for {path}')
        finally:
            os.close(pfd)
    return libc, fd


def landlock_restrict(libc, fd):
    if libc.prctl(38, 1, 0, 0, 0) != 0:                         # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS failed')
    if libc.syscall(_SYS_RESTRICT, fd, ctypes.c_uint32(0)) != 0:
        raise OSError(ctypes.get_errno(), 'landlock_restrict_self failed')
    os.close(fd)


def environment(workspace, tmp, path, ort=None, cpu_count=None):
    """The course runtime's environment for a bot or a build, not the arena user's (no tokens, PYTHONPATH or thread
    settings): OpenMP, OpenBLAS and MKL default to one thread; the ONNX Runtime SDK is on the compiler's and the
    loader's paths (so the course's g++ command with -I/opt/onnxruntime/include works)."""
    env = {'PATH': os.pathsep.join([*path, *STANDARD_PATH]), 'HOME': workspace, 'TMPDIR': tmp,
           'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
           'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'CARGO_HOME': os.path.join(workspace, '.cargo')}
    if cpu_count:
        env['PYTHON_CPU_COUNT'] = str(cpu_count)     # Python sees the slot's CPUs, as in the course's sandbox
    if ort:
        include, lib = os.path.join(ort, 'include'), os.path.join(ort, 'lib')
        env.update(CPLUS_INCLUDE_PATH=include, C_INCLUDE_PATH=include, LIBRARY_PATH=lib, LD_LIBRARY_PATH=lib)
    return env


def own_cgroup():
    """This process's cgroup v2 folder, or None."""
    try:
        with open('/proc/self/cgroup') as f:
            for line in f:
                if line.startswith('0::'):
                    return CGROUP_ROOT + line[3:].strip()
    except OSError:
        pass
    return None


def write_ready(path, info):
    part = path + '.part'
    with open(part, 'w') as f:
        json.dump(info, f)
    os.rename(part, path)          # the referee polls for this file


def read_ready(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def adapter(argv):
    """Runs inside the bot's scope and network namespace: prepares the workspace, pins the CPUs, writes the readiness
    marker (with this scope's cgroup, for the freezer), applies Landlock, then becomes the bot (exec)."""
    import argparse
    ap = argparse.ArgumentParser(prog='sandbox.py adapter')
    ap.add_argument('--bundle', required=True, help='the built bot (the workspace is a fresh copy of it)')
    ap.add_argument('--root', required=True, help='scratch folder of this bot (ws/ and tmp/ go here)')
    ap.add_argument('--ready', required=True, help='readiness marker for the referee')
    ap.add_argument('--inplace', action='store_true', help='the bundle itself is the workspace (builds)')
    ap.add_argument('--cpus', default='', help='CPU slot, e.g. 0,1,4,5')
    ap.add_argument('--cpu-count', type=int, default=0)
    ap.add_argument('--landlock', type=int, default=0, help='Landlock ABI to use (0: none)')
    ap.add_argument('--path', action='append', default=[], help='runtime bin folders, first in PATH')
    ap.add_argument('--read', action='append', default=[], help='more folders the bot may read (the runtime)')
    ap.add_argument('--ort', default=None, help='the ONNX Runtime SDK folder')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ['--'] else args.cmd
    if not cmd:
        ap.error('no command')
    tmp = os.path.join(args.root, 'tmp')
    os.makedirs(tmp, exist_ok=True)
    if args.inplace:
        workspace = os.path.abspath(args.bundle)
    else:
        workspace = os.path.join(args.root, 'ws')
        shutil.copytree(args.bundle, workspace, symlinks=True)      # in RAM, charged to this bot's memory
    if args.cpus:
        os.sched_setaffinity(0, [int(c) for c in args.cpus.split(',')])
    writable = [workspace, tmp, os.devnull] + [p for p in ('/dev/shm', '/tmp') if os.path.isdir(p)]
    readable = list(SYSTEM_READ) + args.read
    ruleset = landlock_ruleset(writable, args.landlock, readable) if args.landlock else None
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    env = environment(workspace, tmp, args.path, args.ort, args.cpu_count)
    write_ready(args.ready, {'cgroup': own_cgroup(), 'pid': os.getpid(), 'pgid': os.getpgid(0)})
    if ruleset is not None:
        landlock_restrict(*ruleset)
    os.chdir(workspace)                                              # the course starters use relative paths
    os.execvpe(cmd[0], cmd, env)


# --- detection -----------------------------------------------------------------------------------------------
_features = None
_detect_lock = threading.Lock()
_warned = set()


def _run(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(cmd, -1, '', str(exc))


def _ensure_user_bus():
    """systemctl --user and systemd-run --user need the user's runtime folder (unset under cron, for example)."""
    runtime = os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}'
    if os.path.isdir(runtime):
        os.environ.setdefault('XDG_RUNTIME_DIR', runtime)
        bus = os.path.join(runtime, 'bus')
        if 'DBUS_SESSION_BUS_ADDRESS' not in os.environ and os.path.exists(bus):
            os.environ['DBUS_SESSION_BUS_ADDRESS'] = f'unix:path={bus}'


_PROBE = r'''
import json, os
cg = ''
for line in open('/proc/self/cgroup'):
    if line.startswith('0::'):
        cg = '/sys/fs/cgroup' + line[3:].strip()
def read(name):
    try:
        with open(os.path.join(cg, name)) as f:
            return f.read().strip()
    except OSError:
        return None
print(json.dumps({'cgroup': cg, 'memory': read('memory.max'), 'swap': read('memory.swap.max'),
                  'pids': read('pids.max'), 'cpu': read('cpu.stat') is not None,
                  'freezer': os.access(os.path.join(cg, 'cgroup.freeze'), os.W_OK),
                  'cgroup_kill': os.path.exists(os.path.join(cg, 'cgroup.kill'))}))
'''


def _probe_systemd(python):
    """Start one small transient scope and read back which limits the kernel applies to it."""
    if not os.path.exists(os.path.join(CGROUP_ROOT, 'cgroup.controllers')):
        return {'error': 'no cgroup v2 hierarchy'}
    if not (shutil.which('systemd-run') and shutil.which('systemctl')):
        return {'error': 'systemd-run is not installed'}
    _ensure_user_bus()
    name = f'fow-probe{secrets.token_hex(4)}'
    result = None
    for extra in (['OOMPolicy=kill'], []):          # OOMPolicy on scopes needs systemd 243 or newer
        cmd = ['systemd-run', '--user', '--scope', '--quiet', '--collect', f'--unit={name}', f'--slice={name}.slice']
        for prop in ['MemoryMax=256M', 'MemorySwapMax=0', 'TasksMax=16', *extra]:
            cmd += ['-p', prop]
        result = _run(cmd + ['--', python, '-I', '-c', _PROBE])
        _run(['systemctl', '--user', 'stop', f'{name}.slice'])
        if result.returncode == 0:
            break
    else:
        lines = (result.stderr or result.stdout or '').strip().splitlines()
        return {'error': lines[-1] if lines else f'systemd-run exited with code {result.returncode}'}
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {'error': 'the probe scope gave no answer'}
    path = info['cgroup'][len(CGROUP_ROOT):]
    if '/fow.slice/' not in path:
        return {'error': 'transient scopes do not get their own cgroup'}
    return {'error': None, 'user_cgroup': path.split('/fow.slice/')[0], 'oom_policy': bool(extra),
            'memory': info['memory'] == str(256 << 20), 'swap': info['swap'] == '0', 'pids': info['pids'] == '16',
            'cpu': info['cpu'], 'freezer': info['freezer'], 'cgroup_kill': info['cgroup_kill']}


def detect(python=None):
    """What this machine supports (measured once per process; starts one probe scope, about 0.2 s)."""
    global _features
    with _detect_lock:
        if _features is None:
            python = python or sys.executable
            linux = sys.platform.startswith('linux')
            probe = _probe_systemd(python) if linux else {'error': 'not Linux'}
            systemd = probe.get('error') is None
            f = {'systemd': systemd, 'systemd_error': probe.get('error'),
                 'user_cgroup': probe.get('user_cgroup') if systemd else None}
            for key in ('memory', 'swap', 'pids', 'cpu', 'freezer', 'cgroup_kill', 'oom_policy'):
                f[key] = bool(systemd and probe.get(key))
            f['unshare'] = bool(linux and shutil.which('unshare')) and \
                _run(['unshare', '--user', '--net', '--', 'true'], timeout=10).returncode == 0
            f['pidns'] = f['unshare'] and _run(['unshare', '--user', '--net', '--pid', '--fork', '--kill-child', '--',
                                                'true'], timeout=10).returncode == 0
            f['landlock'] = landlock_abi()
            f['affinity'] = hasattr(os, 'sched_setaffinity')
            f['shm'] = os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK)
            _features = f
        return dict(_features)


def cpu_list(path):
    """The CPUs of a sysfs list such as '8-15,20' (empty if the file does not exist)."""
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return set()
    cpus = set()
    for part in filter(None, text.split(',')):
        low, _, high = part.partition('-')
        try:
            cpus.update(range(int(low), int(high or low) + 1))
        except ValueError:
            return set()
    return cpus


def cpu_slots(cores_per_slot=2):
    """CPU slots from the machine's topology: groups of `cores_per_slot` physical cores of one package, each with all
    its hardware threads, among the CPUs this process may use. One slot with every CPU if there are fewer cores."""
    if hasattr(os, 'sched_getaffinity'):
        allowed = sorted(os.sched_getaffinity(0))
    else:
        allowed = list(range(os.cpu_count() or 1))

    def number(path, default):
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return default

    # hybrid CPUs (performance and efficiency cores): slots are made of performance cores only, so that every game
    # gets the same kind of cores (there are efficiency cores alone only when nothing else is allowed)
    efficient = cpu_list('/sys/devices/cpu_atom/cpus')
    if efficient and any(c not in efficient for c in allowed):
        allowed = [c for c in allowed if c not in efficient]
    cores = {}
    for cpu in allowed:
        topology = f'/sys/devices/system/cpu/cpu{cpu}/topology'
        key = (number(f'{topology}/physical_package_id', 0), number(f'{topology}/core_id', -1 - cpu))
        cores.setdefault(key, []).append(cpu)
    packages = {}
    for (package, _), cpus in sorted(cores.items(), key=lambda item: (item[0][0], min(item[1]))):
        packages.setdefault(package, []).append(sorted(cpus))
    slots = []
    for package in sorted(packages):
        group = packages[package]
        for i in range(0, len(group) - cores_per_slot + 1, cores_per_slot):
            slots.append(sorted(cpu for core in group[i:i + cores_per_slot] for cpu in core))
    return slots or [allowed]


def load_runtime(runtime_dir):
    """The course runtime made by setup_runtime.py (runtime.json: "path" folders relative to it, the "onnxruntime"
    SDK folder). Without it, bots use the Python that runs the arena (a warning is printed once)."""
    manifest = None
    runtime_dir = os.path.abspath(runtime_dir) if runtime_dir else runtime_dir
    if runtime_dir:
        try:
            with open(os.path.join(runtime_dir, 'runtime.json')) as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            manifest = None
    if manifest:
        path = [os.path.normpath(os.path.join(runtime_dir, p)) for p in manifest.get('path', [])]
        ort = os.path.join(runtime_dir, manifest['onnxruntime']) if manifest.get('onnxruntime') else None
        python = next((os.path.join(p, 'python3') for p in path if os.access(os.path.join(p, 'python3'), os.X_OK)),
                      sys.executable)
        parts = [manifest.get('python')]
        if manifest.get('g++'):
            parts.append('g++ ' + manifest['g++'].split()[-1])            # "g++ (Ubuntu ...) 12.4.0"
        if manifest.get('rustc'):
            parts.append(' '.join(manifest['rustc'].split()[:2]))         # "rustc 1.85.1 (...)"
        if manifest.get('onnxruntime_sdk'):
            parts.append(f'ONNX Runtime SDK {manifest["onnxruntime_sdk"]}')
        label = ', '.join(p for p in parts if p)
        return {'dir': os.path.abspath(runtime_dir), 'manifest': True, 'path': path,
                'ort': ort if ort and os.path.isdir(ort) else None, 'python': python, 'label': label,
                'packages': manifest.get('packages', [])}
    if 'runtime' not in _warned:
        _warned.add('runtime')
        print(f'Warning: no course runtime in {runtime_dir} (run python3 arena/setup_runtime.py); bots use '
              f'{sys.executable}.', file=sys.stderr, flush=True)
    return {'dir': os.path.abspath(runtime_dir) if runtime_dir else None, 'manifest': False,
            'path': [os.path.dirname(sys.executable)], 'ort': None, 'python': sys.executable,
            'label': f'Python {sys.version.split()[0]} (the arena\'s own)', 'packages': []}


# --- host side ---------------------------------------------------------------------------------------------
class Freezer:
    """The referee's turn control: the cgroup v2 freezer stops every process of the bot outside its turn, including
    children that left its process group. It also notes the kernel's OOM kills of the bot."""

    def __init__(self, cgroup):
        self.cgroup = cgroup
        self.oom_kills = 0

    def _events(self, name):
        with open(os.path.join(self.cgroup, name)) as f:
            return dict(line.split() for line in f if line.strip())

    def note_oom(self):
        try:
            self.oom_kills = max(self.oom_kills, int(self._events('memory.events').get('oom_kill', 0)))
        except (OSError, ValueError):
            pass

    def _set(self, value):
        self.note_oom()
        try:
            with open(os.path.join(self.cgroup, 'cgroup.freeze'), 'w') as f:
                f.write(value)
        except FileNotFoundError:
            return                                   # every process of the bot has exited
        deadline = time.monotonic() + (FREEZE_SECONDS if value == '1' else 5)
        while True:
            try:
                events = self._events('cgroup.events')
            except FileNotFoundError:
                return
            if events.get('frozen') == value or events.get('populated') == '0':
                break
            if time.monotonic() > deadline:
                if value == '1':
                    # the bot keeps itself from being paused (its clock is not running meanwhile): stop it, so
                    # that the referee sees "Bot exited" and the bot loses, as the course arena would score it
                    try:
                        with open(os.path.join(self.cgroup, 'cgroup.kill'), 'w') as f:
                            f.write('1')
                    except OSError:
                        pass
                    return
                raise RuntimeError('the cgroup freezer did not settle')   # the referee: an infrastructure failure
            time.sleep(0.0005)
        self.note_oom()

    def freeze(self):
        self._set('1')

    def resume(self):
        self._set('0')


class GroupPause:
    """Turn control without the cgroup freezer: SIGSTOP/SIGCONT to the bot's process group (children that start their
    own session keep running)."""

    def __init__(self, pgid):
        self.pgid = pgid

    def _signal(self, sig):
        try:
            os.killpg(self.pgid, sig)
        except ProcessLookupError:
            pass

    def freeze(self):
        self._signal(signal.SIGSTOP)

    def resume(self):
        self._signal(signal.SIGCONT)


def _oom_kills(cgroup):
    try:
        with open(os.path.join(cgroup, 'memory.events')) as f:
            return int(dict(line.split() for line in f if line.strip()).get('oom_kill', 0))
    except (OSError, ValueError):
        return 0


def _kill_matching(prefix):
    """SIGKILL this user's processes that work in `prefix` (cwd) or were started for it (command line)."""
    if not prefix or not os.path.isdir('/proc'):
        return
    uid, me = os.getuid(), os.getpid()
    for entry in os.listdir('/proc'):
        if not entry.isdigit() or int(entry) == me:
            continue
        pid = int(entry)
        try:
            if os.stat(f'/proc/{pid}').st_uid != uid:
                continue
            cwd = os.readlink(f'/proc/{pid}/cwd')
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmdline = f.read().decode('utf-8', 'replace')
        except OSError:
            continue
        if cwd == prefix or cwd.startswith(prefix + os.sep) or prefix + os.sep in cmdline:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def _within(path, folders):
    real = os.path.realpath(path)
    for folder in folders:
        top = os.path.realpath(folder)
        if real == top or real.startswith(top.rstrip(os.sep) + os.sep):
            return True
    return False


def fs_type(path):
    """The filesystem type of the mount that holds `path` (from /proc/mounts), or ''."""
    best, kind = '', ''
    real = os.path.realpath(path)
    try:
        with open('/proc/mounts') as f:
            for line in f:
                fields = line.split()
                if len(fields) > 2 and _within(real, [fields[1]]) and len(fields[1]) >= len(best):
                    best, kind = fields[1], fields[2]
    except OSError:
        pass
    return kind


def folder_stats(folder):
    """(bytes, entries) of a folder: file sizes, and files + folders + links below it."""
    total = entries = 0
    for parent, dirs, files in os.walk(folder):
        entries += len(dirs) + len(files)
        for name in files:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except OSError:
                pass
    return total, entries


def ram_folder():
    """The user's runtime folder (/run/user/<uid>, a RAM disk only this user can enter) if it is suitable for
    workspaces: writable, programs may run from it, large enough, and not inside /tmp or /dev/shm."""
    folder = os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}'
    try:
        info = os.statvfs(folder)
    except OSError:
        return None
    if (not os.path.isdir(folder) or not os.access(folder, os.W_OK | os.X_OK) or info.f_flag & os.ST_NOEXEC or
            info.f_frsize * info.f_blocks < RAM_FOLDER_MIN or _within(folder, SHARED)):
        return None
    return folder


def block_engine_sharing():
    """Stockfish 17+ shares its network between all processes of one user through sockets in /tmp/stockfish-<uid>.
    Every bot runs as the same overflow uid in its namespace and /tmp is shared, so bots of different games would
    find each other (and wait up to 1 s for a paused one). A plain file with that name makes Stockfish keep its
    weights private, as in the course arena, where every bot had its own /tmp."""
    try:
        with open('/proc/sys/kernel/overflowuid') as f:
            uid = int(f.read())
    except (OSError, ValueError):
        uid = 65534
    path = f'/tmp/stockfish-{uid}'
    try:
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode):
            return
        if not (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()):
            return                                     # not ours: leave it alone
        remove_tree(path)                              # sockets of earlier games
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444))
    except OSError:
        pass


def remove_tree(path):
    """Delete a folder completely, also when a bot made that hard: folders without permissions, very deep trees,
    symlinks (never followed). Every subfolder is first moved up into the top folder, so paths stay short and only
    two folders are open at a time."""
    try:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            os.unlink(path)
            return
        os.chmod(path, 0o700)
        top = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return
    try:
        todo = ['.']                      # folders to empty, as names inside the top folder
        while todo:
            name = todo.pop()
            try:
                if name != '.':
                    os.chmod(name, 0o700, dir_fd=top)
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=top)
            except OSError:
                continue
            try:
                with os.scandir(fd) as entries:
                    items = [(e.name, e.is_dir(follow_symlinks=False)) for e in entries]
                for item, is_dir in items:
                    try:
                        if not is_dir:
                            os.unlink(item, dir_fd=fd)
                        elif name == '.':
                            todo.append(item)
                        else:
                            os.chmod(item, 0o700, dir_fd=fd)      # moving a folder needs write access to it
                            moved = '.fow-rm-' + secrets.token_hex(8)
                            os.rename(item, moved, src_dir_fd=fd, dst_dir_fd=top)
                            todo.append(moved)
                    except OSError:
                        pass
            finally:
                os.close(fd)
            if name != '.':
                try:
                    os.rmdir(name, dir_fd=top)
                except OSError:
                    pass
    finally:
        os.close(top)
    try:
        os.rmdir(path)
    except OSError:
        pass


def descendants(pid):
    """Every process below `pid` in the process tree (from /proc)."""
    children = {}
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        try:
            with open(f'/proc/{entry}/stat') as f:
                ppid = int(f.read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    found, stack = [], [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            found.append(child)
            stack.append(child)
    return found


def kill_descendants(pid=None, rounds=5):
    """SIGKILL every process below `pid` (default: this process), until none is left. With this process as a child
    subreaper (become_subreaper), orphans of its children stay below it, also after setsid()."""
    pid = pid or os.getpid()
    for _ in range(rounds):
        found = descendants(pid)
        if not found:
            return
        for child in found:
            try:
                os.kill(child, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.05)


def become_subreaper():
    """Orphaned descendants of this process are re-parented to it (not to init), so kill_descendants finds them."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)       # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        pass


def _file_tail(path, limit):
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


class Sandbox:
    """How this arena runs bots and builds: the detected features, the runtime and the limits. spec() turns it into
    JSON so that match.py, a separate process, runs games the same way."""

    def __init__(self, runtime_dir=None, instance='arena', memory=MEMORY_MAX, tasks=TASKS_MAX, features=None,
                 runtime=None, scratch=None, private=None, data_dir=None):
        self.instance = instance
        self.memory = memory
        self.tasks = tasks
        self.runtime = runtime or load_runtime(runtime_dir)
        self.features = features or detect(self.runtime['python'])
        # workspaces and readiness files: outside every folder a bot may write (/tmp, /dev/shm), so that no bot can
        # change another bot's files, plant links there, or forge the process group of the fallback pause
        ram = ram_folder()
        disk = os.path.join(os.path.abspath(data_dir), 'scratch') if data_dir else \
            os.path.join(os.path.expanduser('~'), '.cache', 'fow-arena-scratch')
        self.scratch = scratch or (os.path.join(ram, 'fow-arena', instance, 'ws') if ram else
                                   os.path.join(disk, instance))
        self.private = private or (os.path.join(ram, 'fow-arena', instance, 'run') if ram else
                                   os.path.join(disk, instance + '-run'))
        self.in_ram = bool(ram) if scratch is None else _within(scratch, ['/dev/shm', '/run'])
        self.data_dir = data_dir
        self.exposed = _within(self.scratch, SHARED) or _within(self.private, SHARED)

    @property
    def python(self):
        """The Python of the course runtime: it runs the adapter and match.py (the referee needs chess)."""
        return self.runtime['python']

    def readable(self):
        """Folders outside the system ones that bots may read: the course runtime (or, without it, the Python that
        runs the arena)."""
        rt = self.runtime
        folders = [rt['dir']] if rt.get('manifest') and rt.get('dir') else []
        folders += list(rt.get('path') or [])
        # the installation the runtime's Python really lives in (uv's, when setup_runtime.py used its fallback)
        folders.append(os.path.dirname(os.path.dirname(os.path.realpath(rt['python']))))
        if not rt.get('manifest'):
            folders += [sys.prefix, sys.base_prefix, os.path.dirname(os.path.dirname(os.path.abspath(rt['python'])))]
        if rt.get('ort'):
            folders.append(rt['ort'])
        seen, out = set(), []
        for folder in folders:
            if folder and folder not in seen and not _within(folder, SYSTEM_READ):
                seen.add(folder)
                out.append(folder)
        return out

    def spec(self):
        return {'instance': self.instance, 'memory': self.memory, 'tasks': self.tasks, 'features': self.features,
                'runtime': self.runtime, 'scratch': self.scratch, 'private': self.private}

    @classmethod
    def from_spec(cls, spec):
        return cls(instance=spec['instance'], memory=spec['memory'], tasks=spec['tasks'], features=spec['features'],
                   runtime=spec['runtime'], scratch=spec['scratch'], private=spec.get('private'))

    def ensure_folders(self):
        """Create the workspace and readiness folders, readable only by this user."""
        for folder in (self.scratch, self.private):
            os.makedirs(folder, mode=0o700, exist_ok=True)
        block_engine_sharing()

    def summary(self):
        """The features in effect, for a replay's private part."""
        f = self.features
        return {'memory': self.memory if f['memory'] else None, 'tasks': self.tasks if f['pids'] else None,
                'freezer': f['freezer'], 'network': not f['unshare'], 'landlock': f['landlock'],
                'runtime': self.runtime.get('label')}

    # --- units ------------------------------------------------------------------------------------------
    def unit(self, *parts):
        return '-'.join(['fow', self.instance, *parts])

    def slice_cgroup(self, name):
        """The cgroup folder of a slice unit: dashes in its name nest it (fow-a-b.slice is inside fow-a.slice)."""
        if not self.features.get('user_cgroup'):
            return None
        parts = name[:-len('.slice')].split('-')
        path = CGROUP_ROOT + self.features['user_cgroup']
        for i in range(1, len(parts) + 1):
            path = os.path.join(path, '-'.join(parts[:i]) + '.slice')
        return path

    def properties(self):
        props = [f'MemoryMax={self.memory}', 'MemorySwapMax=0', f'TasksMax={self.tasks}']
        if self.features.get('oom_policy'):
            props.append('OOMPolicy=kill')                       # an OOM kill stops the whole bot
        return props

    def systemctl(self, *args):
        if self.features.get('systemd'):
            return _run(['systemctl', '--user', *args])
        return None

    def start_worker(self, worker):
        """Start a worker's slice: its cpu.stat and memory.current cover every game and build of that worker."""
        self.systemctl('start', self.unit(worker) + '.slice')

    def worker_stats(self, worker):
        """(CPU seconds, memory bytes) of a worker's slice, or None without systemd."""
        path = self.slice_cgroup(self.unit(worker) + '.slice')
        if not path:
            return None
        try:
            with open(os.path.join(path, 'cpu.stat')) as f:
                usage = int(dict(line.split() for line in f if line.strip())['usage_usec'])
            with open(os.path.join(path, 'memory.current')) as f:
                memory = int(f.read())
        except (OSError, KeyError, ValueError):
            return None
        return usage / 1e6, memory

    # --- runs -------------------------------------------------------------------------------------------
    def run(self, run_id, worker='cli', cpus=None):
        return Run(self, run_id, worker, cpus)

    def cleanup_run(self, run_id, worker):
        """Safety net after a runner process ended (or was killed): stop the run's units, delete its files."""
        Run(self, run_id, worker, None, create=False).finish()

    def sweep(self):
        """Stop what this arena left behind (a crash, Ctrl+C twice): its units, processes and scratch files."""
        self.systemctl('stop', self.unit() + '.slice')
        self.systemctl('reset-failed', self.unit() + '-*')
        _kill_matching(self.scratch)
        for folder in (self.scratch, self.private):
            remove_tree(folder)
            for parent in (os.path.dirname(folder), os.path.dirname(os.path.dirname(folder))):
                try:
                    os.rmdir(parent)                           # .../fow-arena/<instance>, .../fow-arena if empty
                except OSError:
                    pass

    def release(self, worker):
        """Stop a worker's slice and this arena's slice once nothing runs in them (after a command-line game)."""
        for name in (self.unit(worker), self.unit()):
            path = self.slice_cgroup(name + '.slice')
            try:
                with open(os.path.join(path, 'cgroup.events')) as f:
                    populated = dict(line.split() for line in f if line.strip()).get('populated')
            except (OSError, TypeError):
                continue
            if populated == '0':
                self.systemctl('stop', name + '.slice')
        for path in (self.scratch, self.private, os.path.dirname(self.scratch), os.path.dirname(self.private),
                     os.path.dirname(os.path.dirname(self.scratch))):
            try:
                os.rmdir(path)
            except OSError:
                pass

    def build(self, bundle, run_id, worker='cli', cpus=None, stop=None, timeout=BUILD_SECONDS, progress=None,
              limits=None):
        """Run "bash build.sh" for `bundle` in its own sandbox: offline, on `cpus`, at most `timeout` seconds, stopped
        at once when stop.is_set(). progress(text) gets the output so far every 2 s. The build works on a fresh copy
        in the scratch folder (in RAM, so its files count toward its memory); the result replaces `bundle` only if
        the build passed and fits `limits` = (bytes, entries). The copy is made inside the build's scope, so its
        pages count toward the build's memory.
        Returns a dict: ok, code, output (the last 16 KiB), seconds, timed_out, stopped, oom, too_large."""
        result = {'ok': True, 'code': 0, 'output': '', 'seconds': 0.0, 'timed_out': False, 'stopped': False,
                  'oom': False, 'too_large': None}
        if not os.path.isfile(os.path.join(bundle, 'build.sh')):
            return result
        run = self.run(run_id, worker, cpus)
        work = os.path.join(run.root, 'build', 'ws')      # the adapter copies the bundle here, inside the scope
        try:
            argv, _ = run.command('build', bundle, ['bash', 'build.sh'])
        except OSError:
            run.finish()
            raise
        started = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError:
            run.finish()
            raise
        buffer, lock = bytearray(), threading.Lock()

        def drain():                                    # only the last 16 KiB of the output are kept
            while True:
                try:
                    chunk = os.read(proc.stdout.fileno(), 65536)
                except OSError:
                    return
                if not chunk:
                    return
                with lock:
                    buffer.extend(chunk)
                    if len(buffer) > 2 * OUTPUT_TAIL:
                        del buffer[:-OUTPUT_TAIL]

        def tail():
            with lock:
                return bytes(buffer[-OUTPUT_TAIL:]).decode('utf-8', 'replace')

        reader = threading.Thread(target=drain, daemon=True, name='build-output')
        reader.start()
        shown = started
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if stop is not None and stop.is_set():
                    result['stopped'] = True
                    break
                if now - started > timeout:
                    result['timed_out'] = True
                    break
                if progress is not None and now - shown >= 2:
                    shown = now
                    progress(tail())
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                run.kill()
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            proc.wait()
            run.kill()                                  # whatever build.sh left running
            reader.join(timeout=5)                      # its writers are gone (killed with the build)
            proc.stdout.close()
            try:
                result['oom'] = run.oom_killed('build')
                result.update(code=proc.returncode, output=tail(), seconds=time.monotonic() - started)
                result['ok'] = result['code'] == 0 and not (result['timed_out'] or result['stopped'] or result['oom'])
                if result['ok'] and limits is not None:
                    size, entries = folder_stats(work)
                    if size > limits[0] or entries > limits[1]:
                        result.update(ok=False, too_large=(size, entries))
                if result['ok']:
                    remove_tree(bundle)
                    shutil.copytree(work, bundle, symlinks=True)
            finally:
                run.finish()
        return result


class Run:
    """One game (two bots) or one build: its scratch folder, its systemd units and its turn controls."""

    def __init__(self, sandbox, run_id, worker, cpus, create=True):
        self.sb = sandbox
        self.cpus = list(cpus) if cpus else None
        self.base = sandbox.unit(worker, run_id)
        self.root = os.path.join(sandbox.scratch, f'{worker}-{run_id}')        # workspaces (bots may write)
        self.private = os.path.join(sandbox.private, f'{worker}-{run_id}')     # readiness files (they may not)
        self.sides = {}
        if create:
            sandbox.ensure_folders()
            os.makedirs(self.root, mode=0o700, exist_ok=True)
            os.makedirs(self.private, mode=0o700, exist_ok=True)

    def scope_cgroup(self, side):
        """A side's cgroup, from its unit names: a bot cannot redirect the freezer or the kill elsewhere."""
        path = self.sb.slice_cgroup(f'{self.base}-{side}.slice')
        return os.path.join(path, f'{self.base}-{side}.scope') if path else None

    def command(self, side, bundle, cmd, inplace=False):
        """The argv that starts `cmd` for one side in its sandbox, and the readiness file its adapter writes."""
        root = os.path.join(self.root, side)
        os.makedirs(root, exist_ok=True)
        ready = os.path.join(self.private, f'{side}.ready')
        f, rt = self.sb.features, self.sb.runtime
        argv = []
        if f.get('systemd'):
            argv += ['systemd-run', '--user', '--scope', '--quiet', '--collect', f'--unit={self.base}-{side}',
                     f'--slice={self.base}-{side}.slice']
            for prop in self.sb.properties():
                argv += ['-p', prop]
            if self.cpus and f.get('cpu'):
                argv += ['-p', f'CPUQuota={len(self.cpus) * 100}%']   # at most the slot's CPUs, wherever it runs
            if f.get('unshare') and f.get('pidns') and f.get('freezer') and f.get('cgroup_kill'):
                argv += ['-p', f'TasksMax={self.sb.tasks + 1}']       # unshare's own process does not count
            argv.append('--')
        if f.get('unshare'):
            argv += ['unshare', '--user', '--net']
            if f.get('pidns') and f.get('freezer') and f.get('cgroup_kill'):
                argv += ['--pid', '--fork', '--kill-child']    # signals cannot leave the bot (the cgroup controls it)
            argv.append('--')
        argv += [rt['python'], '-I', SANDBOX_PY, 'adapter', '--bundle', os.path.abspath(bundle), '--root', root,
                 '--ready', ready, '--landlock', str(f.get('landlock') or 0)]
        if self.cpus and f.get('affinity'):
            argv += ['--cpus', ','.join(map(str, self.cpus)), '--cpu-count', str(len(self.cpus))]
        for folder in rt['path']:
            argv += ['--path', folder]
        if rt.get('ort'):
            argv += ['--ort', rt['ort']]
        for folder in self.sb.readable():
            argv += ['--read', folder]
        if inplace:
            argv.append('--inplace')
        self.sides[side] = {'ready': ready}
        return argv + ['--', *cmd], ready

    def control(self, ready_file):
        """The referee's turn_control_factory: freeze()/resume() for the bot that wrote `ready_file`."""
        side = next(s for s, state in self.sides.items() if state['ready'] == str(ready_file))
        state = self.sides[side]
        state.update(read_ready(ready_file) or {})
        cgroup = self.scope_cgroup(side) if self.sb.features.get('systemd') else None
        if self.sb.features.get('freezer') and cgroup:
            if state.get('cgroup') != cgroup:      # the referee then reports an infrastructure failure
                raise RuntimeError(f'the bot runs in {state.get("cgroup")}, not in its scope {cgroup}')
            state['control'] = Freezer(cgroup)
        else:
            state['control'] = GroupPause(state['pgid'])
        return state['control']

    def kill(self):
        """SIGKILL every process of this run, also those that left their process group."""
        if self.sb.features.get('systemd'):
            for side in self.sides:
                cgroup = self.scope_cgroup(side)
                killed = False
                if cgroup and self.sb.features.get('cgroup_kill'):
                    try:
                        with open(os.path.join(cgroup, 'cgroup.kill'), 'w') as f:
                            f.write('1')
                        killed = True
                    except OSError:
                        killed = not os.path.isdir(cgroup)          # the scope is gone: nothing is left
                if not killed:
                    self.sb.systemctl('kill', '--signal=SIGKILL', f'{self.base}-{side}.scope')
            return
        for state in self.sides.values():
            if 'pgid' not in state:
                state.update(read_ready(state['ready']) or {})
            if state.get('pgid'):
                try:
                    os.killpg(state['pgid'], signal.SIGKILL)
                except OSError:
                    pass
        _kill_matching(self.root)

    def oom_killed(self, side):
        """True when the kernel's OOM killer stopped this side (its slice's memory.events outlives the scope)."""
        kills = 0
        control = self.sides.get(side, {}).get('control')
        if isinstance(control, Freezer):
            control.note_oom()
            kills = control.oom_kills
        path = self.sb.slice_cgroup(f'{self.base}-{side}.slice')
        if path:
            kills = max(kills, _oom_kills(path))
        return kills > 0

    def finish(self):
        """Kill what is left, read the OOM kills, stop the units, delete the scratch files.
        Returns {side: True if the kernel's OOM killer stopped that side}."""
        self.kill()
        oom = {side: self.oom_killed(side) for side in self.sides}
        self.sb.systemctl('stop', f'{self.base}.slice')
        self.sb.systemctl('reset-failed', f'{self.base}-*')
        remove_tree(self.root)
        remove_tree(self.private)
        return oom


def sweep_dead_cli(runtime_dir=None):
    """Stop the units and delete the files of command-line games (instance cli<pid>) whose match.py is gone."""
    names = set()
    for base in filter(None, (ram_folder(), os.path.join(os.path.expanduser('~'), '.cache', 'fow-arena-scratch'))):
        folder = os.path.join(base, 'fow-arena') if not base.endswith('fow-arena-scratch') else base
        try:
            names.update(n.split('-')[0] for n in os.listdir(folder) if n.startswith('cli'))
        except OSError:
            pass
    for name in names:
        pid = name[3:]
        if pid.isdigit() and not os.path.exists(f'/proc/{pid}'):
            Sandbox(runtime_dir=runtime_dir, instance=name).sweep()


# --- telemetry ---------------------------------------------------------------------------------------------
def cpu_ticks(cpus):
    """(busy, total) clock ticks of these CPUs since boot, from /proc/stat."""
    busy = total = 0
    wanted = {f'cpu{c}' for c in cpus}
    try:
        with open('/proc/stat') as f:
            for line in f:
                fields = line.split()
                if fields and fields[0] in wanted:
                    values = [int(v) for v in fields[1:]]
                    idle = values[3] + (values[4] if len(values) > 4 else 0)
                    total += sum(values[:8])
                    busy += sum(values[:8]) - idle
    except (OSError, ValueError):
        pass
    return busy, total


def meminfo():
    """(total, available) bytes of this machine's memory."""
    info = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                key, _, value = line.partition(':')
                info[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return info.get('MemTotal', 0), info.get('MemAvailable', 0)


# --- fidelity report -----------------------------------------------------------------------------------------
def fidelity_report(sb, slots=None, workers=None):
    """One clear summary of what is reproduced on this machine and what is not."""
    f, rt = sb.features, sb.runtime
    lines = ['Sandbox fidelity (how close games and builds are to the course arena):']

    def item(on, text):
        lines.append(f'  {"on " if on else "OFF"}  {text}')

    if f['memory']:
        item(True, f'memory: {sb.memory} per bot, ' + ('no swap' if f['swap'] else 'swap is NOT limited') +
             ('; an OOM kill stops the whole bot' if f['oom_policy'] else '') + ' (systemd user scope)')
    else:
        item(False, 'memory: no limit (' + (f['systemd_error'] or 'the memory controller is not delegated') + ')')
    item(f['pids'], f'processes: at most {sb.tasks} per bot' if f['pids'] else 'processes: no limit')
    if f['freezer']:
        item(True, 'pause: a bot is frozen outside its turn (cgroup freezer)')
    else:
        item(False, 'pause: SIGSTOP/SIGCONT of the process group only (children in their own session keep running)')
    if slots:
        cores = ' | '.join(','.join(map(str, s)) for s in slots)
        item(f['affinity'], f'CPU: {len(slots)} slot(s) of 2 physical cores with their hardware threads [{cores}]; '
                            f'{workers or len(slots)} game(s) or build(s) at a time; ' +
             ('a bot uses at most its slot\'s CPU time (CPUQuota); it is placed on its slot, but could move itself'
              if f['cpu'] else 'a bot is placed on its slot, but could move itself'))
    item(f['unshare'], 'network: none (unshare --user --net)' if f['unshare'] else
         'network: OPEN (unshare --user --net is not available)')
    pid_ok = f.get('pidns') and f['freezer'] and f['cgroup_kill']
    item(pid_ok or f['landlock'] >= 6, 'signals: a bot cannot signal other processes' +
         (' (own PID namespace)' if pid_ok else ' (Landlock)' if f['landlock'] >= 6 else
          ': it COULD signal or kill this user\'s processes (no PID namespace, Landlock below 6)'))
    abi = f['landlock']
    if abi:
        item(True, 'files: writes only to the workspace, its tmp, /tmp and /dev/shm; reads only those, the system '
                   'folders and the runtime' +
             ('; TCP denied' if abi >= 4 else '') + ('; signals stay inside the bot' if abi >= 6 else '') +
             f' (Landlock ABI {abi})')
    else:
        item(False, 'files: readable and writable wherever this user can (no Landlock)')
    where = os.path.dirname(os.path.dirname(sb.scratch))
    item(sb.in_ram and not sb.exposed,
         f'workspace: a fresh copy of the bot for every game, ' + ('in RAM' if sb.in_ram else 'on disk') +
         f' ({where})' + ('; it is inside /tmp or /dev/shm, so other bots could change it' if sb.exposed else ''))
    if rt['manifest']:
        chess_ok = _run([rt['python'], '-c', 'import chess'], timeout=60).returncode == 0
        item(chess_ok, f'runtime: {rt["label"]} ({rt["dir"]})' +
             ('' if chess_ok else '; python-chess is MISSING, games cannot run'))
    else:
        item(False, f'runtime: not installed ({rt["dir"]}); bots use {rt["python"]}. '
                    'Install it with: python3 arena/setup_runtime.py')
    tmp_kind = fs_type('/tmp')
    item(False, f'/tmp: this computer\'s own ({"in RAM" if tmp_kind == "tmpfs" else "on disk"}), shared by all bots; '
                'files there stay after a game (each bot\'s TMPDIR is a private folder in its workspace)')
    risky = [p for p in (sb.data_dir, rt.get('dir')) if p and _within(p, SHARED)]
    if risky:
        item(False, f'{" and ".join(risky)} inside /tmp or /dev/shm: bots could change them. Use other folders.')
    item(False, 'not reproduced: gVisor. Bots run as this user, so this is not a boundary against malicious code: '
                'a bot could reach this user\'s own services (D-Bus, systemd). The 768 MiB workspace and 128 MiB '
                '/tmp caps are not separate (files in RAM count toward the memory limit).')
    return '\n'.join(lines)


if __name__ == '__main__':
    if sys.argv[1:2] == ['adapter']:
        adapter(sys.argv[2:])
    else:
        sys.path.insert(0, os.path.dirname(SANDBOX_PY))
        import core
        box = Sandbox(runtime_dir=core.RUNTIME_DIR)
        print(fidelity_report(box, cpu_slots()))
