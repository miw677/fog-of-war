"""Home arena league: players, uploads, builds, validation, matchmaking and rated games, as in the course arena.

Ratings: every team starts at 1500 Elo and each rated game moves its rating by at most K=8 (core.py); the baseline
stays at 1000. Matchmaking picks the first team uniformly at random among the teams with an active version that are
not hidden, then an opponent with weight exp(-(d/400)^2) + 0.05 for a rating gap d (fitted on 3,670 course arena
games); each pair plays both colours. Queued games of hidden teams wait; assigned games keep their versions.

Every game and build runs in the sandbox (sandbox.py), one at a time per worker; each worker owns one CPU slot
(2 physical cores with their hardware threads), so there are as many workers as slots unless fewer are asked for.
A game runs in its own process (match.py, with the course referee). A game that fails for an infrastructure reason
(result "*") is queued again, at most 3 times, then voided. The public reason follows the course arena ("Illegal
move", "Bot stopped responding", "Memory limit exceeded" after a kernel-confirmed OOM kill); the referee's text is
kept in games.raw_reason.

Uploads follow the course limits (UploadError carries the HTTP status for the server): a ZIP of at most 128 MiB,
512 MiB and 10,000 entries expanded, no symlinks, run.sh at the root (one enclosing folder is accepted); at most two
pending builds and one upload per 30 s per team; at most 100 versions per team. The build (bash build.sh, offline,
5 minutes) must leave a bundle within the same limits. Validation then plays one full game against the baseline in
each colour (White first) at the course clock 180+2: wins, draws and losses pass; a time forfeit, a confirmed OOM kill
or excessive stderr only give a warning; any other failure rejects the version. The build & test log has the course
arena's format, and a version activates by itself only if its upload asked for it (autoActivate).
"""
import gzip
import hashlib
import io
import json
import math
import os
import random
import secrets
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import traceback
import zipfile

import core
import sandbox
from core import Store, iso_to_ts, now_iso, read_json, redact_paths, write_json

ARENA = core.ARENA
MATCH_PY = os.path.join(ARENA, 'match.py')
STARTER = os.path.join(ARENA, 'starter')
RULES_VERSION = 'fow-v1'

MAX_ZIP_BYTES = 128 * 1024 * 1024          # the course arena's upload limits
MAX_EXPANDED_BYTES = 512 * 1024 * 1024     # (also for the built bundle)
MAX_ENTRIES = 10000
MAX_PENDING = 2                            # builds per team
MIN_INTERVAL = 30                          # seconds between a team's uploads
MAX_VERSIONS = 100
BUILD_SECONDS = sandbox.BUILD_SECONDS
COURSE_BASE, COURSE_INCREMENT = 180.0, 2.0
MAX_PLIES = 1000
MAX_RETRIES = 3                            # replays of a game after infrastructure failures
KERNEL_SCALE, KERNEL_FLOOR = 400.0, 0.05   # matchmaking: exp(-(d/400)^2) + 0.05
LEASE_SECONDS = 600                        # a running job's lease, renewed every 30 s
SAMPLE_SECONDS, DISK_SECONDS = 30, 60
RETENTION_DAYS = 14                        # job attempt logs (the staff dashboard shows their expiry)

INTERNAL = '[internal diagnostic omitted]'
VALIDATED = 'Build and protocol checks passed; ready to activate'
CANCELLED = 'Cancelled by the team.'
RETIRED = 'Retired by staff.'

_reported = False


class UploadError(Exception):
    """An upload the arena refuses. The server answers with HTTP .status and {"error": .message}, plus a Retry-After
    header (seconds) when .retry_after is set."""

    def __init__(self, status, message, retry_after=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


def config_path():
    return os.environ.get('FOW_ARENA_CONFIG', os.path.join(ARENA, 'players.json'))


def load_config():
    cfg = read_json(config_path())
    if cfg is None:
        raise SystemExit(f'cannot read {config_path()}')
    return cfg


def source_folder(source):
    """A player's source: 'museum:justin_v35', 'starter:baseline' or 'dir:<path relative to the museum>'."""
    kind, _, rest = source.partition(':')
    if kind == 'museum':
        return os.path.join(core.MUSEUM, 'versions', rest)
    if kind == 'starter':
        return os.path.join(STARTER, rest)
    if kind == 'dir':
        return os.path.join(core.MUSEUM, rest)
    raise ValueError(f'unknown source {source!r}')


def copy_bot(src, dest):
    """Copy a bot folder, without build products and tests."""
    if os.path.lexists(dest):
        sandbox.remove_tree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.so', '*.o', '*.bin',
                                                             'test_*.py'))


def opponent_weight(gap):
    """How much matchmaking favours an opponent `gap` Elo away (fitted on 3,670 course arena games)."""
    return math.exp(-(gap / KERNEL_SCALE) ** 2) + KERNEL_FLOOR


def instance_tag(data_dir):
    """A short name for this arena's systemd units and scratch files, from its data folder."""
    return hashlib.sha256(os.path.realpath(data_dir).encode()).hexdigest()[:8]


def inspect_zip(data):
    """Check an upload against the course limits. Returns {entries, expanded, root}; root is the enclosing folder
    that is stripped ('' if run.sh is at the top). Raises UploadError."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError, OSError):
        raise UploadError(400, 'The file is not a valid ZIP archive.') from None
    with archive:
        infos = archive.infolist()
        if not infos:
            raise UploadError(400, 'The archive is empty.')
        if len(infos) > MAX_ENTRIES:
            raise UploadError(400, 'The archive has more than 10,000 entries.')
        expanded = sum(i.file_size for i in infos)
        if expanded > MAX_EXPANDED_BYTES:
            raise UploadError(400, 'The archive expands to more than 512 MiB.')
        names = []
        for info in infos:
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise UploadError(400, f'Symlinks are not accepted: {info.filename}')
            name = info.filename
            parts = name.rstrip('/').split('/')
            if name.startswith('/') or '\\' in name or '..' in parts or ':' in parts[0] or '' in parts:
                raise UploadError(400, f'Unsafe path in the archive: {name}')
            names.append(name)
    files = {n for n in names if not n.endswith('/')}
    if 'run.sh' in files:
        root = ''
    else:
        tops = {n.split('/')[0] for n in names}
        root = tops.pop() if len(tops) == 1 else None
        if root is None or f'{root}/run.sh' not in files:
            raise UploadError(400, 'Put run.sh at the root of the archive (one enclosing folder is also accepted).')
    return {'entries': len(infos), 'expanded': expanded, 'root': root}


def extract_zip(zip_path, dest, root=''):
    """Unpack an inspected upload into dest, without its enclosing folder."""
    prefix = root + '/' if root else ''
    real_dest = os.path.realpath(dest)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            rel = info.filename[len(prefix):] if prefix else info.filename
            if not rel or rel == '/':
                continue
            target = os.path.realpath(os.path.join(dest, rel))
            if not target.startswith(real_dest + os.sep):
                raise ValueError(f'unsafe path: {info.filename}')
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with archive.open(info) as src, open(target, 'wb') as out:
                shutil.copyfileobj(src, out)
            os.chmod(target, 0o755 if (info.external_attr >> 16) & 0o111 else 0o644)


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


class _HashSink:
    def __init__(self):
        self.sha = hashlib.sha256()
        self.size = 0

    def write(self, data):
        self.sha.update(data)
        self.size += len(data)
        return len(data)

    def flush(self):
        pass


def artifact_digest(folder):
    """(bytes, sha256) of a deterministic gzip-compressed tar of the built folder (sorted names, no owners, times
    set to 0): the artifactBytes and artifactSha256 of the course arena's version list."""
    sink = _HashSink()
    with gzip.GzipFile(filename='', mode='wb', fileobj=sink, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as tar:
            paths = []
            for parent, dirs, files in os.walk(folder):
                dirs.sort()
                for name in sorted(dirs + files):
                    paths.append(os.path.join(parent, name))
            for path in sorted(paths, key=lambda p: os.path.relpath(p, folder)):
                info = tar.gettarinfo(path, arcname=os.path.relpath(path, folder))
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                info.mtime = 0
                info.mode &= 0o777
                if info.isreg():
                    with open(path, 'rb') as f:
                        tar.addfile(info, f)
                else:
                    tar.addfile(info)
    return sink.size, sink.sha.hexdigest()


def size_bytes(text):
    """Bytes of a systemd size such as '4G' (powers of 1024)."""
    text = str(text).strip().upper()
    units = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30, 'T': 1 << 40}
    return int(float(text[:-1]) * units[text[-1]]) if text[-1:] in units else int(text)


def running_sandboxes(job):
    """How many sandboxes a worker's job has running: a game has two bots, a build one (two in its test games)."""
    if not job:
        return 0
    if job['kind'] == 'match' or str(job.get('stage') or '').startswith('validating'):
        return 2
    return 1


def data_bytes(folder, skip=()):
    """Disk use of a folder (allocated blocks), for the staff dashboard's disk chart; folders in `skip` (the
    installed runtime) are left out."""
    skip = {os.path.realpath(p) for p in skip}
    total = 0
    for parent, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if os.path.realpath(os.path.join(parent, d)) not in skip]
        for name in files + dirs:
            try:
                total += os.lstat(os.path.join(parent, name)).st_blocks * 512
            except OSError:
                pass
    return total


def build_failure(result):
    """The status message of a failed build."""
    if result['oom']:
        return 'Build failed: memory limit exceeded'
    if result['timed_out']:
        return f'Build failed: build.sh took more than {BUILD_SECONDS // 60} minutes'
    if result['code'] < 0:
        return f'Build failed: build.sh was stopped by signal {-result["code"]}'
    return f'Build failed: build.sh exited with status {result["code"]}'


class _Either:
    """is_set() when either event is set (a team's cancel or the arena stopping)."""

    def __init__(self, *events):
        self.events = events

    def is_set(self):
        return any(e.is_set() for e in self.events)


class BuildLog:
    """The build & test log in the course arena's format: the build output, "[internal diagnostic omitted]", then for
    each validation game "\\nPreflight <side>: <result>, <reason>, <plies> plies\\n" and the bot's stderr; paths and
    addresses are redacted, the parts are joined with newlines and the log has no trailing newline."""

    def __init__(self):
        self.build = None
        self.preflight = []

    def text(self):
        if self.build is None:
            return ''
        return '\n'.join([self.build, INTERNAL, *self.preflight]).rstrip('\n')


class Worker:
    """Runs one game or build at a time on its CPU slot. Its id ("league-<n>") is the staff dashboard's worker."""

    def __init__(self, index, cpus):
        self.index = index
        self.id = f'league-{index}'
        self.name = f'w{index}'               # in systemd unit names
        self.cpus = list(cpus)
        self.job = None                       # the running job, as worker_status() shows it
        self.last_seen = time.time()
        self.renewed = 0.0                    # last lease renewal
        self.mark = None                      # last CPU reading, for samples


class League:
    def __init__(self, store: Store, workers=None, base=None, increment=None, speed_scale=None, ends_at=None):
        global _reported
        cfg = load_config()
        self.store = store
        tc = cfg.get('time_control', {})
        self.speed_scale = float(speed_scale) if speed_scale else None
        scale = self.speed_scale or 1.0
        self.base = float(base if base is not None else tc.get('base', COURSE_BASE)) / scale
        self.increment = float(increment if increment is not None else tc.get('increment', COURSE_INCREMENT)) / scale
        self.validation_base = COURSE_BASE / scale
        self.validation_increment = COURSE_INCREMENT / scale
        self.ends_at = int(ends_at) if ends_at else None
        self.sandbox = sandbox.Sandbox(runtime_dir=core.RUNTIME_DIR, instance=instance_tag(core.DATA),
                                       data_dir=core.DATA)
        self.slots = sandbox.cpu_slots()
        wanted = workers if workers is not None else cfg.get('workers')
        count = len(self.slots) if not wanted else max(1, min(int(wanted), len(self.slots)))
        total = sandbox.meminfo()[0]
        by_memory = max(1, (total - (2 << 30)) // (8 << 30)) if total else count   # a game may use 2 x 4 GiB
        if not wanted and by_memory < count:
            count = by_memory
        self.workers = count
        self.pool = [Worker(i, self.slots[i]) for i in range(count)]
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.threads = []
        self.listeners = []                   # callables, told when data changes (live updates)
        self.cancels = {}                     # submission id -> Event (cancel build/test)
        self.started_at = time.time()         # the staff dashboard's uptime
        self.upload_lock = threading.Lock()
        # games need python-chess (the course referee): false when the course runtime is not installed
        self.can_play = subprocess.run([self.sandbox.python, '-c', 'import chess'], stdin=subprocess.DEVNULL,
                                       capture_output=True).returncode == 0
        if not _reported:
            _reported = True
            print(sandbox.fidelity_report(self.sandbox, self.slots, count), flush=True)
            if wanted and int(wanted) > len(self.slots):
                print(f'  note: {wanted} workers asked for, but this machine has {len(self.slots)} CPU slot(s); '
                      f'each game needs its own 2 physical cores, so {count} run at a time.', flush=True)

    # --- notifications and state ------------------------------------------------------------------------
    def changed(self):
        for fn in list(self.listeners):
            try:
                fn()
            except Exception:
                pass

    def scheduling_open(self):
        """New pairings and uploads are accepted: not paused and before the deadline (ends_at). Games already
        scheduled finish either way."""
        return not self.paused.is_set() and not (self.ends_at and time.time() >= self.ends_at)

    def worker_status(self):
        """The staff dashboard's worker activity."""
        status = []
        for w in self.pool:
            job = dict(w.job) if w.job else None
            status.append({'id': w.id, 'state': 'busy' if job else 'idle', 'lastSeen': int(w.last_seen), 'job': job})
        return status

    # --- players ----------------------------------------------------------------------------------------
    def setup_players(self, validate=False):
        """Create the configured teams and build their bots (once): one build per CPU slot at a time, the baseline
        first, so that the others can be tested against it (validate=True)."""
        cfg = load_config()
        self.sandbox.sweep()                  # what an earlier run left (a killed arena, an interrupted build)
        self._apply_enabled(cfg)
        todo = []
        for entry in cfg['teams']:
            if not entry.get('enabled', True):
                continue
            # by id first: staff may have renamed the team on the dashboard (its id, rating and games stay)
            team = (self.store.team(entry['id']) if entry.get('id') else None) or \
                self.store.team_by_name(entry['name'])
            if team is None:
                team_id = self.store.add_team(entry['name'], staff=entry.get('staff', False),
                                              external=entry.get('external', False),
                                              fixed_rating=entry.get('fixed_rating'), team_id=entry.get('id'),
                                              notes=entry.get('notes', []), members=entry.get('members', []),
                                              hidden=entry.get('hidden', False))
                team = self.store.team(team_id)
            subs = self.store.submissions(team['id'])
            for s in subs:                     # interrupted earlier: build again
                if s['source'] != 'upload' and s['status'] in ('queued', 'building'):
                    self.store.set_submission(s['id'], status='queued')
                    todo.append((s['id'], entry))
            latest = subs[0] if subs else None
            if latest is not None and latest['source'] != 'upload' and latest['status'] == 'rejected' and \
                    self.store.active_submission(team['id']) is None:
                # its build failed (for example before g++ was installed): try again at every start
                self.store.set_submission(latest['id'], status='queued', status_message='', logs='', reports='[]',
                                          warnings='[]', auto_activate=1)
                job_id = latest['job_id'] or f'build-{latest["id"]}'
                if self.store.one('SELECT id FROM jobs WHERE id=?', (job_id,)) is None:
                    self._add_build_job(latest['id'], team, latest['version'])
                else:                                  # keep its earlier attempts in the job's history
                    self.store.set_job(job_id, state='queued', stage=None, lease_expires_at=None, finished_at=None,
                                       failed=0)
                todo.append((latest['id'], entry))
            if subs:
                continue
            sub_id, version = self.store.add_submission(team['id'], entry['source'], status='queued')
            self._add_build_job(sub_id, team, version)
            todo.append((sub_id, entry))
        self._build_players([t for t in todo if t[1].get('fixed_rating') is not None], False)
        self._build_players([t for t in todo if t[1].get('fixed_rating') is None], validate)

    def _apply_enabled(self, cfg):
        """A player that players.json disables (or no longer lists) leaves play: it is hidden, like a team hidden on
        the staff dashboard, and shown again when it is enabled again. Teams that staff hid stay hidden."""
        hidden_by_config = set(self.store.meta('config_hidden', []))
        listed = {}
        for entry in cfg['teams']:
            team = (self.store.team(entry['id']) if entry.get('id') else None) or self.store.team_by_name(entry['name'])
            if team is not None:
                listed[team['id']] = entry.get('enabled', True)
        players = {r['team'] for r in self.store.q("SELECT DISTINCT team FROM submissions WHERE source!='upload'")}
        for team_id in players:
            team = self.store.team(team_id)
            enabled = listed.get(team_id, False)
            if not enabled and not team['hidden']:
                self.store.run('UPDATE teams SET hidden=1 WHERE id=?', (team_id,))
                hidden_by_config.add(team_id)
            elif enabled and team['hidden'] and team_id in hidden_by_config:
                self.store.run('UPDATE teams SET hidden=0 WHERE id=?', (team_id,))
                hidden_by_config.discard(team_id)
        self.store.set_meta('config_hidden', sorted(hidden_by_config))

    def _build_players(self, items, validate):
        items = list(items)
        lock = threading.Lock()

        def run(w):
            while True:
                with lock:
                    if not items:
                        return
                    sub_id, entry = items.pop(0)
                status = self.process_build(sub_id, w, validate=validate)
                sub = self.store.submission(sub_id)
                detail = '' if status in ('active', 'validated') else f' ({sub["status_message"]})'
                print(f'{entry["name"]}: {status}{detail}', flush=True)

        threads = [threading.Thread(target=run, args=(w,), daemon=True) for w in self.pool[:max(1, len(items))]]
        for t in threads:
            t.start()
        try:
            for t in threads:
                while t.is_alive():
                    t.join(0.5)
        except KeyboardInterrupt:             # Ctrl+C or SIGTERM: stop the builds; they run again at the next start
            self.stop.set()
            for t in threads:
                t.join(30)
            self.sandbox.sweep()
            raise

    def baseline(self):
        """The active version of the course baseline (the team with a fixed rating): its folder and name."""
        return self.store.one("SELECT s.folder AS folder, t.name AS name FROM submissions s JOIN teams t "
                              "ON s.team=t.id WHERE t.fixed_rating IS NOT NULL AND s.status='active' "
                              "ORDER BY t.created_at LIMIT 1")

    # --- uploads ----------------------------------------------------------------------------------------
    def upload(self, team_id, zip_bytes, auto_activate):
        """Accept a ZIP for building and testing. Returns (submission id, version); raises UploadError."""
        if not self.scheduling_open():
            raise UploadError(409, 'Submissions are closed.')
        if not zip_bytes:
            raise UploadError(400, 'Choose a nonempty .zip file no larger than 128 MiB.')
        if len(zip_bytes) > MAX_ZIP_BYTES:
            raise UploadError(413, 'Choose a nonempty .zip file no larger than 128 MiB.')
        team = self.store.team(team_id)
        if team is None:
            raise UploadError(404, 'Unknown team.')
        with self.upload_lock:
            subs = self.store.submissions(team_id)
            if sum(s['status'] in ('queued', 'building') for s in subs) >= MAX_PENDING:
                raise UploadError(429, 'Two builds are already pending for this team. Wait for one to finish or '
                                       'cancel it.')
            uploads = [iso_to_ts(s['created_at']) for s in subs if s['source'] == 'upload']
            wait = MIN_INTERVAL - (time.time() - max(t for t in uploads if t)) if any(uploads) else 0
            if wait > 0:
                seconds = math.ceil(wait)
                raise UploadError(429, f'Uploads must be at least {MIN_INTERVAL} seconds apart. Try again in '
                                       f'{seconds} s.', retry_after=seconds)
            if len(subs) >= MAX_VERSIONS:
                raise UploadError(409, f'This team has reached the limit of {MAX_VERSIONS} versions.')
            info = inspect_zip(zip_bytes)
            os.makedirs(core.UPLOADS_DIR, exist_ok=True)
            fd, part = tempfile.mkstemp(prefix='upload-', suffix='.part', dir=core.UPLOADS_DIR)
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(zip_bytes)
                with self.store.tx():  # one transaction: no worker sees the version before all of it is stored
                    sub_id, version = self.store.add_submission(team_id, 'upload', auto_activate=bool(auto_activate))
                    self.store.set_submission(sub_id, source_sha256=hashlib.sha256(zip_bytes).hexdigest(),
                                              source_bytes=len(zip_bytes), expanded_bytes=info['expanded'],
                                              source_root=info['root'])
                    self._add_build_job(sub_id, team, version)
                    os.replace(part, os.path.join(core.UPLOADS_DIR, f'{sub_id}.zip'))
            finally:
                if os.path.exists(part):
                    os.remove(part)
        self.changed()
        return sub_id, version

    def _add_build_job(self, sub_id, team, version):
        job_id = f'build-{sub_id}'
        self.store.add_job(job_id, 'build', [{'team': team['name'], 'version': version}], [team['id']],
                           submission=sub_id)
        self.store.set_submission(sub_id, job_id=job_id)
        return job_id

    def cancel(self, sub_id):
        """Cancel a queued or running build/test (the team's "Cancel build/test")."""
        cur = self.store.run("UPDATE submissions SET status='cancelled', status_message=?, auto_activate=0 "
                             "WHERE id=? AND status IN ('queued', 'building')", (CANCELLED, sub_id))
        if cur.rowcount != 1:
            return False
        running = sub_id in self.cancels
        self._stop_build(sub_id)
        if not running:                          # a running build drops its own folder when it stops
            self._drop_bundle(sub_id)
        self.changed()
        return True

    def _stop_build(self, sub_id):
        event = self.cancels.get(sub_id)
        if event is not None:
            event.set()                                  # the worker stops the build or test at once
        sub = self.store.submission(sub_id)
        job = self.store.one('SELECT state FROM jobs WHERE id=?', (sub['job_id'] or f'build-{sub_id}',))
        if job is not None and job['state'] == 'queued':
            self.store.finish_job(sub['job_id'] or f'build-{sub_id}', 'cancelled')

    def activate(self, sub_id):
        """Make a validated version its team's active version (the team's "Activate version")."""
        ok = self.store.activate(sub_id)
        if ok:
            self.changed()
        return ok

    def retire(self, sub_id):
        """Staff: take a version out of play for good (status "retired"). Its queued games are voided; a running
        game finishes."""
        sub = self.store.submission(sub_id)
        if sub is None:
            return False
        cur = self.store.run("UPDATE submissions SET status='retired', status_message=?, auto_activate=0 "
                             "WHERE id=? AND status!='retired'", (RETIRED, sub_id))
        if cur.rowcount != 1:
            return False
        if sub['status'] in ('queued', 'building'):
            self._stop_build(sub_id)
        for g in self.store.q("SELECT id, job_id FROM games WHERE state='queued' AND (white_sub=? OR black_sub=?)",
                              (sub_id, sub_id)):
            cur = self.store.run("UPDATE games SET state='void', result='*', reason='Version retired', "
                                 "raw_reason='Version retired' WHERE id=? AND state='queued'", (g['id'],))
            if cur.rowcount == 1:            # a worker may have started it meanwhile: then it finishes
                self.store.finish_job(g['job_id'] or f'match-{g["id"]}', 'cancelled', logs='Version retired')
        self.changed()
        return True

    # --- builds and validation ----------------------------------------------------------------------
    def claim_build(self):
        row = self.store.one("SELECT id FROM submissions WHERE status='queued' ORDER BY created_at, version LIMIT 1")
        return row['id'] if row else None

    def process_build(self, sub_id, w, validate=None):
        """Build one queued version, then test it (uploads always; players only with validate=True).
        Returns its status afterwards, or None if another worker took it."""
        cur = self.store.run("UPDATE submissions SET status='building', status_message='' WHERE id=? AND "
                             "status='queued'", (sub_id,))
        if cur.rowcount != 1:
            return None                                  # another worker took it
        cancel = self.cancels.setdefault(sub_id, threading.Event())
        sub = self.store.submission(sub_id)
        if sub['status'] != 'building':                  # cancelled or retired between the two steps
            cancel.set()
        team = self.store.team(sub['team'])
        job_id = sub['job_id'] or f'build-{sub_id}'
        if self.store.one('SELECT id FROM jobs WHERE id=?', (job_id,)) is None:     # an older database
            job_id = self._add_build_job(sub_id, team, sub['version'])
        attempt = self.store.start_job(job_id, w.id, 'compiling', LEASE_SECONDS)
        self._begin(w, job_id, 'build', 'compiling', [{'team': team['name'], 'version': sub['version']}])
        self.changed()
        try:
            return self._build(sub, team, w, job_id, attempt, _Either(cancel, self.stop),
                               sub['source'] == 'upload' if validate is None else validate)
        except Exception as exc:
            traceback.print_exc()
            return self._reject(sub_id, job_id, attempt, w, f'Build failed: {redact_paths(str(exc))}', '')
        finally:
            self.cancels.pop(sub_id, None)
            self._end(w)
            self.changed()

    def _build(self, sub, team, w, job_id, attempt, stop, validate):
        sub_id = sub['id']
        log = BuildLog()
        folder = os.path.join(core.BOTS_DIR, sub['team'], f'v{sub["version"]}')
        if os.path.lexists(folder):
            sandbox.remove_tree(folder)              # also what an interrupted build left (any permissions)
        try:
            if sub['source'] == 'upload':
                os.makedirs(folder)
                extract_zip(os.path.join(core.UPLOADS_DIR, f'{sub_id}.zip'), folder, sub['source_root'] or '')
                self.store.set_submission(sub_id, folder=folder)
            else:
                copy_bot(source_folder(sub['source']), folder)
                self.store.set_submission(sub_id, folder=folder, expanded_bytes=folder_stats(folder)[0])
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            sandbox.remove_tree(folder)
            return self._reject(sub_id, job_id, attempt, w, f'Build failed: the source could not be unpacked '
                                                            f'({exc.__class__.__name__})', '')

        def progress(text):
            self._heartbeat(w, job_id)
            self.store.set_submission(sub_id, logs=redact_paths(text))

        result = self.sandbox.build(folder, 'b' + secrets.token_hex(5), w.name, w.cpus, stop=stop,
                                    timeout=BUILD_SECONDS, progress=progress, limits=(MAX_EXPANDED_BYTES, MAX_ENTRIES))
        log.build = redact_paths(result['output'])
        if result['stopped']:
            return self._interrupted(sub_id, job_id, attempt, w, log.text())
        size, entries = result['too_large'] or folder_stats(folder)
        if not result['ok'] and not result['too_large']:
            return self._reject(sub_id, job_id, attempt, w, build_failure(result), log.text())
        if size > MAX_EXPANDED_BYTES:
            return self._reject(sub_id, job_id, attempt, w, 'Build failed: the built bundle is larger than 512 MiB',
                                log.text())
        if entries > MAX_ENTRIES:
            return self._reject(sub_id, job_id, attempt, w, 'Build failed: the built bundle has more than 10,000 '
                                                            'entries', log.text())
        artifact_bytes, artifact_sha = artifact_digest(folder)
        self.store.set_submission(sub_id, artifact_bytes=artifact_bytes, artifact_sha256=artifact_sha,
                                  logs=log.text())
        warnings, reports, failure = [], [], None
        base = self.baseline() if validate else None
        if validate and base is None:
            return self._reject(sub_id, job_id, attempt, w, 'Validation failed: the baseline bot is not available',
                                log.text())
        for side in (('white', 'black') if base else ()):
            self._stage(w, job_id, f'validating_{side}')
            replay = self._validation_game(folder, team['name'], base, side, w, stop, job_id)
            if replay is None:
                return self._interrupted(sub_id, job_id, attempt, w, log.text())
            if replay.get('result') == '*':
                failure = replay.get('reason') or 'Infrastructure failure'
                break
            plies = max(0, len(replay.get('frames') or []) - 1)
            public = replay.get('publicReason') or sandbox.public_reason(replay.get('reason', ''))
            stderr = (replay.get('privateDiagnostics') or {}).get(side, '')
            log.preflight.append(f'\nPreflight {side}: {replay["result"]}, {public}, {plies} plies\n' +
                                 redact_paths(stderr))
            self.store.set_submission(sub_id, logs=log.text())
            if replay.get('failedSide') == side:
                if replay.get('reason') == 'Time forfeit':
                    warnings.append({'side': side, 'code': 'time_limit'})
                elif (replay.get('oom') or {}).get(side):
                    warnings.append({'side': side, 'code': 'memory_limit'})
                else:
                    failure = public
                    reports = [r for r in replay.get('studentReports') or [] if r.get('side') == side]
            warnings += [{'side': side, 'code': 'stderr_limit'} for x in replay.get('warnings') or []
                         if x.get('side') == side and x.get('code') == 'stderr_limit']
            if failure:
                break
        if failure:
            return self._reject(sub_id, job_id, attempt, w, f'Validation failed: {failure}', log.text(), reports,
                                warnings)
        if not self._conclude(sub_id, 'validated', VALIDATED, logs=log.text(), reports='[]',
                              warnings=json.dumps(warnings)):
            return self._interrupted(sub_id, job_id, attempt, w, log.text())
        self.store.finish_job(job_id, 'completed', logs=VALIDATED,
                              attempt_logs=self._attempt_entry(attempt, w, f'{VALIDATED}\n\n{log.text()}'))
        self.store.activate_if_pending(sub_id)
        self.store.run("UPDATE submissions SET auto_activate=0 WHERE id=? AND status!='active'", (sub_id,))
        return self.store.submission(sub_id)['status']

    def _validation_game(self, folder, name, base, side, w, stop, job_id=None):
        """One test game against the baseline; "*" results are played again (at most 3 times)."""
        game_id = core.new_game_id()
        mine, theirs = {'bundle': folder, 'name': name}, {'bundle': base['folder'], 'name': base['name']}
        white, black = (mine, theirs) if side == 'white' else (theirs, mine)
        replay = None
        for _ in range(MAX_RETRIES + 1):
            replay, _ = self._run_game(game_id, white, black, self.validation_base, self.validation_increment, w,
                                       stop, job_id)
            if replay is None or replay.get('result') != '*':
                break
        if replay is not None:
            write_json(os.path.join(core.GAMES_DIR, 'validation', f'{game_id}.json'), replay)
        return replay

    def _conclude(self, sub_id, status, message, **fields):
        """Set the final status of a build, unless the team cancelled it (or staff retired it) meanwhile."""
        extra = ''.join(f', {k}=?' for k in fields)
        cur = self.store.run(f"UPDATE submissions SET status=?, status_message=?, reviewed_at=?{extra} "
                             f"WHERE id=? AND status='building'", (status, message, now_iso(), *fields.values(),
                                                                   sub_id))
        return cur.rowcount == 1

    def _reject(self, sub_id, job_id, attempt, w, message, logs, reports=(), warnings=()):
        if not self._conclude(sub_id, 'rejected', message, logs=logs, reports=json.dumps(list(reports)),
                              warnings=json.dumps(list(warnings)), auto_activate=0):
            return self._interrupted(sub_id, job_id, attempt, w, logs)
        detail = f'{message}\n\n{logs}' if logs else message      # staff see the build and test output
        self.store.finish_job(job_id, 'failed', logs=message, attempt_logs=self._attempt_entry(attempt, w, detail))
        self._drop_bundle(sub_id)
        return 'rejected'

    def _drop_bundle(self, sub_id):
        """A rejected or cancelled version never plays: its built folder is deleted (its upload stays)."""
        sub = self.store.submission(sub_id)
        folder = sub['folder'] if sub else None
        if folder and os.path.realpath(folder).startswith(os.path.realpath(core.BOTS_DIR) + os.sep):
            sandbox.remove_tree(folder)

    def _interrupted(self, sub_id, job_id, attempt, w, logs):
        """The build or test stopped early: cancelled by the team, retired, or the arena is stopping."""
        if logs:
            self.store.set_submission(sub_id, logs=logs)
        cur = self.store.run("UPDATE submissions SET status='queued' WHERE id=? AND status='building'", (sub_id,))
        if cur.rowcount == 1:                    # the arena is stopping: build it again at the next start
            self._requeue_job(job_id, self._attempt_entry(attempt, w, 'Interrupted: the arena stopped.'))
            return 'queued'
        status = self.store.submission(sub_id)['status']
        self.store.finish_job(job_id, 'cancelled', logs=f'Stopped: {status}',
                              attempt_logs=self._attempt_entry(attempt, w, f'Stopped: {status}'))
        if status == 'cancelled':
            self._drop_bundle(sub_id)
        return status

    # --- games ------------------------------------------------------------------------------------------
    def _run_game(self, game_id, white, black, base, increment, w, stop=None, job_id=None):
        """Play one game through match.py on the worker's slot. Returns (replay, runner output); the replay is None
        when the game was stopped (cancel or shutdown), and has result "*" when the runner failed."""
        run_id = game_id + secrets.token_hex(2)
        work = os.path.join(core.DATA, 'tmp')
        os.makedirs(work, exist_ok=True)
        spec_path, out_path, log_path = (os.path.join(work, f'{run_id}.{ext}') for ext in ('spec.json', 'out.json',
                                                                                         'log'))
        write_json(spec_path, {'game': game_id, 'run': run_id, 'worker': w.name, 'white': white, 'black': black,
                               'base': base, 'increment': increment, 'max_plies': MAX_PLIES, 'cpus': w.cpus,
                               'sandbox': self.sandbox.spec(), 'output': out_path})
        limit = 2 * (base + increment * MAX_PLIES / 2) + 4 * (sandbox.SETUP_SECONDS + sandbox.INIT_SECONDS) + 120
        stopped = timed_out = False
        try:
            with open(log_path, 'wb') as log:
                proc = subprocess.Popen([self.sandbox.python, MATCH_PY, '--spec', spec_path],
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        except OSError as exc:
            os.remove(spec_path)
            return {'id': game_id, 'result': '*', 'reason': f'Infrastructure failure: the match runner did not '
                                                            f'start ({exc.strerror})', 'frames': []}, ''
        started = time.monotonic()
        try:
            while proc.poll() is None:
                if self.stop.is_set() or (stop is not None and stop.is_set()):
                    stopped = True
                    break
                if time.monotonic() - started > limit:
                    timed_out = True
                    break
                self._heartbeat(w, job_id)
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)          # match.py stops the game and cleans up
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            self.sandbox.cleanup_run(run_id, w.name)
        output = sandbox._file_tail(log_path, 4000)
        replay = None if stopped else read_json(out_path)
        for path in (spec_path, out_path, log_path):
            try:
                os.remove(path)
            except OSError:
                pass
        if stopped:
            return None, output
        if replay is None:
            why = 'the game took too long' if timed_out else f'the match runner exited with code {proc.returncode}'
            replay = {'id': game_id, 'result': '*', 'reason': f'Infrastructure failure: {why}', 'frames': []}
        return replay, output

    def eligible_teams(self):
        return self.store.q("SELECT t.*, s.id AS sub_id, s.version AS version FROM teams t JOIN submissions s "
                            "ON s.team=t.id AND s.status='active' WHERE t.hidden=0")

    def make_pairing(self, rng=random):
        """Pick two teams and queue their two games (both colours). False if fewer than two teams can play."""
        teams = self.eligible_teams()
        if len(teams) < 2:
            return False
        a = rng.choice(teams)
        others = [t for t in teams if t['id'] != a['id']]
        b = rng.choices(others, weights=[opponent_weight(t['rating'] - a['rating']) for t in others])[0]
        for white, black in ((a, b), (b, a)):
            self.add_game(white, black)
        return True

    def add_game(self, white, black):
        """Queue one rated game; the versions and names are fixed now."""
        game_id = core.new_game_id()
        job_id = f'match-{game_id}'
        with self.store.tx():                     # the game and its job appear together
            self.store.add_job(job_id, 'match', [{'team': white['name'], 'version': white['version']},
                                                 {'team': black['name'], 'version': black['version']}],
                               [white['id'], black['id']], game=game_id)
            self.store.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, state, base, increment, '
                           'white_name, black_name, retries, job_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (game_id, self.store.next_seq(), white['id'], black['id'], white['sub_id'],
                            black['sub_id'], 'queued', self.base, self.increment, white['name'], black['name'], 0,
                            job_id))
        return game_id

    def claim_game(self):
        """The oldest queued game whose teams are visible; new pairings while scheduling is open."""
        while not self.stop.is_set():
            row = self.store.one("SELECT g.id FROM games g JOIN teams tw ON tw.id=g.white JOIN teams tb "
                                 "ON tb.id=g.black WHERE g.state='queued' AND tw.hidden=0 AND tb.hidden=0 "
                                 "ORDER BY g.seq LIMIT 1")
            if row is None:
                # paused, or the competition is over: no new pairings; games already scheduled still finish and
                # count, as the course web app tells its users
                if not self.scheduling_open() or not self.make_pairing():
                    return None
                continue
            retired = self.store.one("SELECT 1 FROM games g JOIN submissions s ON s.id IN (g.white_sub, g.black_sub) "
                                     "WHERE g.id=? AND s.status='retired'", (row['id'],))
            if retired:                                # paired just before a retirement: never played
                cur = self.store.run("UPDATE games SET state='void', result='*', reason='Version retired', "
                                     "raw_reason='Version retired' WHERE id=? AND state='queued'", (row['id'],))
                if cur.rowcount == 1:
                    self.store.finish_job(f'match-{row["id"]}', 'cancelled', logs='Version retired')
                continue
            # the names at play time are the teams' names when the game starts
            cur = self.store.run("UPDATE games SET state='playing', started_at=?, "
                                 "white_name=(SELECT name FROM teams WHERE id=games.white), "
                                 "black_name=(SELECT name FROM teams WHERE id=games.black) "
                                 "WHERE id=? AND state='queued'", (now_iso(), row['id']))
            if cur.rowcount == 1:
                self.changed()
                return self.store.one('SELECT * FROM games WHERE id=?', (row['id'],))
        return None

    def play(self, game, w):
        """Play one claimed rated game and record it."""
        game_id = game['id']
        ws, bs = self.store.submission(game['white_sub']), self.store.submission(game['black_sub'])
        wt, bt = self.store.team(game['white']), self.store.team(game['black'])
        white_name, black_name = game['white_name'] or wt['name'], game['black_name'] or bt['name']
        participants = [{'team': white_name, 'version': ws['version']}, {'team': black_name, 'version': bs['version']}]
        job_id = game['job_id'] or f'match-{game_id}'
        if self.store.one('SELECT id FROM jobs WHERE id=?', (job_id,)) is None:
            self.store.add_job(job_id, 'match', participants, [wt['id'], bt['id']], game=game_id)
        self.store.run('UPDATE games SET job_id=?, white_name=?, black_name=? WHERE id=?',
                       (job_id, white_name, black_name, game_id))
        attempt = self.store.start_job(job_id, w.id, 'playing', LEASE_SECONDS)
        self._begin(w, job_id, 'match', 'playing', participants)
        try:
            replay, output = self._run_game(game_id, {'bundle': ws['folder'], 'name': white_name},
                                            {'bundle': bs['folder'], 'name': black_name},
                                            game['base'], game['increment'], w, job_id=job_id)
        finally:
            self._end(w)
        if replay is None:                       # the arena is stopping: play it again at the next start
            self.store.run("UPDATE games SET state='queued' WHERE id=? AND state='playing'", (game_id,))
            self._requeue_job(job_id, self._attempt_entry(attempt, w, 'Interrupted: the arena stopped.'))
            self.changed()
            return
        result, raw = replay.get('result', '*'), replay.get('reason', '')
        plies = max(0, len(replay.get('frames') or []) - 1)
        if result == '*':
            retries = (game['retries'] or 0) + 1
            text = f'*: {raw}; {plies} plies' + (f'\n{output.strip()}' if output.strip() else '')
            entry = self._attempt_entry(attempt, w, text)
            self.store.run('UPDATE games SET retries=? WHERE id=?', (retries, game_id))
            if retries > MAX_RETRIES:
                self.store.record_result(game_id, '*', raw, plies, None, raw_reason=raw)
                self.store.finish_job(job_id, 'failed', logs=f'*: {raw}; {plies} plies', attempt_logs=entry)
            else:
                self.store.run("UPDATE games SET state='queued' WHERE id=?", (game_id,))
                self._requeue_job(job_id, entry)
            self.changed()
            return
        public = replay.get('publicReason') or sandbox.public_reason(raw)
        replay_public = {k: replay.get(k) for k in ('id', 'white', 'black', 'result', 'timeControl', 'frames')}
        replay_public.update(reason=public, rulesVersion=RULES_VERSION)
        private = {k: replay.get(k) for k in ('privateDiagnostics', 'studentReports', 'protocol', 'warnings',
                                              'failedSide', 'oom', 'sandbox')}
        private['rawReason'] = raw
        write_json(os.path.join(core.GAMES_DIR, f'{game_id}.json'), replay_public)
        write_json(os.path.join(core.GAMES_DIR, f'{game_id}.private.json'), private)
        self.store.record_result(game_id, result, public, plies, replay.get('failedSide'), raw_reason=raw)
        summary = f'{result}: {public}; {plies} plies'
        self.store.finish_job(job_id, 'completed', logs=summary, attempt_logs=self._attempt_entry(attempt, w, summary))
        self.changed()

    def _recover_game(self, game):
        """After an unexpected error while playing or recording a game: queue it again (at most MAX_RETRIES times,
        then void it), so that it never stays "playing"."""
        row = self.store.one('SELECT state, retries, job_id FROM games WHERE id=?', (game['id'],))
        if row is None or row['state'] != 'playing':
            return
        retries = (row['retries'] or 0) + 1
        job_id = row['job_id'] or f'match-{game["id"]}'
        if retries > MAX_RETRIES:
            self.store.run("UPDATE games SET state='void', result='*', reason='Infrastructure failure', "
                           "raw_reason='Infrastructure failure', retries=? WHERE id=? AND state='playing'",
                           (retries, game['id']))
            self.store.finish_job(job_id, 'failed', logs='Infrastructure failure')
        else:
            self.store.run("UPDATE games SET state='queued', retries=? WHERE id=? AND state='playing'",
                           (retries, game['id']))
            self.store.set_job(job_id, state='queued', stage=None, lease_expires_at=None)
        self.changed()

    def finish_pending_activations(self):
        """At start: a version that validated just before the arena stopped, and whose upload asked for automatic
        activation, is activated now, unless its team activated a version after it validated."""
        for s in self.store.q("SELECT id, team, reviewed_at FROM submissions WHERE status='validated' "
                              "AND auto_activate=1 ORDER BY version"):
            active = self.store.active_submission(s['team'])
            if active is None or (iso_to_ts(s['reviewed_at']) or 0) > (iso_to_ts(active['activated_at']) or 0):
                self.store.activate_if_pending(s['id'])
            else:                                      # an older version, or one the team replaced by hand
                self.store.run('UPDATE submissions SET auto_activate=0 WHERE id=?', (s['id'],))

    def reconcile_jobs(self):
        """At start: a job whose game or build already has its final state is finished accordingly (the arena may
        have stopped between the two updates)."""
        for job in self.store.q("SELECT j.id AS id, g.state AS state FROM jobs j JOIN games g ON g.id=j.game "
                                "WHERE j.kind='match' AND j.state IN ('queued', 'leased') AND g.state IN "
                                "('done', 'void')"):
            self.store.finish_job(job['id'], 'completed' if job['state'] == 'done' else 'failed',
                                  logs='Finished before the arena stopped.')
        for job in self.store.q("SELECT j.id AS id, s.status AS status FROM jobs j JOIN submissions s "
                                "ON s.id=j.submission WHERE j.kind='build' AND j.state IN ('queued', 'leased') "
                                "AND s.status IN ('validated', 'active', 'rejected', 'retired', 'cancelled')"):
            state = {'rejected': 'failed', 'cancelled': 'cancelled', 'retired': 'cancelled'}.get(job['status'],
                                                                                              'completed')
            self.store.finish_job(job['id'], state, logs='Finished before the arena stopped.')

    # --- jobs ---------------------------------------------------------------------------------------------
    def _begin(self, w, job_id, kind, stage, participants):
        now = time.time()
        w.job = {'id': job_id, 'kind': kind, 'stage': stage, 'participants': participants, 'startedAt': int(now),
                 'stageStartedAt': int(now)}
        w.last_seen = w.renewed = now

    def _stage(self, w, job_id, stage):
        now = time.time()
        self.store.set_job(job_id, stage=stage, stage_started_at=now, lease_expires_at=now + LEASE_SECONDS)
        if w.job is not None:
            w.job.update(stage=stage, stageStartedAt=int(now))
        w.last_seen = w.renewed = now

    def _end(self, w):
        w.job = None
        w.last_seen = time.time()

    def _heartbeat(self, w, job_id=None):
        now = time.time()
        w.last_seen = now
        if job_id and now - w.renewed >= SAMPLE_SECONDS:
            w.renewed = now
            self.store.set_job(job_id, lease_expires_at=now + LEASE_SECONDS)

    def _attempt_entry(self, attempt, w, text):
        now = time.time()
        return {'attempt': attempt, 'workerId': w.id, 'receivedAt': now_iso(now),
                'expiresAt': now_iso(now + RETENTION_DAYS * 86400), 'logs': text}

    def _requeue_job(self, job_id, entry):
        """Back to the queue after an attempt that did not finish, keeping the attempt's log."""
        job = self.store.one('SELECT attempt_logs FROM jobs WHERE id=?', (job_id,))
        items = json.loads(job['attempt_logs']) if job else []
        items.append(entry)
        self.store.set_job(job_id, state='queued', stage=None, lease_expires_at=None, attempt_logs=json.dumps(items))

    # --- telemetry ----------------------------------------------------------------------------------------
    def sample_workers(self):
        """Record each worker's CPU use (percent of one hardware thread: up to 400 for a slot of 4) and memory use
        (as the staff dashboard defines it: percent of the running sandboxes' combined memory limits), from the
        worker's cgroup when systemd is available, else from /proc/stat for the slot's CPUs and the machine's
        memory."""
        now = time.time()
        total, available = sandbox.meminfo()
        limit = size_bytes(self.sandbox.memory)
        for w in self.pool:
            stats = self.sandbox.worker_stats(w.name)
            if stats is not None:
                mark = ('cgroup', now, stats[0])
                running = running_sandboxes(w.job)
                memory = 100.0 * stats[1] / (running * limit) if running else 0.0
            else:
                busy, ticks = sandbox.cpu_ticks(w.cpus)
                mark = ('proc', busy, ticks)
                memory = 100.0 * (total - available) / total if total else 0.0
            prev, w.mark = w.mark, mark
            if prev is None or prev[0] != mark[0]:
                continue
            if mark[0] == 'cgroup':
                elapsed = mark[1] - prev[1]
                cpu = 100.0 * (mark[2] - prev[2]) / elapsed if elapsed > 0 else 0.0
            else:
                ticks = mark[2] - prev[2]
                cpu = 100.0 * len(w.cpus) * (mark[1] - prev[1]) / ticks if ticks > 0 else 0.0
            self.store.add_sample('worker', w.id, {'cpuPercent': round(max(0.0, cpu), 1),
                                                   'memoryPercent': round(memory, 1)}, at=now)

    def sample_disk(self):
        self.store.add_sample('disk', 'data', data_bytes(core.DATA, skip=[core.RUNTIME_DIR]),
                              keep_seconds=180 * 86400)    # the dashboard shows up to 180 days

    def telemetry(self):
        next_disk = 0.0
        while True:
            try:
                self.sample_workers()
                if time.time() >= next_disk:
                    next_disk = time.time() + DISK_SECONDS
                    self.sample_disk()
            except Exception:
                traceback.print_exc()
            if self.stop.wait(SAMPLE_SECONDS):
                return

    # --- threads ----------------------------------------------------------------------------------------
    def worker(self, w):
        while not self.stop.is_set():
            w.last_seen = time.time()
            try:
                sub_id = self.claim_build()
                if sub_id:
                    self.process_build(sub_id, w)
                    continue
                game = self.claim_game()
                if game is None:
                    self.stop.wait(2)
                    continue
                try:
                    self.play(game, w)
                except Exception:
                    traceback.print_exc()
                    self._recover_game(game)
            except Exception:
                traceback.print_exc()
                self.stop.wait(2)

    def start(self):
        """Start one worker per CPU slot, and the telemetry. Leftovers of an earlier run are swept away; games and
        builds that were running when the arena stopped are queued again."""
        self.started_at = time.time()
        self.sandbox.sweep()
        self.store.run("UPDATE games SET state='queued' WHERE state='playing'")
        self.store.run("UPDATE submissions SET status='queued' WHERE status='building'")
        self.store.run("UPDATE jobs SET state='queued', stage=NULL, lease_expires_at=NULL WHERE state='leased'")
        self.reconcile_jobs()
        self.finish_pending_activations()
        shutil.rmtree(os.path.join(core.DATA, 'tmp'), ignore_errors=True)
        for w in self.pool:
            self.sandbox.start_worker(w.name)
            t = threading.Thread(target=self.worker, args=(w,), daemon=True, name=w.id)
            t.start()
            self.threads.append(t)
        t = threading.Thread(target=self.telemetry, daemon=True, name='league-telemetry')
        t.start()
        self.threads.append(t)

    def shutdown(self, wait=30):
        """Stop the workers: running games and builds stop cleanly and run again at the next start."""
        self.stop.set()
        deadline = time.time() + wait
        for t in self.threads:
            t.join(timeout=max(0.1, deadline - time.time()))
        self.sandbox.sweep()
