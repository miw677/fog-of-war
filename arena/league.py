"""Home arena league: players, builds, validation, matchmaking and rated games.

It follows the course arena's rules: every team starts at 1500 Elo and each rated game moves
its rating by at most K=8; the course baseline stays at 1000. Matchmaking picks the first team
uniformly at random and then favours opponents with a similar rating; each pair plays both
colours. Games use the course referee (referee.py), so the rules are the arena's rules.
Uploaded bots are built and then tested against the baseline in both colours, as in the arena.

This is not a sandbox: bots run as normal processes on your computer. Run only code you trust.
"""
import json
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import zipfile

from core import (ARENA, BOTS_DIR, GAMES_DIR, MUSEUM, UPLOADS_DIR, Store, new_game_id, now_iso,
                  read_json, sha256_file, write_json)

REFEREE = os.path.join(ARENA, 'referee.py')
STARTER = os.path.join(ARENA, 'starter')
CONFIG = os.environ.get('FOW_ARENA_CONFIG', os.path.join(ARENA, 'players.json'))
BUILD_TIMEOUT = 300                # seconds, as in the arena
MAX_ZIP_BYTES = 128 * 1024 * 1024  # upload limits of the arena
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_ENTRIES = 10000
RULES_VERSION = 'fow-v1'


def bot_env():
    """Bots run with the same Python as the arena (it needs chess, numpy and onnxruntime)."""
    env = dict(os.environ)
    env['PATH'] = os.path.dirname(sys.executable) + os.pathsep + env.get('PATH', '')
    return env


def load_config():
    cfg = read_json(CONFIG)
    if cfg is None:
        raise SystemExit(f'cannot read {CONFIG}')
    return cfg


def source_folder(source):
    """A player's source: 'museum:justin_v35', 'starter:baseline' or 'dir:<path relative to the museum>'."""
    kind, _, rest = source.partition(':')
    if kind == 'museum':
        return os.path.join(MUSEUM, 'versions', rest)
    if kind == 'starter':
        return os.path.join(STARTER, rest)
    if kind == 'dir':
        return os.path.join(MUSEUM, rest)
    raise ValueError(f'unknown source {source!r}')


def copy_bot(src, dest):
    """Copy a bot folder, without build products."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.so', '*.o', '*.bin',
                                                             'test_*.py'))


def safe_extract(zip_path, dest):
    """Extract an uploaded ZIP with the arena's limits; a single enclosing folder is accepted."""
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) > MAX_ENTRIES:
            raise ValueError(f'more than {MAX_ENTRIES} entries')
        if sum(i.file_size for i in infos) > MAX_EXPANDED_BYTES:
            raise ValueError('expands to more than 512 MiB')
        names = [i.filename for i in infos]
        top = {n.split('/')[0] for n in names}
        strip = (top.pop() + '/') if len(top) == 1 and all('/' in n for n in names) else ''
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f'symlinks are not accepted: {info.filename}')
            rel = info.filename[len(strip):]
            target = os.path.realpath(os.path.join(dest, rel))
            if not target.startswith(os.path.realpath(dest) + os.sep):
                raise ValueError(f'unsafe path: {info.filename}')
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, 'wb') as out:
                shutil.copyfileobj(src, out)
    if not os.path.isfile(os.path.join(dest, 'run.sh')):
        raise ValueError('run.sh must be at the archive root')


def build(folder, log):
    """Run build.sh (if any) with the arena's 5-minute limit. Returns True if the build passed."""
    if not os.path.isfile(os.path.join(folder, 'build.sh')):
        log.append('No build.sh; nothing to build.')
        return True
    log.append('$ bash build.sh')
    try:
        p = subprocess.run(['bash', 'build.sh'], cwd=folder, env=bot_env(), capture_output=True, text=True,
                           timeout=BUILD_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        log.append((exc.stdout or '') + (exc.stderr or '') if isinstance(exc.stdout, str) else '')
        log.append(f'Build timed out after {BUILD_TIMEOUT} seconds.')
        return False
    log.append((p.stdout + p.stderr).strip()[-20000:])
    log.append(f'build.sh exited with code {p.returncode}.')
    return p.returncode == 0


def run_referee(game_id, white_dir, black_dir, white_name, black_name, base, increment, out_path, cancel=None):
    """Play one game with the course referee; returns its replay dict (or None if it could not run)."""
    def cmd(folder):
        return 'bash ' + shlex.quote(os.path.join(folder, 'run.sh'))
    args = [sys.executable, REFEREE, '--trusted-local', '--white', cmd(white_dir), '--black', cmd(black_dir),
            '--base-time', str(base), '--increment', str(increment), '--id', game_id,
            '--white-name', white_name, '--black-name', black_name, '--max-plies', '1000', '--output', out_path]
    proc = subprocess.Popen(args, env=bot_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            # SIGINT lets the referee run its cleanup, which stops both bots (each bot runs in its own
            # process group, so killing the referee alone would leave them running)
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return None
        time.sleep(0.5)
    return read_json(out_path)


class League:
    def __init__(self, store: Store, workers=None, base=None, increment=None):
        cfg = load_config()
        self.store = store
        tc = cfg.get('time_control', {})
        self.base = float(base if base is not None else tc.get('base', 180))
        self.increment = float(increment if increment is not None else tc.get('increment', 2))
        self.workers = int(workers if workers is not None else cfg.get('workers', 2))
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.threads = []
        self.cancels = {}           # submission id -> Event (cancel build/test)
        self.listeners = []         # callables, told when data changes (live updates)
        self.jobs = []              # submission ids waiting for build/test
        self.jobs_lock = threading.Lock()

    # --- notifications ----------------------------------------------------------------------------------
    def changed(self):
        for fn in list(self.listeners):
            try:
                fn()
            except Exception:
                pass

    # --- players ----------------------------------------------------------------------------------------
    def setup_players(self, validate=False):
        """Create the configured teams and build their bots (once)."""
        cfg = load_config()
        for entry in cfg['teams']:
            if not entry.get('enabled', True):
                continue
            team = self.store.team_by_name(entry['name'])
            if team is None:
                team_id = self.store.add_team(entry['name'], staff=entry.get('staff', False),
                                              external=entry.get('external', False),
                                              fixed_rating=entry.get('fixed_rating'), team_id=entry.get('id'),
                                              notes=entry.get('notes', []))
                team = self.store.team(team_id)
            if self.store.submissions(team['id']):
                continue
            src = source_folder(entry['source'])
            sub_id, version = self.store.add_submission(team['id'], entry['source'], status='building')
            folder = os.path.join(BOTS_DIR, team['id'], f'v{version}')
            copy_bot(src, folder)
            self.store.set_submission(sub_id, folder=folder)
            log = [f'{now_iso()} copied {entry["source"]}']
            ok = build(folder, log)
            print(f'{entry["name"]}: build {"ok" if ok else "FAILED"}')
            if not ok:
                self.store.set_submission(sub_id, status='rejected', status_message='The build failed.',
                                          logs='\n'.join(log))
                continue
            self.store.set_submission(sub_id, status='validated', logs='\n'.join(log))
            if validate and not entry.get('fixed_rating'):
                self.validate(sub_id)
            else:
                self.store.activate(sub_id)

    def baseline_folder(self):
        row = self.store.one("SELECT s.folder FROM submissions s JOIN teams t ON s.team=t.id "
                             "WHERE t.fixed_rating IS NOT NULL AND s.status='active' LIMIT 1")
        return row['folder'] if row else None

    # --- uploads ----------------------------------------------------------------------------------------
    def upload(self, team_id, zip_bytes, auto_activate):
        if not zip_bytes or len(zip_bytes) > MAX_ZIP_BYTES:
            raise ValueError('Choose a nonempty .zip file no larger than 128 MiB.')
        sub_id, version = self.store.add_submission(team_id, 'upload', auto_activate=auto_activate)
        os.makedirs(UPLOADS_DIR, exist_ok=True)
        zip_path = os.path.join(UPLOADS_DIR, f'{sub_id}.zip')
        with open(zip_path, 'wb') as f:
            f.write(zip_bytes)
        self.store.set_submission(sub_id, source_sha256=sha256_file(zip_path))
        with self.jobs_lock:
            self.jobs.append(sub_id)
        self.changed()
        return sub_id, version

    def cancel(self, sub_id):
        sub = self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
        if sub is None or sub['status'] not in ('queued', 'building'):
            return False
        with self.jobs_lock:
            if sub_id in self.jobs:
                self.jobs.remove(sub_id)
        event = self.cancels.get(sub_id)
        if event:
            event.set()
        self.store.set_submission(sub_id, status='cancelled', status_message='Cancelled by the team.')
        self.changed()
        return True

    def process_upload(self, sub_id):
        sub = self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
        if sub is None or sub['status'] != 'queued':
            return
        cancel = self.cancels.setdefault(sub_id, threading.Event())
        self.store.set_submission(sub_id, status='building')
        self.changed()
        folder = os.path.join(BOTS_DIR, sub['team'], f'v{sub["version"]}')
        log = [f'{now_iso()} received archive (sha256 {sub["source_sha256"]})']
        try:
            if os.path.exists(folder):
                shutil.rmtree(folder)
            os.makedirs(folder)
            safe_extract(os.path.join(UPLOADS_DIR, f'{sub_id}.zip'), folder)
            self.store.set_submission(sub_id, folder=folder)
            if cancel.is_set():
                return
            if not build(folder, log):
                self.store.set_submission(sub_id, status='rejected', status_message='The build failed.',
                                          logs='\n'.join(log))
                return
            self.store.set_submission(sub_id, status='building', logs='\n'.join(log))
            if cancel.is_set():
                return
            self.validate(sub_id, log=log, cancel=cancel)
        except Exception as exc:
            log.append(f'Error: {exc}')
            self.store.set_submission(sub_id, status='rejected', status_message=str(exc), logs='\n'.join(log))
        finally:
            self.cancels.pop(sub_id, None)
            self.changed()

    def validate(self, sub_id, log=None, cancel=None):
        """Test games against the baseline in both colours. They are not rated."""
        sub = self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
        team = self.store.team(sub['team'])
        log = log if log is not None else [sub['logs']]
        baseline = self.baseline_folder()
        if baseline is None:
            log.append('No baseline is configured; validation skipped.')
            self.store.set_submission(sub_id, status='validated', logs='\n'.join(log))
            self._maybe_activate(sub_id)
            return
        reports, warnings, failed = [], [], None
        for side in ('white', 'black'):
            game_id = new_game_id()
            out = os.path.join(GAMES_DIR, 'validation', f'{game_id}.json')
            os.makedirs(os.path.dirname(out), exist_ok=True)
            white_dir, black_dir = (sub['folder'], baseline) if side == 'white' else (baseline, sub['folder'])
            names = (team['name'], 'baseline.py') if side == 'white' else ('baseline.py', team['name'])
            log.append(f'{now_iso()} test game as {side} against the baseline ({game_id})')
            replay = run_referee(game_id, white_dir, black_dir, *names, self.base, self.increment, out, cancel)
            if replay is None:
                return
            log.append(f'  {replay.get("result")}: {replay.get("reason")}; {len(replay.get("frames", [])) - 1} plies')
            for w in replay.get('warnings', []):
                if w.get('side') == side:
                    warnings.append({'side': side, 'code': w.get('code')})
            if replay.get('failedSide') == side:
                reason = replay.get('reason', '')
                if reason == 'Time forfeit':
                    warnings.append({'side': side, 'code': 'time_limit'})
                else:
                    failed = reason
                    reports += replay.get('studentReports', [])
        if failed:
            self.store.set_submission(sub_id, status='rejected', status_message=f'Validation failed: {failed}',
                                      logs='\n'.join(log), reports=json.dumps(reports))
            return
        log.append('Validation passed.')
        self.store.set_submission(sub_id, status='validated', logs='\n'.join(log), warnings=json.dumps(warnings))
        self._maybe_activate(sub_id)

    def _maybe_activate(self, sub_id):
        sub = self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
        if sub['auto_activate'] or self.store.active_submission(sub['team']) is None:
            self.store.activate(sub_id)

    # --- matchmaking ------------------------------------------------------------------------------------
    def active_teams(self):
        return self.store.q("SELECT t.*, s.id AS sub_id, s.folder AS folder, s.version AS version FROM teams t "
                            "JOIN submissions s ON s.team=t.id AND s.status='active'")

    def make_pairing(self):
        teams = self.active_teams()
        if len(teams) < 2:
            return False
        a = random.choice(teams)
        others = [t for t in teams if t['id'] != a['id']]
        weights = [math.exp(-((t['rating'] - a['rating']) / 200.0) ** 2) + 0.02 for t in others]
        b = random.choices(others, weights=weights)[0]
        for white, black in ((a, b), (b, a)):
            self.store.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, state, base, increment) '
                           'VALUES(?,?,?,?,?,?,?,?,?)',
                           (new_game_id(), self.store.next_seq(), white['id'], black['id'], white['sub_id'],
                            black['sub_id'], 'queued', self.base, self.increment))
        return True

    def claim_game(self):
        while True:
            row = self.store.one("SELECT id FROM games WHERE state='queued' ORDER BY seq LIMIT 1")
            if row is None:
                if not self.make_pairing():
                    return None
                continue
            cur = self.store.run("UPDATE games SET state='playing', started_at=? WHERE id=? AND state='queued'",
                                 (now_iso(), row['id']))
            if cur.rowcount == 1:
                self.changed()
                return self.store.one('SELECT * FROM games WHERE id=?', (row['id'],))

    def play(self, game):
        ws = self.store.one('SELECT * FROM submissions WHERE id=?', (game['white_sub'],))
        bs = self.store.one('SELECT * FROM submissions WHERE id=?', (game['black_sub'],))
        wt, bt = self.store.team(game['white']), self.store.team(game['black'])
        tmp = os.path.join(GAMES_DIR, f'{game["id"]}.referee.json')
        replay = run_referee(game['id'], ws['folder'], bs['folder'], wt['name'], bt['name'],
                             game['base'], game['increment'], tmp, self.stop)
        if replay is None:
            self.store.run("UPDATE games SET state='queued' WHERE id=?", (game['id'],))
            return
        public = {k: replay[k] for k in ('id', 'white', 'black', 'result', 'reason', 'timeControl', 'frames')}
        public['rulesVersion'] = RULES_VERSION
        private = {k: replay.get(k) for k in ('privateDiagnostics', 'studentReports', 'protocol', 'warnings',
                                               'failedSide')}
        write_json(os.path.join(GAMES_DIR, f'{game["id"]}.json'), public)
        write_json(os.path.join(GAMES_DIR, f'{game["id"]}.private.json'), private)
        os.remove(tmp)
        self.store.record_result(game['id'], replay['result'], replay['reason'], len(replay['frames']) - 1,
                                 replay.get('failedSide'))
        self.changed()

    # --- threads ----------------------------------------------------------------------------------------
    def worker(self, index):
        while not self.stop.is_set():
            try:
                job = None
                with self.jobs_lock:
                    if self.jobs and index == 0:
                        job = self.jobs.pop(0)
                if job:
                    self.process_upload(job)
                    continue
                if self.paused.is_set():
                    time.sleep(1)
                    continue
                game = self.claim_game()
                if game is None:
                    time.sleep(2)
                    continue
                self.play(game)
            except Exception:
                traceback.print_exc()
                time.sleep(2)

    def start(self):
        # games that were running when the arena stopped are played again
        self.store.run("UPDATE games SET state='queued' WHERE state='playing'")
        for sub in self.store.q("SELECT id FROM submissions WHERE status IN ('queued', 'building') AND source='upload'"):
            self.store.set_submission(sub['id'], status='queued')
            self.jobs.append(sub['id'])
        for i in range(max(1, self.workers)):
            t = threading.Thread(target=self.worker, args=(i,), daemon=True, name=f'league-{i}')
            t.start()
            self.threads.append(t)

    def shutdown(self, wait=30):
        """Stop the workers; running games are stopped cleanly and played again at the next start."""
        self.stop.set()
        for event in list(self.cancels.values()):
            event.set()
        deadline = time.time() + wait
        for t in self.threads:
            t.join(timeout=max(0.1, deadline - time.time()))
