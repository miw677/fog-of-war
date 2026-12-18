"""Tests of the home arena's runtime: the sandbox, games, builds, validation and the league's rules.

    python3 -m unittest discover -s arena/tests -v        (from the museum folder; or: python3 arena/tests/test_runtime.py)

They use a throwaway data folder (under ~/.cache, deleted at the end) and the course runtime (FOW_ARENA_RUNTIME,
default arena/data/runtime; install it with python3 arena/setup_runtime.py). A test that needs something this machine
lacks (systemd user scopes, Landlock, unshare, the runtime, torch, rustc with a cc linker) is skipped with the reason.
At most two games run at a time. The whole file takes a few minutes.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)
PROBE = os.path.join(HERE, 'bots', 'probe')
STARTER_ZIP = os.path.join(ARENA, 'web', 'starter', 'starter.zip')
CACHE = os.path.join(os.path.expanduser('~'), '.cache')
os.makedirs(CACHE, exist_ok=True)
ROOT = tempfile.mkdtemp(prefix='fow-arena-tests-', dir=CACHE)     # not under /tmp: bots may write there
RUNTIME_DIR = os.environ.get('FOW_ARENA_RUNTIME') or os.path.join(ARENA, 'data', 'runtime')
sys.path.insert(0, ARENA)

import core  # noqa: E402
import league  # noqa: E402
import sandbox  # noqa: E402

PATCHED = ('DATA', 'DB_PATH', 'GAMES_DIR', 'BOTS_DIR', 'UPLOADS_DIR', 'RUNTIME_DIR')
SAVED = {name: getattr(core, name) for name in PATCHED}, os.environ.get('FOW_ARENA_CONFIG')
RUNTIME = sandbox.load_runtime(RUNTIME_DIR)
FEATURES = sandbox.detect(RUNTIME['python'])
SLOTS = sandbox.cpu_slots()
CAN_PLAY = subprocess.run([RUNTIME['python'], '-c', 'import chess'], capture_output=True).returncode == 0
BOT_PATH = os.pathsep.join(RUNTIME['path'] + sandbox.STANDARD_PATH)
NEEDS_GAMES = unittest.skipUnless(CAN_PLAY, 'needs a Python with python-chess: install the course runtime '
                                            '(python3 arena/setup_runtime.py)')


def tearDownModule():
    shutil.rmtree(ROOT, ignore_errors=True)
    for name, value in SAVED[0].items():               # leave core as other test modules expect it
        setattr(core, name, value)
    if SAVED[1] is None:
        os.environ.pop('FOW_ARENA_CONFIG', None)
    else:
        os.environ['FOW_ARENA_CONFIG'] = SAVED[1]


def use_data(name, teams=(), time_control=None):
    """A fresh data folder and players.json for one test class; returns its Store."""
    folder = os.path.join(ROOT, name)
    core.RUNTIME_DIR = RUNTIME_DIR
    core.DATA = os.path.join(folder, 'data')
    core.DB_PATH = os.path.join(core.DATA, 'arena.db')
    core.GAMES_DIR = os.path.join(core.DATA, 'games')
    core.BOTS_DIR = os.path.join(core.DATA, 'bots')
    core.UPLOADS_DIR = os.path.join(core.DATA, 'uploads')
    config = os.path.join(folder, 'players.json')
    os.makedirs(folder, exist_ok=True)
    with open(config, 'w') as f:
        json.dump({'time_control': time_control or {'base': 180, 'increment': 2}, 'teams': list(teams)}, f)
    os.environ['FOW_ARENA_CONFIG'] = config
    return core.Store(core.DB_PATH)


BASELINE = {'name': 'baseline.py', 'id': 'baseline', 'source': 'starter:baseline', 'staff': True,
            'fixed_rating': 1000, 'notes': ['(baseline.py provided in the starting kit)']}


def zip_files(files, top=''):
    """A ZIP in memory from {name: text or bytes}, optionally inside one enclosing folder."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(top + name, data)
    return buf.getvalue()


def starter_files(kind):
    """The files of one course starter (starters/<kind>/ in the starter kit)."""
    with zipfile.ZipFile(STARTER_ZIP) as z:
        prefix = f'starters/{kind}/'
        return {i.filename[len(prefix):]: z.read(i) for i in z.infolist()
                if i.filename.startswith(prefix) and not i.is_dir()}


def probe_bundle(name, config):
    path = os.path.join(ROOT, 'bundles', name)
    shutil.rmtree(path, ignore_errors=True)
    shutil.copytree(PROBE, path)
    with open(os.path.join(path, 'probe_config.json'), 'w') as f:
        json.dump(config, f)
    return path


def play(box, white, black, base=30, increment=0.5, slot=0):
    """One game through match.py (as the league plays it); returns the replay."""
    out = os.path.join(ROOT, f'replay-{time.monotonic_ns()}.json')
    spec_path = out + '.spec'
    with open(spec_path, 'w') as f:
        json.dump({'white': {'bundle': white, 'name': 'White'}, 'black': {'bundle': black, 'name': 'Black'},
                   'base': base, 'increment': increment, 'cpus': SLOTS[slot % len(SLOTS)], 'worker': 'w0',
                   'sandbox': box.spec(), 'output': out}, f)
    subprocess.run([box.python, os.path.join(ARENA, 'match.py'), '--spec', spec_path], check=True, timeout=600)
    with open(out) as f:
        return json.load(f)


def reports(replay, side):
    """The probe's "[probe] {...}" stderr lines of one side, merged."""
    merged = {}
    for line in (replay.get('privateDiagnostics') or {}).get(side, '').splitlines():
        if line.startswith('[probe] '):
            merged.update(json.loads(line[len('[probe] '):]))
    return merged


def units(instance):
    out = subprocess.run(['systemctl', '--user', 'list-units', f'fow-{instance}-*', '--all', '--no-legend'],
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def wait_for(predicate, timeout, step=1.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(step)
    return predicate()


class RulesTest(unittest.TestCase):
    """Pure functions: reasons, matchmaking weights, CPU slots, ZIP checks, the log format."""

    def test_public_reason(self):
        pr = sandbox.public_reason
        self.assertEqual(pr('Illegal move: e2e5'), 'Illegal move')
        self.assertEqual(pr('Bot exited'), 'Bot stopped responding')
        self.assertEqual(pr('Bot input pipe closed'), 'Bot stopped responding')
        self.assertEqual(pr('Invalid output or closed pipe'), 'Bot stopped responding')
        self.assertEqual(pr('Bot exited', oom=True), 'Memory limit exceeded')
        self.assertEqual(pr('Time forfeit'), 'Time forfeit')
        self.assertEqual(pr('King capturable'), 'King capturable')

    def test_opponent_weight(self):
        self.assertAlmostEqual(league.opponent_weight(0), 1.05)
        self.assertAlmostEqual(league.opponent_weight(400), 0.36788 + 0.05, places=4)
        self.assertAlmostEqual(league.opponent_weight(-400), league.opponent_weight(400))
        self.assertAlmostEqual(league.opponent_weight(3000), 0.05, places=6)

    def test_cpu_slots_follow_the_topology(self):
        allowed = set(os.sched_getaffinity(0))
        seen = set()
        for slot in SLOTS:
            self.assertTrue(set(slot) <= allowed)
            self.assertFalse(seen & set(slot))
            seen |= set(slot)
            cores = set()
            for cpu in slot:
                topology = f'/sys/devices/system/cpu/cpu{cpu}/topology'
                if os.path.exists(f'{topology}/core_id'):
                    with open(f'{topology}/core_id') as a, open(f'{topology}/physical_package_id') as b:
                        cores.add((a.read().strip(), b.read().strip()))
            if len(SLOTS) > 1 or len(cores) >= 2:
                self.assertEqual(len(cores), 2, f'slot {slot} should hold 2 physical cores')
        print(f'\n  CPU slots: {SLOTS}')

    def test_environment(self):
        env = sandbox.environment('/w', '/w/tmp', ['/rt/bin'], '/rt/ort', 4)
        self.assertEqual(env['PATH'], '/rt/bin:/usr/local/bin:/usr/bin:/bin')
        self.assertEqual((env['HOME'], env['TMPDIR'], env['CARGO_HOME']), ('/w', '/w/tmp', '/w/.cargo'))
        self.assertEqual(env['CPLUS_INCLUDE_PATH'], '/rt/ort/include')
        self.assertEqual(env['LD_LIBRARY_PATH'], '/rt/ort/lib')
        self.assertEqual((env['OMP_NUM_THREADS'], env['PYTHON_CPU_COUNT']), ('1', '4'))
        self.assertNotIn('PYTHONPATH', env)

    def test_inspect_zip(self):
        ok = league.inspect_zip(zip_files({'run.sh': 'exec true\n', 'bot.py': ''}))
        self.assertEqual((ok['entries'], ok['root']), (2, ''))
        self.assertEqual(league.inspect_zip(zip_files({'run.sh': '', 'a/b.py': ''}, top='mybot/'))['root'], 'mybot')
        for data, status, text in [
                (b'not a zip', 400, 'not a valid ZIP'),
                (zip_files({'bot.py': ''}), 400, 'run.sh'),
                (zip_files({'run.sh': '', '../evil': ''}), 400, 'Unsafe path'),
                (zip_files({'a/run.sh': '', 'b/x': ''}), 400, 'run.sh')]:
            with self.assertRaises(league.UploadError) as caught:
                league.inspect_zip(data)
            self.assertEqual(caught.exception.status, status)
            self.assertIn(text, caught.exception.message)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as out:
            out.writestr('run.sh', '')
            link = zipfile.ZipInfo('link')
            link.external_attr = 0o120777 << 16
            out.writestr(link, 'run.sh')
        with self.assertRaises(league.UploadError) as caught:
            league.inspect_zip(buf.getvalue())
        self.assertIn('Symlinks', caught.exception.message)
        saved = league.MAX_ENTRIES, league.MAX_EXPANDED_BYTES
        try:
            league.MAX_ENTRIES = 3
            with self.assertRaises(league.UploadError):
                league.inspect_zip(zip_files({'run.sh': '', 'a': '', 'b': '', 'c': ''}))
            league.MAX_ENTRIES, league.MAX_EXPANDED_BYTES = saved[0], 10
            with self.assertRaises(league.UploadError):
                league.inspect_zip(zip_files({'run.sh': 'x' * 11}))
        finally:
            league.MAX_ENTRIES, league.MAX_EXPANDED_BYTES = saved

    def test_build_log_format(self):
        log = league.BuildLog()
        self.assertEqual(log.text(), '')
        log.build = core.redact_paths('compiling /home/someone/bot.cpp\n')
        log.preflight.append('\nPreflight white: 1-0, King capturable, 40 plies\n' + core.redact_paths('a\nb\n'))
        log.preflight.append('\nPreflight black: 0-1, King capturable, 69 plies\n' + core.redact_paths('c\n'))
        self.assertEqual(log.text(), 'compiling [path or address omitted]\n[internal diagnostic omitted]\n\n'
                                     'Preflight white: 1-0, King capturable, 40 plies\na\nb\n\n'
                                     'Preflight black: 0-1, King capturable, 69 plies\nc')

    def test_artifact_digest_is_deterministic(self):
        folder = os.path.join(ROOT, 'artifact')
        os.makedirs(os.path.join(folder, 'sub'), exist_ok=True)
        for name in ('run.sh', 'sub/model.bin'):
            with open(os.path.join(folder, name), 'w') as f:
                f.write('data ' * 100)
        first = league.artifact_digest(folder)
        os.utime(os.path.join(folder, 'run.sh'), (1, 1))
        self.assertEqual(league.artifact_digest(folder), first)
        self.assertLess(first[0], 500)               # compressed, like the course arena's artifactBytes


@NEEDS_GAMES
class SandboxGameTest(unittest.TestCase):
    """A game between two probe bots: what each bot can do inside its sandbox."""

    @classmethod
    def setUpClass(cls):
        use_data('sandbox')
        cls.box = sandbox.Sandbox(runtime=RUNTIME, features=FEATURES, instance='test' + os.urandom(3).hex())
        cls.outside = os.path.join(ROOT, 'outside.txt')
        white = probe_bundle('white', {'ponder': True, 'think': 0.05, 'spawn': 80, 'outside': cls.outside})
        black = probe_bundle('black', {'think': 0.2})
        started = time.monotonic()
        cls.replay = play(cls.box, white, black)
        cls.seconds = time.monotonic() - started
        cls.white, cls.black = reports(cls.replay, 'white'), reports(cls.replay, 'black')
        print(f'\n  probe game: {cls.replay["result"]} {cls.replay["publicReason"]}, '
              f'{len(cls.replay["frames"]) - 1} plies, {cls.seconds:.1f} s; white: {cls.white}')

    @classmethod
    def tearDownClass(cls):
        cls.box.sweep()

    def test_game_finished_normally(self):
        self.assertIn(self.replay['result'], ('1-0', '0-1', '1/2-1/2'))
        self.assertNotIn('failedSide', self.replay)
        self.assertEqual(self.replay['oom'], {'white': False, 'black': False})

    def test_fresh_workspace_is_the_working_folder(self):
        for side, r in (('white', self.white), ('black', self.black)):
            self.assertTrue(r['cwd'].startswith(self.box.scratch), r['cwd'])
            self.assertTrue(r['cwd'].endswith(f'/{side}/ws'), r['cwd'])
            self.assertEqual(r['games_seen'], 0)
            self.assertEqual(r['write_workspace'], 'ok')
            self.assertEqual(r['write_tmpdir'], 'ok')
            self.assertEqual(r['env']['HOME'], r['cwd'])

    @unittest.skipUnless(FEATURES['affinity'], 'no CPU affinity on this system')
    def test_cpu_affinity_is_the_slot(self):
        self.assertEqual(self.white['affinity'], SLOTS[0])
        self.assertEqual(self.black['affinity'], SLOTS[0])
        self.assertEqual(self.white['cpu_count'], len(SLOTS[0]))

    def test_clean_environment(self):
        env = self.white['env']
        self.assertEqual((env['OMP_NUM_THREADS'], env['OPENBLAS_NUM_THREADS'], env['MKL_NUM_THREADS']), ('1',) * 3)
        self.assertIsNone(env['PYTHONPATH'])
        self.assertEqual(env['PATH'].split(os.pathsep)[:len(RUNTIME['path'])], RUNTIME['path'])

    @unittest.skipUnless(FEATURES['unshare'] or FEATURES['landlock'] >= 4, 'no unshare and no Landlock TCP rules')
    def test_no_network(self):
        for r in (self.white, self.black):
            self.assertNotEqual(r['tcp'], 'ok')
            if FEATURES['unshare']:
                self.assertEqual(r['interfaces'], ['lo'])

    @unittest.skipUnless(FEATURES['landlock'], 'Landlock is not available')
    def test_files_outside_are_read_only(self):
        self.assertEqual(self.white['write_outside'], 'EACCES')
        self.assertFalse(os.path.exists(self.outside))

    @unittest.skipUnless(FEATURES['pids'], 'no process limit (systemd user scopes are not available)')
    def test_process_limit(self):
        self.assertLess(self.white['spawned'], 64)
        self.assertGreater(self.white['spawned'], 40)
        self.assertEqual(self.white['spawn_error'], 'EAGAIN')

    def test_opponent_paused_outside_its_turn(self):
        last = [self.white.get('off_turn_cpu'), self.white.get('off_turn_wall')]
        self.assertIsNotNone(last[0], 'the game ended before the probe reported')
        cpu, wall = last
        print(f'\n  pondering bot: {cpu:.3f} s CPU during {wall:.3f} s of the opponent\'s turns')
        self.assertGreater(wall, 1.0)
        if FEATURES['freezer']:
            self.assertLess(cpu, 0.15 * wall)

    @unittest.skipUnless(FEATURES['memory'], 'no memory limit (systemd user scopes are not available)')
    def test_out_of_memory_is_memory_limit_exceeded(self):
        small = sandbox.Sandbox(runtime=RUNTIME, features=FEATURES, instance=self.box.instance, memory='256M')
        white = probe_bundle('oom', {'oom_at_move': 2, 'oom_mb': 400})
        black = probe_bundle('quiet', {})
        replay = play(small, white, black)
        print(f'\n  OOM game: {replay["result"]}, public "{replay["publicReason"]}", referee "{replay["reason"]}"')
        self.assertEqual(replay['result'], '0-1')
        self.assertEqual(replay['failedSide'], 'white')
        self.assertEqual(replay['publicReason'], 'Memory limit exceeded')
        self.assertEqual(replay['oom'], {'white': True, 'black': False})
        self.assertEqual(replay['studentReports'][0]['code'], 'memory_limit')

    def test_nothing_left_behind(self):
        self.assertEqual([n for n in os.listdir(self.box.scratch)] if os.path.isdir(self.box.scratch) else [], [])
        if FEATURES['systemd']:
            self.assertEqual([u for u in units(self.box.instance) if '-w0-' in u and '.scope' in u], [])

    def test_fallbacks_without_systemd_unshare_landlock(self):
        features = dict(FEATURES, systemd=False, memory=False, swap=False, pids=False, cpu=False, freezer=False,
                        cgroup_kill=False, oom_policy=False, user_cgroup=None, unshare=False, landlock=0)
        box = sandbox.Sandbox(runtime=RUNTIME, features=features, instance=self.box.instance + 'f')
        outside = os.path.join(ROOT, 'fallback-outside.txt')
        white = probe_bundle('fallback-white', {'ponder': True, 'think': 0.05, 'spawn': 70, 'outside': outside})
        black = probe_bundle('fallback-black', {'think': 0.2})
        try:
            replay = play(box, white, black)
        finally:
            box.sweep()
        r = reports(replay, 'white')
        print(f'\n  fallback game: {replay["result"]}, {len(replay["frames"]) - 1} plies; pondering bot '
              f'{r["off_turn_cpu"]:.3f} s CPU in {r["off_turn_wall"]:.3f} s off turn (SIGSTOP); network '
              f'{r["interfaces"]}, outside write {r["write_outside"]}, {r["spawned"]} processes')
        self.assertIn(replay['result'], ('1-0', '0-1', '1/2-1/2'))
        self.assertEqual((r['write_outside'], r['spawned']), ('ok', 70))     # no Landlock, no process limit
        self.assertLess(r['off_turn_cpu'], 0.15 * r['off_turn_wall'])          # paused with SIGSTOP
        self.assertEqual(r['affinity'], SLOTS[0])
        self.assertFalse(os.path.exists(box.scratch))

    @unittest.skipUnless(FEATURES['systemd'], 'needs systemd user scopes')
    def test_sweep_stops_leftovers(self):
        box = self.box
        run = box.run('leftover1', 'w5', SLOTS[0])
        argv, _ = run.command('white', PROBE, ['sleep', '300'])
        proc = subprocess.Popen(argv, start_new_session=True)
        wait_for(lambda: units(box.instance), 10, 0.2)
        box.sweep()
        self.assertEqual(proc.wait(timeout=20) != 0, True)
        self.assertEqual(units(box.instance), [])


@NEEDS_GAMES
class LeagueRulesTest(unittest.TestCase):
    """Upload rules, matchmaking, retirement and telemetry, without running the workers."""

    @classmethod
    def setUpClass(cls):
        cls.store = use_data('rules')
        cls.league = league.League(cls.store, workers=1)

    def team(self, name, rating=1500.0, hidden=False, active=True):
        team_id = self.store.add_team(name, hidden=hidden)
        self.store.run('UPDATE teams SET rating=? WHERE id=?', (rating, team_id))
        if active:
            sub_id, _ = self.store.add_submission(team_id, 'upload', status='validated')
            self.store.activate(sub_id)
        return team_id

    def test_upload_limits(self):
        lg = self.league
        team = self.team('Uploader', active=False)
        data = zip_files(starter_files('python'))
        sub_id, version = lg.upload(team, data, True)
        sub = self.store.submission(sub_id)
        self.assertEqual((version, sub['status'], sub['source_bytes'], sub['source_root']), (1, 'queued', len(data), ''))
        self.assertEqual(sub['expanded_bytes'], sum(len(v) for v in starter_files('python').values()))
        self.assertEqual(sub['job_id'], f'build-{sub_id}')
        with self.assertRaises(league.UploadError) as caught:
            lg.upload(team, data, True)
        self.assertEqual(caught.exception.status, 429)
        self.assertTrue(1 <= caught.exception.retry_after <= 30)
        saved = league.MIN_INTERVAL
        try:
            league.MIN_INTERVAL = 0
            lg.upload(team, data, False)
            with self.assertRaises(league.UploadError) as caught:
                lg.upload(team, data, True)
            self.assertEqual(caught.exception.status, 429)
            self.assertIn('pending', caught.exception.message)
            self.assertIsNone(caught.exception.retry_after)
            self.assertTrue(lg.cancel(sub_id))
            sub = self.store.submission(sub_id)
            self.assertEqual((sub['status'], sub['status_message']), ('cancelled', 'Cancelled by the team.'))
            job = self.store.one('SELECT state FROM jobs WHERE id=?', (f'build-{sub_id}',))
            self.assertEqual(job['state'], 'cancelled')
            self.assertFalse(lg.cancel(sub_id))
            saved_versions = league.MAX_VERSIONS
            league.MAX_VERSIONS = 2
            try:
                with self.assertRaises(league.UploadError) as caught:
                    lg.upload(team, data, True)
                self.assertEqual(caught.exception.status, 409)
            finally:
                league.MAX_VERSIONS = saved_versions
            with self.assertRaises(league.UploadError) as caught:
                lg.upload(team, b'', True)
            self.assertEqual(caught.exception.status, 400)
        finally:
            league.MIN_INTERVAL = saved
            for s in self.store.submissions(team):
                lg.cancel(s['id'])

    def test_clocks(self):
        lg = league.League(self.store, base=20, increment=0.2)
        self.assertEqual((lg.base, lg.increment, lg.validation_base, lg.validation_increment), (20, 0.2, 180, 2))
        lg = league.League(self.store, speed_scale=9)
        self.assertAlmostEqual(lg.base, 20)
        self.assertAlmostEqual(lg.increment, 2 / 9)
        self.assertAlmostEqual(lg.validation_base, 20)
        self.assertEqual(len(lg.pool), len(SLOTS))                   # one worker per CPU slot by default

    def test_deadline_and_pause_close_uploads(self):
        lg = self.league
        self.store.run("UPDATE submissions SET status='validated' WHERE status='active'")
        self.store.run("UPDATE games SET state='void' WHERE state='queued'")
        team = self.team('Late')
        self.team('Later')
        lg.ends_at = int(time.time()) - 1
        try:
            self.assertFalse(lg.scheduling_open())
            with self.assertRaises(league.UploadError) as caught:
                lg.upload(team, zip_files(starter_files('python')), True)
            self.assertEqual(caught.exception.status, 409)
            self.assertIsNone(lg.claim_game())                    # no new pairings after the deadline
            self.assertEqual(self.store.one("SELECT COUNT(*) AS n FROM games WHERE state='queued'")['n'], 0)
        finally:
            lg.ends_at = None
        lg.paused.set()
        self.assertFalse(lg.scheduling_open())
        lg.paused.clear()
        self.assertTrue(lg.scheduling_open())

    def test_matchmaking(self):
        lg = self.league
        self.store.run("UPDATE submissions SET status='validated' WHERE status='active'")
        a = self.team('Alpha', 1500)
        b = self.team('Beta', 1900)
        c = self.team('Gamma', 1100)
        hidden = self.team('Hidden', 1500, hidden=True)

        class Pick:
            def choice(self, teams):
                return next(t for t in teams if t['id'] == a)

            def choices(self, teams, weights):
                self.offered = {t['id']: w for t, w in zip(teams, weights)}
                return [next(t for t in teams if t['id'] == b)]

        pick = Pick()
        self.assertTrue(lg.make_pairing(rng=pick))
        self.assertEqual(set(pick.offered), {b, c})                   # the hidden team is never offered
        self.assertAlmostEqual(pick.offered[b], league.opponent_weight(400))
        games = self.store.q("SELECT * FROM games WHERE state='queued' ORDER BY seq DESC LIMIT 2")
        self.assertEqual({(g['white'], g['black']) for g in games}, {(a, b), (b, a)})
        for g in games:
            self.assertEqual({g['white_name'], g['black_name']}, {'Alpha', 'Beta'})
            job = self.store.one('SELECT * FROM jobs WHERE id=?', (g['job_id'],))
            self.assertEqual((job['kind'], job['state']), ('match', 'queued'))
            self.assertEqual(json.loads(job['participants'])[0]['team'], g['white_name'])
        self.store.run('UPDATE teams SET hidden=1 WHERE id=?', (b,))
        claimed = lg.claim_game()                                     # Beta's games wait; a new pair is made
        self.assertNotIn(b, (claimed['white'], claimed['black']))
        self.store.run('UPDATE teams SET hidden=0 WHERE id=?', (b,))
        self.store.run("UPDATE games SET state='void' WHERE state IN ('queued', 'playing')")
        self.assertIsNotNone(hidden)

    def test_retire(self):
        lg = self.league
        self.store.run("UPDATE submissions SET status='validated' WHERE status='active'")
        a, b = self.team('Retiree', 1500), self.team('Other', 1500)
        lg.make_pairing()
        sub = self.store.active_submission(a)
        self.assertTrue(lg.retire(sub['id']))
        sub = self.store.submission(sub['id'])
        self.assertEqual((sub['status'], sub['status_message']), ('retired', 'Retired by staff.'))
        self.assertIsNone(self.store.active_submission(a))
        for g in self.store.q("SELECT * FROM games WHERE white_sub=? OR black_sub=?", (sub['id'], sub['id'])):
            self.assertEqual(g['state'], 'void')
            self.assertEqual(self.store.one('SELECT state FROM jobs WHERE id=?', (g['job_id'],))['state'],
                             'cancelled')
        self.assertFalse(lg.retire(sub['id']))
        self.assertIsNotNone(b)

    def test_telemetry(self):
        lg = self.league
        lg.sandbox.start_worker(lg.pool[0].name)
        lg.sample_workers()
        time.sleep(1.2)
        lg.sample_workers()
        lg.sample_disk()
        rows = self.store.q("SELECT * FROM samples WHERE kind='worker'")
        self.assertEqual([r['key'] for r in rows], ['league-0'])
        value = json.loads(rows[0]['value'])
        self.assertEqual(set(value), {'cpuPercent', 'memoryPercent'})
        disk = self.store.one("SELECT * FROM samples WHERE kind='disk'")
        self.assertEqual(disk['key'], 'data')
        self.assertGreater(json.loads(disk['value']), 0)
        status = lg.worker_status()
        self.assertEqual(status[0]['id'], 'league-0')
        self.assertEqual(status[0]['state'], 'idle')
        self.assertIsNone(status[0]['job'])
        lg.sandbox.sweep()


@NEEDS_GAMES
class UploadTest(unittest.TestCase):
    """The course starters (and a few broken bots) through upload, sandboxed build and validation."""

    @classmethod
    def setUpClass(cls):
        cls.store = use_data('uploads', [BASELINE])
        cls.league = league.League(cls.store, workers=2)
        cls.league.setup_players()
        cls.outside = os.path.join(ROOT, 'build-outside.txt')
        report = ('import errno, json, os, socket\nr = {}\n'
                  'def t(name, fn):\n'
                  '    try:\n        fn()\n        r[name] = "ok"\n'
                  '    except OSError as e:\n        r[name] = errno.errorcode.get(e.errno, str(e.errno))\n'
                  't("tcp", lambda: socket.create_connection(("127.0.0.1", 9), timeout=1).close())\n'
                  f't("outside", lambda: open({cls.outside!r}, "a").close())\n'
                  'r["affinity"] = sorted(os.sched_getaffinity(0))\nr["cwd"] = os.getcwd()\n'
                  'json.dump(r, open("build_report.json", "w"))\n')
        python = starter_files('python')
        cls.uploads = {
            'python': (python, '', True),
            'python-folder': (python, 'python/', False),
            'cpp': (starter_files('cpp'), '', True),
            'build-sandbox': ({**python, 'report.py': report, 'build.sh': 'set -e\npython3 report.py\n'}, '', False),
            'bad-output': ({'run.sh': 'echo hello\nsleep 30\n'}, '', True),
            'bad-build': ({'run.sh': 'exec true\n', 'build.sh': 'echo compiling /usr/src/x.c\nexit 3\n'}, '', True),
        }
        packages = ' '.join(RUNTIME.get('packages', []))
        cls.skipped = {}
        if 'torch==' in packages:
            cls.uploads['neural'] = (starter_files('neural'), '', True)
        else:
            cls.skipped['neural'] = 'torch is not in the runtime'
        if shutil.which('rustc', path=BOT_PATH) and shutil.which('cc', path=BOT_PATH):
            cls.uploads['rust'] = (starter_files('rust'), '', True)
        else:
            cls.skipped['rust'] = 'the runtime has no rustc or no cc linker'
        cls.subs = {}
        for name, (files, top, auto) in cls.uploads.items():
            team = cls.store.add_team(f'Starter {name}')
            cls.subs[name] = cls.league.upload(team, zip_files(files, top), auto)[0]
        cls.league.paused.set()                       # builds and tests only, no rated games
        started = time.time()
        cls.league.start()
        wait_for(lambda: all(cls.store.submission(s)['status'] not in ('queued', 'building')
                             for s in cls.subs.values()), 900, 2)
        cls.seconds = time.time() - started
        cls.league.shutdown()
        for name, sub_id in cls.subs.items():
            s = cls.store.submission(sub_id)
            print(f'\n  {name}: {s["status"]} "{s["status_message"]}" (artifact {s["artifact_bytes"]} bytes)', end='')
        print(f'\n  all builds and tests: {cls.seconds:.0f} s; skipped: {cls.skipped or "none"}')

    def sub(self, name):
        return self.store.submission(self.subs[name])

    def test_starters_pass_validation(self):
        for name in ('python', 'python-folder', 'cpp', 'neural', 'rust'):
            if name not in self.subs:
                continue
            s = self.sub(name)
            want = 'active' if self.uploads[name][2] else 'validated'
            self.assertEqual(s['status'], want, f'{name}: {s["status_message"]}\n{s["logs"][-2000:]}')
            if want == 'validated':
                self.assertEqual(s['status_message'], 'Build and protocol checks passed; ready to activate')
            self.assertIsNotNone(s['reviewed_at'])
            self.assertTrue(s['artifact_sha256'] and s['artifact_bytes'] > 0)
            log = s['logs']
            self.assertIn('\n[internal diagnostic omitted]\n\nPreflight white: ', log)
            self.assertIn('\n\nPreflight black: ', log)
            self.assertFalse(log.endswith('\n'))
            job = self.store.one('SELECT * FROM jobs WHERE id=?', (s['job_id'],))
            self.assertEqual((job['kind'], job['state'], job['worker'][:7]), ('build', 'completed', 'league-'))
        self.assertEqual(self.sub('python-folder')['source_root'], 'python')

    def test_build_runs_in_the_sandbox(self):
        s = self.sub('build-sandbox')
        with open(os.path.join(s['folder'], 'build_report.json')) as f:
            r = json.load(f)
        if FEATURES['affinity']:
            self.assertIn(r['affinity'], SLOTS)
        if FEATURES['unshare'] or FEATURES['landlock'] >= 4:
            self.assertNotEqual(r['tcp'], 'ok')
        if FEATURES['landlock']:
            self.assertEqual(r['outside'], 'EACCES')
        # build.sh runs in a fresh copy in the sandbox's scratch folder (in RAM), not in the stored bundle
        self.assertTrue(r['cwd'].startswith(os.path.realpath(self.league.sandbox.scratch)), r['cwd'])
        self.assertTrue(r['cwd'].endswith('/build/ws'), r['cwd'])

    def test_bad_output_is_rejected(self):
        s = self.sub('bad-output')
        self.assertEqual(s['status'], 'rejected')
        self.assertTrue(s['status_message'].startswith('Validation failed: '), s['status_message'])
        self.assertIn('Preflight white: 0-1', s['logs'])
        self.assertNotIn('Preflight black', s['logs'])            # stops at the first rejecting failure
        self.assertEqual(json.loads(s['reports'])[0]['side'], 'white')
        job = self.store.one('SELECT state FROM jobs WHERE id=?', (s['job_id'],))
        self.assertEqual(job['state'], 'failed')

    def test_bad_build_is_rejected(self):
        s = self.sub('bad-build')
        self.assertEqual(s['status'], 'rejected')
        self.assertEqual(s['status_message'], 'Build failed: build.sh exited with status 3')
        self.assertEqual(s['logs'], 'compiling [path or address omitted]\n[internal diagnostic omitted]')

    def test_skipped_starters(self):
        for name, why in self.skipped.items():
            print(f'\n  starter {name} not tested: {why}')

    def test_nothing_left_behind(self):
        self.assertEqual(units(self.league.sandbox.instance), [])
        self.assertFalse(os.path.exists(self.league.sandbox.scratch))


def probe_files(config):
    files = {}
    for name in ('run.sh', 'probe.py'):
        with open(os.path.join(PROBE, name), 'rb') as f:
            files[name] = f.read()
    files['probe_config.json'] = json.dumps(config)
    return files


def probe_team(name, config):
    """A players.json entry for a probe bot."""
    return {'name': name, 'id': name.lower().replace(' ', '-'), 'source': 'dir:' + probe_bundle(name, config)}


@NEEDS_GAMES
class ValidationWarningsTest(unittest.TestCase):
    """A time forfeit, a confirmed OOM kill and excessive stderr in test games are only warnings (speed scale 60:
    3 s + 0.03 s per move; 256 MiB per bot instead of 4 GiB)."""

    @unittest.skipUnless(FEATURES['memory'], 'no memory limit (systemd user scopes are not available)')
    def test_warnings(self):
        store = use_data('warnings', [BASELINE])
        lg = league.League(store, workers=2, speed_scale=60)
        self.assertAlmostEqual(lg.validation_base, 3.0)
        lg.sandbox.memory = '256M'
        lg.setup_players()
        cases = {'slow': ({'think': 4}, 'time_limit'), 'hog': ({'oom_at_move': 1, 'oom_mb': 400}, 'memory_limit'),
                 'chatty': ({'stderr_kb': 1100}, 'stderr_limit')}
        subs = {name: lg.upload(store.add_team(f'Probe {name}'), zip_files(probe_files(cfg)), False)[0]
                for name, (cfg, _) in cases.items()}
        lg.paused.set()
        lg.start()
        try:
            wait_for(lambda: all(store.submission(s)['status'] not in ('queued', 'building') for s in subs.values()),
                     300, 1)
        finally:
            lg.shutdown()
        for name, (_, code) in cases.items():
            s = store.submission(subs[name])
            print(f'\n  {name}: {s["status"]}, warnings {s["warnings"]}; log: {s["logs"].splitlines()[1:4]}', end='')
            self.assertEqual(s['status'], 'validated', f'{name}: {s["status_message"]}')
            self.assertEqual(json.loads(s['warnings']), [{'side': 'white', 'code': code},
                                                         {'side': 'black', 'code': code}])
        self.assertIn('Preflight white: 0-1, Memory limit exceeded, 0 plies', store.submission(subs['hog'])['logs'])
        self.assertIn('Preflight black: 1-0, Time forfeit, 1 plies', store.submission(subs['slow'])['logs'])


@NEEDS_GAMES
class CancelTest(unittest.TestCase):
    """Cancel and time limit of a build: the sandbox stops at once."""

    def test_cancel_and_timeout(self):
        store = use_data('cancel')
        lg = league.League(store, workers=1)
        slow = zip_files({'run.sh': 'exec true\n', 'build.sh': 'echo started\nsleep 120\n'})
        cancel_sub = lg.upload(store.add_team('Slow'), slow, True)[0]
        saved = league.BUILD_SECONDS
        league.BUILD_SECONDS = 5
        try:
            lg.start()
            self.assertTrue(wait_for(lambda: store.submission(cancel_sub)['status'] == 'building', 30, 0.2))
            time.sleep(1)
            started = time.time()
            self.assertTrue(lg.cancel(cancel_sub))
            done = wait_for(lambda: store.one('SELECT state FROM jobs WHERE id=?',
                                              (f'build-{cancel_sub}',))['state'] == 'cancelled', 30, 0.2)
            stopped_in = time.time() - started
            self.assertTrue(done)
            self.assertLess(stopped_in, 10)
            sub = store.submission(cancel_sub)
            self.assertEqual((sub['status'], sub['status_message']), ('cancelled', 'Cancelled by the team.'))
            timeout_sub = lg.upload(store.add_team('Too slow'), slow, True)[0]
            self.assertTrue(wait_for(lambda: store.submission(timeout_sub)['status'] == 'rejected', 60, 0.5))
            self.assertTrue(store.submission(timeout_sub)['status_message'].startswith(
                'Build failed: build.sh took more than'))
            print(f'\n  cancel stopped the build in {stopped_in:.1f} s')
        finally:
            league.BUILD_SECONDS = saved
            lg.shutdown()
        self.assertEqual(units(lg.sandbox.instance), [])


@NEEDS_GAMES
class RatedGameTest(unittest.TestCase):
    """Rated games between two museum bots at a fast clock (speed scale 9: 20 s + 0.22 s per move)."""

    def test_rated_game(self):
        museum = os.path.join(core.MUSEUM, 'versions')
        names = ['justin_v01', 'justin_v02']
        if not all(os.path.isdir(os.path.join(museum, n)) for n in names):
            self.skipTest('the museum versions are not here')
        store = use_data('rated', [{'name': n, 'id': n.replace('_', '-'), 'source': f'museum:{n}'} for n in names])
        lg = league.League(store, workers=1, speed_scale=9)
        self.assertAlmostEqual(lg.base, 20.0)
        lg.setup_players()
        started = time.time()
        lg.start()
        try:
            done = wait_for(lambda: store.one("SELECT * FROM games WHERE state IN ('done', 'void') LIMIT 1"), 600, 2)
        finally:
            lg.shutdown()
        self.assertIsNotNone(done, 'no game finished')
        g = dict(done)
        print(f'\n  rated game: {g["white_name"]} - {g["black_name"]} {g["result"]} "{g["reason"]}" (referee: '
              f'"{g["raw_reason"]}"), {g["plies"]} plies, {time.time() - started:.0f} s; ratings '
              f'{g["white_before"]:.1f}->{g["white_after"]:.1f} / {g["black_before"]:.1f}->{g["black_after"]:.1f}')
        self.assertEqual(g['state'], 'done')
        self.assertEqual({g['white_name'], g['black_name']}, set(names))
        self.assertAlmostEqual(g['base'], 20.0)
        self.assertEqual(g['reason'], sandbox.public_reason(g['raw_reason']))
        self.assertIsNotNone(g['done_seq'])
        job = store.one('SELECT * FROM jobs WHERE id=?', (g['job_id'],))
        self.assertEqual((job['kind'], job['state'], job['worker']), ('match', 'completed', 'league-0'))
        attempts = json.loads(job['attempt_logs'])
        self.assertEqual(attempts[-1]['workerId'], 'league-0')
        self.assertTrue(attempts[-1]['logs'].startswith(g['result']))
        public = core.read_json(os.path.join(core.GAMES_DIR, f'{g["id"]}.json'))
        private = core.read_json(os.path.join(core.GAMES_DIR, f'{g["id"]}.private.json'))
        self.assertEqual((public['reason'], public['white'], public['rulesVersion']),
                         (g['reason'], g['white_name'], 'fow-v1'))
        self.assertEqual(private['rawReason'], g['raw_reason'])
        self.assertEqual(units(lg.sandbox.instance), [])

    def test_infrastructure_failures_are_retried_then_void(self):
        store = use_data('retries', [probe_team('Probe A', {}), probe_team('Probe B', {})])
        lg = league.League(store, workers=1, speed_scale=9)
        lg.setup_players()
        store.run("UPDATE submissions SET folder=? WHERE team='probe-a'", (os.path.join(ROOT, 'missing'),))
        lg.start()
        try:
            void = wait_for(lambda: store.one("SELECT * FROM games WHERE state='void'"), 180, 0.5)
        finally:
            lg.shutdown()
        self.assertIsNotNone(void, 'no game was voided')
        job = store.one('SELECT * FROM jobs WHERE id=?', (void['job_id'],))
        attempts = json.loads(job['attempt_logs'])
        print(f'\n  void after {void["retries"]} failures: "{void["raw_reason"]}"; job {job["state"]}, '
              f'{job["attempts"]} attempts')
        self.assertEqual((void['result'], void['retries']), ('*', league.MAX_RETRIES + 1))
        self.assertTrue(void['raw_reason'].startswith('Infrastructure'), void['raw_reason'])
        self.assertEqual((job['state'], job['attempts'], len(attempts)), ('failed', 4, 4))
        self.assertEqual(store.one('SELECT rating FROM teams WHERE id=?', ('probe-a',))['rating'], 1500.0)

    def test_shutdown_requeues_the_running_game(self):
        store = use_data('shutdown', [probe_team('Thinker A', {'think': 1}), probe_team('Thinker B', {'think': 1})])
        lg = league.League(store, workers=1)
        lg.setup_players()
        lg.start()
        try:
            playing = wait_for(lambda: store.one("SELECT * FROM games WHERE state='playing'"), 60, 0.2)
            time.sleep(4)
        finally:
            started = time.time()
            lg.shutdown()
            stopped_in = time.time() - started
        g = store.one('SELECT * FROM games WHERE id=?', (playing['id'],))
        job = store.one('SELECT * FROM jobs WHERE id=?', (g['job_id'],))
        print(f'\n  shutdown during a game took {stopped_in:.1f} s; game {g["state"]}, job {job["state"]}')
        self.assertEqual((g['state'], g['retries']), ('queued', 0))
        self.assertEqual(job['state'], 'queued')
        self.assertEqual(json.loads(job['attempt_logs'])[-1]['logs'], 'Interrupted: the arena stopped.')
        self.assertEqual(units(lg.sandbox.instance), [])
        self.assertFalse(os.path.exists(lg.sandbox.scratch))
        leftover = subprocess.run(['pgrep', '-f', lg.sandbox.scratch], capture_output=True, text=True).stdout
        self.assertEqual(leftover.strip(), '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
