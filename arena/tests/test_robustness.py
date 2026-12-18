"""Tests of the arena's robustness: results recorded once, database upgrades, activation, request parsing, cleanup of
files and processes a bot leaves behind, bounded build output, where workspaces live, validation without a baseline.

    python3 -m unittest arena/tests/test_robustness.py
"""
import http.client
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)
sys.path.insert(0, ARENA)
sys.path.insert(0, HERE)

import core  # noqa: E402
import sandbox  # noqa: E402
import server  # noqa: E402
from test_api import ServerTest  # noqa: E402

CACHE = os.path.join(os.path.expanduser('~'), '.cache')
RUNTIME_DIR = os.environ.get('FOW_ARENA_RUNTIME') or os.path.join(ARENA, 'data', 'runtime')


def new_store(folder):
    store = core.Store(os.path.join(folder, 'arena.db'))
    for team_id in ('a', 'b'):
        store.add_team(team_id.upper(), team_id=team_id)
    return store


def add_game(store, game_id, white='a', black='b'):
    subs = {}
    for team in (white, black):
        sub = store.active_submission(team)
        if sub is None:
            sub_id, _ = store.add_submission(team, 'test')
            store.set_submission(sub_id, status='validated')
            store.activate(sub_id)
            sub = store.submission(sub_id)
        subs[team] = sub['id']
    store.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, state, base, increment) '
              'VALUES(?,?,?,?,?,?,?,?,?)', (game_id, store.next_seq(), white, black, subs[white], subs[black],
                                            'playing', 180, 2))


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix='fow-store-test-')
        self.store = new_store(self.folder)

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_result_recorded_once(self):
        add_game(self.store, 'g0000001')
        self.assertTrue(self.store.record_result('g0000001', '1-0', 'King capturable', 30))
        ratings = [t['rating'] for t in self.store.q('SELECT rating FROM teams ORDER BY id')]
        self.assertFalse(self.store.record_result('g0000001', '0-1', 'King capturable', 30))
        self.assertEqual([t['rating'] for t in self.store.q('SELECT rating FROM teams ORDER BY id')], ratings)
        self.assertEqual(self.store.one('SELECT COUNT(*) AS n FROM points')['n'], 2)
        self.assertEqual(self.store.one("SELECT result FROM games WHERE id='g0000001'")['result'], '1-0')

    def test_old_database_gets_completion_numbers(self):
        for n in range(1, 4):
            add_game(self.store, f'g000000{n}')
            self.store.record_result(f'g000000{n}', '1-0', 'King capturable', 20)
        self.store.run('UPDATE games SET done_seq=NULL')           # as in a database from before done_seq
        self.store.run("DELETE FROM meta WHERE key='done_seq'")
        self.store.db.close()
        store = core.Store(os.path.join(self.folder, 'arena.db'))
        rows = store.q("SELECT id, done_seq FROM games WHERE state='done' ORDER BY created_ms, seq")
        self.assertEqual([r['done_seq'] for r in rows], [1, 2, 3])
        self.assertEqual(store.meta('done_seq'), 3)

    def test_completion_counter_catches_up(self):
        add_game(self.store, 'g0000001')
        self.store.record_result('g0000001', '1-0', 'King capturable', 20)
        self.store.set_meta('done_seq', 0)                  # as after a crash in the middle of an upgrade
        self.store.db.close()
        store = core.Store(os.path.join(self.folder, 'arena.db'))
        self.assertEqual(store.meta('done_seq'), 1)

    def test_activating_the_active_version_cancels_pending_ones(self):
        one, _ = self.store.add_submission('a', 'upload', auto_activate=True)
        self.store.set_submission(one, status='validated')
        self.store.activate(one)
        two, _ = self.store.add_submission('a', 'upload', auto_activate=True)     # still building
        self.assertTrue(self.store.activate(one))
        self.assertEqual(self.store.submission(two)['auto_activate'], 0)

    def test_activation_clears_pending_flags(self):
        one, _ = self.store.add_submission('a', 'upload', auto_activate=True)
        two, _ = self.store.add_submission('a', 'upload', auto_activate=True)
        for sub in (one, two):
            self.store.set_submission(sub, status='validated')
        self.assertTrue(self.store.activate(one))                 # the team's choice
        self.assertEqual(self.store.submission(one)['auto_activate'], 0)
        self.assertEqual(self.store.submission(two)['auto_activate'], 0)
        self.assertFalse(self.store.activate_if_pending(two))     # a manual choice is never overridden
        self.assertEqual(self.store.submission(one)['status'], 'active')


class RequestParsingTest(ServerTest):
    def test_numbers(self):
        for value, text in (('²', 'invalid digit found in string'), ('-1', 'invalid digit found in string'),
                            ('+', 'invalid digit found in string'), ('9' * 40, 'number too large to fit in target type'),
                            ('4294967296', 'number too large to fit in target type')):
            code, headers, body = self.call('/api/games?limit=' + urllib.parse.quote(value, safe=''))
            self.assertEqual((code, body.decode()), (400, f'Failed to deserialize query string: limit: {text}'), value)
        self.assertEqual(self.call('/api/games?limit=0007')[0], 200)
        self.assertEqual(self.call('/api/games?limit=%2B7')[0], 200)

    def test_preflight_has_api_headers(self):
        code, headers, _ = self.call('/api/health', method='OPTIONS')
        self.assertEqual(code, 200)                     # the course arena's CORS layer answers preflights with 200
        self.assertRegex(headers['X-Request-Id'], r'^[0-9a-f]{32}$')
        self.assertEqual(headers['Cache-Control'], 'no-store')

    def raw(self, request):
        with socket.create_connection(('127.0.0.1', int(self.base.rsplit(':', 1)[1])), timeout=10) as sock:
            sock.sendall(request)
            data = b''
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    return data
                data += chunk

    def test_conflicting_lengths_and_large_bodies(self):
        reply = self.raw(b'POST /api/games HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\nContent-Length: 5\r\n'
                         b'Connection: close\r\n\r\nabcde')
        self.assertTrue(reply.startswith(b'HTTP/1.1 400'), reply[:80])
        reply = self.raw(b'POST /api/health HTTP/1.1\r\nHost: x\r\nContent-Length: 1048576\r\n'
                         b'Connection: close\r\n\r\n')
        self.assertTrue(reply.startswith(b'HTTP/1.1 413'), reply[:80])

    def test_preflight_with_a_body(self):
        reply = self.raw(b'OPTIONS /api/health HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\n\r\nabcd'
                         b'GET /api/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n')
        self.assertEqual(reply.count(b'HTTP/1.1 200'), 2, reply[:300])

    def test_request_timings(self):
        def hold():
            with core._timed:
                time.sleep(0.3)
        holder = threading.Thread(target=hold)
        holder.start()
        time.sleep(0.05)
        code, headers, _ = self.call('/api/leaderboard')     # reads the store while the lock is held
        holder.join()
        request_id = headers['X-Request-Id']
        row = None
        for _ in range(100):
            row = self.store.one('SELECT * FROM requests WHERE id=?', (request_id,))
            if row is not None and row['logging_ms'] > 0:
                break
            time.sleep(0.02)
        self.assertIsNotNone(row)
        self.assertGreater(row['db_wait_ms'], 100)          # it waited for the store lock held above
        self.assertGreater(row['logging_ms'], 0)
        self.assertGreaterEqual(row['duration_ms'], row['handler_ms'])

    def test_cached_answers_follow_changes(self):
        first = json.loads(self.call('/api/leaderboard')[2])
        self.store.run("UPDATE teams SET name='Bravo renamed' WHERE id='bravo'")
        cached = json.loads(self.call('/api/leaderboard')[2])
        self.assertEqual(cached, first)                       # served again until the arena changes
        self.league.changed()
        names = [p['name'] for p in json.loads(self.call('/api/leaderboard')[2])['players']]
        self.assertIn('Bravo renamed', names)
        self.store.run("UPDATE teams SET name='Bravo' WHERE id='bravo'")
        self.league.changed()

    def test_cache_sees_other_processes(self):
        self.call('/api/leaderboard')
        other = core.Store(self.store.db.execute('PRAGMA database_list').fetchone()[2])   # like arena.py retire
        other.run("UPDATE teams SET name='Bravo elsewhere' WHERE id='bravo'")
        names = [p['name'] for p in json.loads(self.call('/api/leaderboard')[2])['players']]
        self.assertIn('Bravo elsewhere', names)
        other.run("UPDATE teams SET name='Bravo' WHERE id='bravo'")
        other.db.close()
        self.league.changed()

    def test_cached_answers_keep_the_query_in_the_log(self):
        self.call('/api/games?limit=3&sort=plies')
        code, headers, _ = self.call('/api/games?limit=3&sort=plies')
        row = None
        for _ in range(100):
            row = self.store.one('SELECT query FROM requests WHERE id=?', (headers['X-Request-Id'],))
            if row is not None:
                break
            time.sleep(0.02)
        self.assertEqual([p['name'] for p in json.loads(row['query'])], ['limit', 'sort'])

    def test_legacy_token_by_hash(self):
        token = 'Q' * 16 + 'w' * 16
        teams = [{'token': None, 'token_sha256': core.sha256_text(token)}]
        self.assertTrue(server.contains_token(f'leaked: {token}!', teams))
        self.assertFalse(server.contains_token('nothing secret here', teams))

    def test_log_with_a_token_is_withheld(self):
        token = self.store.team('bravo')['token']
        path = os.path.join(self.games_dir, 'game0001.private.json')
        saved = core.read_json(path)
        try:
            core.write_json(path, dict(saved, privateDiagnostics={'white': f'my token is {token}', 'black': ''}))
            logs = self.json('/api/games/game0001/logs', token=self.token)
            self.assertEqual((logs['available'], logs['stderr']), (False, ''))
        finally:
            core.write_json(path, saved)

    def test_bad_content_length(self):
        conn = http.client.HTTPConnection('127.0.0.1', int(self.base.rsplit(':', 1)[1]), timeout=10)
        conn.putrequest('POST', '/api/submissions')
        conn.putheader('Content-Length', '-1')
        conn.endheaders()
        reply = conn.getresponse()
        self.assertEqual(reply.status, 400)
        self.assertEqual(json.loads(reply.read()), {'error': 'Invalid Content-Length.'})
        conn.close()


class ProtocolDetailsTest(ServerTest):
    def test_duplicate_query_field(self):
        code, _, body = self.call('/api/games?sort=white&sort=black')
        self.assertEqual((code, body.decode()), (400, 'Failed to deserialize query string: duplicate field `sort`'))

    def test_course_origin_gets_cors(self):
        code, headers, _ = self.call('/api/health', headers={'Origin': 'https://www.mit.edu'})
        self.assertEqual(headers['Access-Control-Allow-Origin'], 'https://www.mit.edu')
        code, headers, _ = self.call('/api/health', headers={'Origin': 'https://example.com'})
        self.assertIsNone(headers.get('Access-Control-Allow-Origin'))

    def test_websocket_version(self):
        conn = http.client.HTTPConnection('127.0.0.1', int(self.base.rsplit(':', 1)[1]), timeout=10)
        conn.request('GET', '/ws', headers={'Connection': 'Upgrade', 'Upgrade': 'websocket',
                                            'Sec-WebSocket-Key': 'dGhlIHNhbXBsZSBub25jZQ==',
                                            'Sec-WebSocket-Version': '8'})
        reply = conn.getresponse()
        self.assertEqual((reply.status, reply.read().decode()),
                         (400, "`Sec-WebSocket-Version` header did not include '13'"))
        conn.close()

    def test_body_on_get_does_not_break_the_connection(self):
        conn = http.client.HTTPConnection('127.0.0.1', int(self.base.rsplit(':', 1)[1]), timeout=10)
        conn.request('PUT', '/api/leaderboard', body=b'GET /api/health HTTP/1.1\r\n\r\n')
        first = conn.getresponse()
        first.read()
        conn.request('GET', '/api/health')
        second = conn.getresponse()
        self.assertEqual((first.status, second.status), (405, 200))
        self.assertEqual(json.loads(second.read())['status'], 'ok')
        conn.close()

    def test_completion_times_have_nanoseconds(self):
        rows = self.store.q("SELECT created_at, created_ms FROM games WHERE state='done'")
        for row in rows:
            self.assertRegex(row['created_at'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}\+00:00$')
            self.assertEqual(core.iso_to_ts(row['created_at']) // 1, row['created_ms'] // 1000)

    def test_upload_field_by_boundary(self):
        body = (b'--XyZ\r\nContent-Disposition: form-data; name="other"; filename="file"\r\n\r\nno\r\n'
                b'--XyZ\r\nContent-Disposition: form-data; name="file"; filename="bot.zip"\r\n'
                b'Content-Type: application/zip\r\n\r\nPK\x03\x04data\r\n--XyZ--\r\n')
        self.assertEqual(server.parse_upload(body, 'multipart/form-data; boundary=XyZ'), b'PK\x03\x04data')


class CommandLineTest(unittest.TestCase):
    def test_match_runs_with_the_runtime_python(self):
        runtime = sandbox.load_runtime(RUNTIME_DIR)
        if not runtime['manifest']:
            self.skipTest('needs the course runtime')
        env = dict(os.environ, FOW_ARENA_RUNTIME=RUNTIME_DIR)
        env.pop('FOW_MATCH_REEXEC', None)
        out = subprocess.run(['/usr/bin/env', '-u', 'PYTHONPATH', 'python3', os.path.join(ARENA, 'match.py'),
                              '--help'], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('--white', out.stdout)


class RedactionTest(unittest.TestCase):
    def test_host_folders_are_removed_whole(self):
        saved = core.MUSEUM
        core.MUSEUM = '/srv/a b/fog of war'               # a clone in a folder with spaces
        try:
            line = '  File "/srv/a b/fog of war/arena/data/runtime/venv/lib/x.py", line 4, in <module>'
            self.assertEqual(core.redact_paths(line), '  File "[path or address omitted]", line 4, in <module>')
            self.assertEqual(core.redact_paths('/srv/a b/fog of war/arena/data/bots/t/v1/model.py:62: warning'),
                             '[path or address omitted] warning')
        finally:
            core.MUSEUM = saved
        self.assertEqual(core.redact_paths('fowcore loaded /tmp/x/fowcore.so\n'),
                         'fowcore loaded [path or address omitted]')
        self.assertEqual(core.redact_paths('PIMC=1/1 risk=0.000/1'), 'PIMC=1/1 risk=0.000/1')


class SmallHelpersTest(unittest.TestCase):
    def test_cpu_list(self):
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('0-3,8\n')
        try:
            self.assertEqual(sandbox.cpu_list(f.name), {0, 1, 2, 3, 8})
        finally:
            os.unlink(f.name)
        self.assertEqual(sandbox.cpu_list('/nonexistent/cpus'), set())

    def test_engine_sharing_is_blocked(self):
        sandbox.block_engine_sharing()
        with open('/proc/sys/kernel/overflowuid') as f:
            uid = int(f.read())
        path = f'/tmp/stockfish-{uid}'
        if os.path.lexists(path) and os.lstat(path).st_uid == os.getuid():
            self.assertTrue(os.path.isfile(path))


class CleanupTest(unittest.TestCase):
    def test_remove_tree(self):
        root = tempfile.mkdtemp(prefix='fow-rm-test-', dir=CACHE)
        outside = tempfile.mkdtemp(prefix='fow-rm-keep-', dir=CACHE)
        try:
            with open(os.path.join(outside, 'keep.txt'), 'w') as f:
                f.write('keep')
            locked = os.path.join(root, 'ws', 'locked', 'inner')
            os.makedirs(locked)
            with open(os.path.join(locked, 'data'), 'w') as f:
                f.write('x')
            os.chmod(locked, 0)
            os.chmod(os.path.dirname(locked), 0)
            os.symlink(outside, os.path.join(root, 'ws', 'link'))
            deep = os.path.join(root, 'ws', 'deep')
            os.makedirs(deep)
            fd = os.open(deep, os.O_RDONLY | os.O_DIRECTORY)
            for _ in range(3000):                             # deeper than PATH_MAX and the recursion limit
                os.mkdir('d' * 20, dir_fd=fd)
                child = os.open('d' * 20, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                os.close(fd)
                fd = child
            os.close(fd)
            sandbox.remove_tree(root)
            self.assertFalse(os.path.lexists(root))
            self.assertTrue(os.path.exists(os.path.join(outside, 'keep.txt')))
        finally:
            shutil.rmtree(outside, ignore_errors=True)
            sandbox.remove_tree(root)

    def test_detached_processes_are_killed(self):
        helper = (
            'import os, subprocess, sys, time\n'
            f'sys.path.insert(0, {ARENA!r})\n'
            'import sandbox\n'
            'sandbox.become_subreaper()\n'
            "subprocess.run(['bash', '-c', 'setsid sleep 300 < /dev/null > /dev/null 2>&1 & disown; exit 0'])\n"
            'time.sleep(0.5)\n'
            'before = len(sandbox.descendants(os.getpid()))\n'
            'sandbox.kill_descendants()\n'
            'time.sleep(0.2)\n'
            "alive = [p for p in sandbox.descendants(os.getpid()) if open(f'/proc/{p}/stat').read().split()[2] != 'Z']\n"
            'print(before, len(alive))\n')
        out = subprocess.run([sys.executable, '-c', helper], capture_output=True, text=True, timeout=60).stdout.split()
        self.assertEqual(out[0], '1')            # the detached sleep stayed below the subreaper
        self.assertEqual(out[1], '0')            # and was killed


class SandboxPlacesTest(unittest.TestCase):
    def setUp(self):
        self.runtime = sandbox.load_runtime(RUNTIME_DIR)
        self.features = dict(sandbox.detect(self.runtime['python']))

    def test_relative_runtime_folder(self):
        here = os.getcwd()
        try:
            os.chdir(os.path.dirname(RUNTIME_DIR))
            runtime = sandbox.load_runtime(os.path.basename(RUNTIME_DIR))
        finally:
            os.chdir(here)
        if runtime['manifest']:
            self.assertTrue(os.path.isabs(runtime['dir']))
            self.assertTrue(all(os.path.isabs(p) for p in runtime['path']))

    def test_workspaces_are_out_of_reach_of_other_bots(self):
        data = tempfile.mkdtemp(prefix='fow-place-test-', dir=CACHE)
        try:
            box = sandbox.Sandbox(runtime=self.runtime, features=self.features, instance='place' + os.urandom(3).hex(),
                                  data_dir=data)
            for folder in (box.scratch, box.private):
                self.assertFalse(sandbox._within(folder, sandbox.SHARED), folder)
            if sandbox.ram_folder():
                self.assertTrue(box.in_ram)
            else:
                self.assertTrue(box.scratch.startswith(os.path.join(data, 'scratch')))
        finally:
            shutil.rmtree(data, ignore_errors=True)

    def test_bots_cannot_read_the_arena_or_home(self):
        if not self.features.get('landlock'):
            self.skipTest('needs Landlock')
        data = tempfile.mkdtemp(prefix='fow-read-test-', dir=CACHE)
        bundle = tempfile.mkdtemp(prefix='fow-read-bundle-', dir=CACHE)
        try:
            secret = os.path.join(data, 'arena.db')
            with open(secret, 'w') as f:
                f.write('tokens')
            with open(os.path.join(bundle, 'build.sh'), 'w') as f:
                f.write(f'cat {secret} && echo LEAKED\n'
                        f'ls {os.path.expanduser("~")} > /dev/null 2>&1 && echo LISTED_HOME\n'
                        'head -c 4 /usr/bin/env > /dev/null && echo READ_USR\n'
                        'python3 -c "import chess" 2> /dev/null && echo RUNTIME_OK\n'
                        'echo hello > mine.txt && cat mine.txt\n')
            box = sandbox.Sandbox(runtime=self.runtime, features=self.features, instance='read' + os.urandom(3).hex())
            result = box.build(bundle, 'b' + os.urandom(4).hex(), 'w0', sandbox.cpu_slots()[0], timeout=120)
            box.release('w0')
            out = result['output']
            self.assertNotIn('LEAKED', out)
            self.assertNotIn('LISTED_HOME', out)
            self.assertIn('READ_USR', out)
            self.assertIn('hello', out)
            if self.runtime['manifest']:
                self.assertIn('RUNTIME_OK', out)
        finally:
            shutil.rmtree(data, ignore_errors=True)
            shutil.rmtree(bundle, ignore_errors=True)

    def test_build_output_is_bounded(self):
        bundle = tempfile.mkdtemp(prefix='fow-build-test-', dir=CACHE)
        try:
            with open(os.path.join(bundle, 'build.sh'), 'w') as f:
                f.write("head -c 30000000 /dev/zero | tr '\\0' 'x'\necho\necho finished\n")
            box = sandbox.Sandbox(runtime=self.runtime, features=self.features, instance='build' + os.urandom(3).hex())
            result = box.build(bundle, 'b' + os.urandom(4).hex(), 'w0', sandbox.cpu_slots()[0], timeout=120)
            box.release('w0')
            self.assertTrue(result['ok'], result)
            self.assertLessEqual(len(result['output']), sandbox.OUTPUT_TAIL)
            self.assertTrue(result['output'].endswith('finished\n'))
        finally:
            shutil.rmtree(bundle, ignore_errors=True)


@unittest.skipUnless(subprocess.run([sandbox.load_runtime(RUNTIME_DIR)['python'], '-c', 'import chess'],
                                    capture_output=True).returncode == 0, 'needs the course runtime')
class NoBaselineTest(unittest.TestCase):
    """An upload cannot pass validation when there is no baseline to test it against."""

    def setUp(self):
        import league
        self.league_module = league
        self.saved = {n: getattr(core, n) for n in ('DATA', 'DB_PATH', 'GAMES_DIR', 'BOTS_DIR', 'UPLOADS_DIR',
                                                   'RUNTIME_DIR')}, os.environ.get('FOW_ARENA_CONFIG')
        self.folder = tempfile.mkdtemp(prefix='fow-nobase-test-', dir=CACHE)
        core.DATA = os.path.join(self.folder, 'data')
        core.DB_PATH = os.path.join(core.DATA, 'arena.db')
        core.GAMES_DIR, core.BOTS_DIR, core.UPLOADS_DIR = (os.path.join(core.DATA, n) for n in
                                                           ('games', 'bots', 'uploads'))
        core.RUNTIME_DIR = RUNTIME_DIR
        config = os.path.join(self.folder, 'players.json')
        with open(config, 'w') as f:
            json.dump({'time_control': {'base': 180, 'increment': 2}, 'teams': []}, f)
        os.environ['FOW_ARENA_CONFIG'] = config

    def tearDown(self):
        for name, value in self.saved[0].items():
            setattr(core, name, value)
        if self.saved[1] is None:
            os.environ.pop('FOW_ARENA_CONFIG', None)
        else:
            os.environ['FOW_ARENA_CONFIG'] = self.saved[1]
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_players_rebuilt_and_disabled(self):
        bot = os.path.join(self.folder, 'flaky')
        os.makedirs(bot)
        marker = os.path.join(self.folder, 'compiler-installed')
        with open(os.path.join(bot, 'run.sh'), 'w') as f:
            f.write('exec python3 -c "print(1)"\n')
        with open(os.path.join(bot, 'build.sh'), 'w') as f:
            f.write(f'test -e {marker}\n')
        config = os.environ['FOW_ARENA_CONFIG']

        def players(enabled):
            with open(config, 'w') as f:
                json.dump({'time_control': {'base': 180, 'increment': 2},
                           'teams': [{'name': 'Flaky', 'id': 'flaky', 'source': f'dir:{bot}', 'enabled': enabled}]}, f)
        store = core.Store(core.DB_PATH)
        players(True)
        lg = self.league_module.League(store, workers=1)
        lg.setup_players()
        self.assertEqual(store.submissions('flaky')[0]['status'], 'rejected')
        open(marker, 'w').close()                     # e.g. g++ installed: the next start builds it again
        lg.setup_players()
        self.assertEqual(store.submissions('flaky')[0]['status'], 'active')
        players(False)
        lg.setup_players()
        self.assertEqual(store.team('flaky')['hidden'], 1)
        players(True)
        lg.setup_players()
        self.assertEqual(store.team('flaky')['hidden'], 0)
        lg.sandbox.sweep()

    def test_rejected_without_baseline(self):
        store = core.Store(core.DB_PATH)
        team = store.add_team('Lonely')
        lg = self.league_module.League(store, workers=1)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.writestr('run.sh', 'exec python3 -c "print(1)"\n')
        sub_id, _ = lg.upload(team, buf.getvalue(), True)
        status = lg.process_build(sub_id, lg.pool[0])
        lg.sandbox.sweep()
        self.assertEqual(status, 'rejected')
        self.assertEqual(store.submission(sub_id)['status_message'],
                         'Validation failed: the baseline bot is not available')
        self.assertEqual(store.submission(sub_id)['auto_activate'], 0)


if __name__ == '__main__':
    unittest.main()
