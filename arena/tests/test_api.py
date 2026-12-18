"""Tests of the home arena's web server against the course arena's API (no bots are started).

    python3 -m unittest arena/tests/test_api.py

A temporary database is filled with teams, versions and finished games; every answer is checked with the web app's
own response checks (webapp_checks.py), the field order of the course arena's answers, its error texts and headers.
"""
import base64
import gzip
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.dirname(HERE)
sys.path.insert(0, ARENA)
sys.path.insert(0, HERE)

import core  # noqa: E402
import server  # noqa: E402
import webapp_checks as W  # noqa: E402

# the first two frames of a real replay (start position, then 1. c4)
FRAMES = [
    {'ply': 0, 'board': 'RNBQKBNRPPPPPPPP--------------------------------pppppppprnbqkbnr',
     'white': 'RNBQKBNRPPPPPPPP----------------????????????????????????????????',
     'black': '????????????????????????????????----------------pppppppprnbqkbnr', 'move': None, 'clocks': [180.0, 180.0]},
    {'ply': 1, 'board': 'RNBQKBNRPP-PPPPP----------P---------------------pppppppprnbqkbnr',
     'white': 'RNBQKBNRPP-PPPPP----------P-----??-?????????????????????????????',
     'black': '????????????????????????????????----------------pppppppprnbqkbnr', 'move': 'c2c4',
     'clocks': [181.998284, 180.0]},
]
GAME_ROW_KEYS = ['whiteStaff', 'whiteExternal', 'blackStaff', 'blackExternal', 'id', 'white', 'black', 'result',
                 'reason', 'plies', 'createdAt', 'whitePlayerId', 'blackPlayerId', 'whiteSubmissionId',
                 'blackSubmissionId', 'whiteVersion', 'blackVersion', 'whiteCurrentVersion', 'blackCurrentVersion']
PLAYING_KEYS = ['whiteStaff', 'whiteExternal', 'blackStaff', 'blackExternal', 'id', 'status', 'white', 'black',
                'whitePlayerId', 'blackPlayerId', 'whiteVersion', 'blackVersion', 'whiteCurrentVersion',
                'blackCurrentVersion', 'createdAt', 'result', 'plies', 'reason']
REPLAY_KEYS = ['whiteStaff', 'whiteExternal', 'blackStaff', 'blackExternal', 'createdAt', 'rulesVersion',
               'timeControl', 'id', 'white', 'black', 'result', 'reason', 'frames', 'whitePlayerId', 'blackPlayerId',
               'whiteVersion', 'blackVersion', 'whiteCurrentVersion', 'blackCurrentVersion']
PLAYER_KEYS = ['staff', 'external', 'id', 'name', 'notes', 'rating', 'wins', 'draws', 'losses', 'games',
               'activeRecord', 'history', 'activeSubmissionId', 'activeVersion', 'provisional']
SUBMISSION_KEYS = ['artifactBytes', 'artifactSha256', 'autoActivate', 'createdAt', 'expandedBytes', 'id',
                   'reviewedAt', 'runtimeImage', 'sourceBytes', 'sourceRoot', 'sourceSha256', 'stats', 'status',
                   'statusMessage', 'teamId', 'validationWarnings', 'version']


class StubLeague:
    """What the server needs from the league."""

    def __init__(self):
        self.listeners = []
        self.ends_at = None
        self.paused = threading.Event()

    def scheduling_open(self):
        return True

    def changed(self):
        for fn in self.listeners:
            fn()

    def cancel(self, sub_id):
        return False


def seed(store, games_dir):
    """Teams, versions and finished games; returns {team id: active submission id} and a team token."""
    store.add_team('baseline.py', staff=True, fixed_rating=1000, team_id='baseline',
                   notes=['(baseline.py provided in the starting kit)'])
    for team_id, name in (('alpha', 'Alpha'), ('bravo', 'Bravo'), ('alphabet', 'Alphabet')):
        store.add_team(name, team_id=team_id)
    store.add_team('Hidden', team_id='hidden', hidden=True)
    subs = {}
    for team_id in ('baseline', 'alpha', 'bravo', 'alphabet', 'hidden'):
        sub_id, _ = store.add_submission(team_id, 'test')
        store.set_submission(sub_id, status='validated')
        store.activate(sub_id)
        subs[team_id] = sub_id
    extra, _ = store.add_submission('bravo', 'test')
    store.set_submission(extra, status='validated')
    os.makedirs(games_dir, exist_ok=True)
    plan = [('alpha', 'bravo', '1-0'), ('bravo', 'alpha', '1/2-1/2'), ('alpha', 'baseline', '1-0'),
            ('baseline', 'bravo', '0-1'), ('hidden', 'alpha', '0-1'), ('alphabet', 'alpha', '0-1'),
            ('alpha', 'alphabet', '1-0'), ('bravo', 'alphabet', '1-0')]
    for n, (white, black, result) in enumerate(plan, 1):
        game_id = f'game{n:04d}'
        store.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, state, white_name, black_name, '
                  'base, increment, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                  (game_id, store.next_seq(), white, black, subs[white], subs[black], 'playing',
                   store.team(white)['name'], store.team(black)['name'], 180, 2, core.now_iso()))
        failed = 'black' if n == 4 else None
        store.record_result(game_id, result, 'Bot stopped responding' if failed else 'King capturable', 40 + n,
                            failed_side=failed, raw_reason='Bot exited with code 1' if failed else None)
        core.write_json(os.path.join(games_dir, f'{game_id}.json'),
                        {'rulesVersion': 'fow-v1', 'timeControl': {'baseSeconds': 180.0, 'incrementSeconds': 2.0},
                         'frames': FRAMES})
        reports = [{'atMs': 1500, 'code': 'exited', 'side': 'black', 'phase': 'move', 'ply': 3,
                    'clockSeconds': 170.5, 'observation': None, 'received': None,
                    'transcript': [{'atMs': None, 'direction': 'input', 'text': 'fow'}], 'truncated': False}] if failed else []
        core.write_json(os.path.join(games_dir, f'{game_id}.private.json'),
                        {'studentReports': reports, 'warnings': [],
                         'protocol': {'events': [{'atMs': 10, 'ply': 0, 'side': 'white', 'direction': 'input',
                                                  'text': 'fow'}], 'truncated': False},
                         'privateDiagnostics': {'white': 'loaded /home/someone/model.onnx from 10.0.0.1:80\n\n',
                                                'black': 'hello'}})
    store.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, state, white_name, black_name, base, '
              'increment, created_at, started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
              ('playing1', store.next_seq(), 'alpha', 'bravo', subs['alpha'], subs['bravo'], 'playing', 'Alpha',
               'Bravo', 180, 2, core.now_iso(), core.now_iso()))
    return subs, store.team('alpha')['token']


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


class ServerTest(unittest.TestCase):
    rate_limits = False

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='fow_api_test_')
        cls.games_dir = os.path.join(cls.tmp, 'games')
        cls.saved_games_dir = server.GAMES_DIR
        server.GAMES_DIR = cls.games_dir
        cls.store = core.Store(os.path.join(cls.tmp, 'arena.db'))
        cls.subs, cls.token = seed(cls.store, cls.games_dir)
        cls.league = StubLeague()
        cls.httpd = server.make_server(cls.store, cls.league, port=0, rate_limits=cls.rate_limits)
        cls.base = f'http://127.0.0.1:{cls.httpd.server_address[1]}'
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        server.GAMES_DIR = cls.saved_games_dir
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, path, method='GET', token=None, headers=None, data=None):
        req = urllib.request.Request(self.base + path, method=method, data=data)
        if token:
            req.add_header('Authorization', f'Bearer {token}')
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with OPENER.open(req, timeout=10) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()

    def json(self, path, status=200, **kwargs):
        code, headers, body = self.call(path, **kwargs)
        self.assertEqual(code, status, f'{path}: {body[:300]!r}')
        self.assertEqual(headers['Content-Type'], 'application/json')
        return json.loads(body)


class PublicApi(ServerTest):
    def test_health_and_leaderboard(self):
        self.assertEqual(self.json('/api/health'), {'mode': 'live', 'status': 'ok', 'version': '0.1.0'})
        lb = self.json('/api/leaderboard')
        self.assertEqual(list(lb), ['mode', 'ratingSystem', 'ratingK', 'players', 'competitionEndsAt', 'schedulingOpen'])
        self.assertEqual(lb['ratingK'], 8.0)
        ids = [p['id'] for p in lb['players']]
        self.assertNotIn('hidden', ids)
        for p in lb['players']:
            self.assertEqual(list(p), PLAYER_KEYS)
            self.assertEqual(list(p['activeRecord']), ['games', 'wins', 'draws', 'losses'])
            self.assertEqual(p['games'], p['wins'] + p['draws'] + p['losses'])
        ratings = [p['rating'] for p in lb['players']]
        self.assertEqual(ratings, sorted(ratings, reverse=True))
        baseline = next(p for p in lb['players'] if p['id'] == 'baseline')
        self.assertEqual(baseline['rating'], 1000.0)
        self.assertFalse(baseline['provisional'])

    def test_history_and_matchups(self):
        h = self.json('/api/leaderboard/history')
        self.assertEqual(list(h), ['computedAt', 'games', 'ratingK', 'teams'])
        self.assertEqual(W.D(h), 'OK')
        self.assertEqual(h['games'], 8)   # every completed game, hidden teams included
        self.assertEqual([t['teamId'] for t in h['teams']], sorted(t['teamId'] for t in h['teams']))
        self.assertNotIn('hidden', [t['teamId'] for t in h['teams']])
        cells = self.json('/api/leaderboard/matchups')
        self.assertEqual(W.Hf(cells), 'OK')
        self.assertEqual([(c['row'], c['column']) for c in cells], sorted((c['row'], c['column']) for c in cells))
        self.assertFalse(any('hidden' in (c['row'], c['column']) for c in cells))
        current = self.json('/api/leaderboard/matchups?current=true')
        self.assertEqual(W.Hf(current), 'OK')

    def test_versions(self):
        page = self.json('/api/leaderboard/bravo/versions')
        self.assertEqual(W.Gf(page, 'bravo'), 'OK')
        self.assertEqual([v['version'] for v in page['versions']], [2, 1])
        self.assertEqual(list(page), ['staff', 'external', 'teamId', 'versions', 'nextCursor'])
        self.assertEqual(self.json('/api/leaderboard/hidden/versions', 404), {'error': 'Unknown team'})
        self.assertEqual(self.json('/api/leaderboard/nobody/versions', 404), {'error': 'Unknown team'})

    def test_games_pages(self):
        first = self.json('/api/games?limit=3')
        self.assertEqual(list(first), ['games', 'playing', 'nextCursor', 'sort', 'order', 'summary'])
        self.assertEqual(W.ol(first, None, limit=3), 'OK')
        self.assertEqual(W.Jc(first['playing']), 'OK')
        self.assertEqual(W.Kc(first['summary']), 'OK')
        self.assertEqual(list(first['games'][0]), GAME_ROW_KEYS)
        self.assertEqual(list(first['playing'][0]), PLAYING_KEYS)
        seen, cursor, page = [g['id'] for g in first['games']], first['nextCursor'], first
        while cursor:
            page = self.json('/api/games?limit=3&cursor=' + cursor)
            self.assertEqual(W.ol(page, cursor, limit=3), 'OK')
            self.assertIsNone(page['summary'])
            seen += [g['id'] for g in page['games']]
            cursor = page['nextCursor']
        self.assertEqual(sorted(seen), [f'game{n:04d}' for n in range(1, 9)])
        self.assertEqual(len(seen), len(set(seen)))
        for sort in ('white', 'black', 'result', 'plies', 'played'):
            for order in ('asc', 'desc'):
                page = self.json(f'/api/games?sort={sort}&order={order}&limit=50')
                self.assertEqual(W.ol(page, None, sort, order), 'OK', (sort, order))

    def test_games_search_and_summary(self):
        # a search is a case-insensitive substring of the name: "alpha" also finds "Alphabet"
        page = self.json('/api/games?white=alpha&black=bravo&colors=any')
        ids = {g['id'] for g in page['games']}
        self.assertEqual(ids, {'game0001', 'game0002', 'game0008'})
        s = page['summary']
        self.assertEqual(W.Kc(s), 'OK')
        self.assertEqual((s['team1']['wins'], s['team1']['draws'], s['team1']['losses']), (1, 1, 1))
        # "alpha" also matches "Alphabet": Alphabet v. Alpha games count as ambiguous for both searches
        page = self.json('/api/games?white=alpha&black=alpha&colors=any')
        self.assertEqual(W.Kc(page['summary']), 'OK')
        self.assertGreater(page['summary']['team1']['ambiguous'], 0)
        won = self.json('/api/games?white=Bravo&colors=any&outcome=team-won')
        self.assertTrue(all((g['white'] == 'Bravo') == (g['result'] == '1-0') for g in won['games']))
        self.assertEqual(self.json('/api/games?white=alpha+v1&colors=fixed')['summary']['total'], 4)   # Alpha and Alphabet as White

    def test_replay_and_diagnostics(self):
        replay = self.json('/api/games/game0001')
        self.assertEqual(W.Ee(replay), 'OK')
        self.assertEqual(list(replay), REPLAY_KEYS)
        diag = self.json('/api/games/game0004/diagnostics')
        self.assertEqual(list(diag), ['game', 'state', 'reports', 'warnings', 'message', 'replayAvailable', 'protocol'])
        self.assertEqual(diag['message'], 'Game protocol report.')
        report = diag['reports'][0]
        self.assertEqual(list(report), ['atMs', 'code', 'title', 'side', 'phase', 'ply', 'clockSeconds', 'observation',
                                        'received', 'expected', 'hint', 'transcript', 'truncated'])
        self.assertEqual(report['title'], 'Bot stopped responding')
        self.assertEqual(report['expected'], 'Keep the process alive until the game ends.')
        quiet = self.json('/api/games/game0001/diagnostics')
        self.assertEqual(quiet['message'], 'No protocol failure report was recorded for this game.')

    def test_error_texts(self):
        cases = [
            ('/api/games?limit=0', 400, 'json', {'error': 'Use a limit of 1–100 and a valid player id'}),
            ('/api/games?limit=101', 400, 'json', {'error': 'Use a limit of 1–100 and a valid player id'}),
            ('/api/games?player=a.b', 400, 'json', {'error': 'Use a limit of 1–100 and a valid player id'}),
            ('/api/games?limit=x', 400, 'text',
             'Failed to deserialize query string: limit: invalid digit found in string'),
            ('/api/games?limit=', 400, 'text',
             'Failed to deserialize query string: limit: cannot parse integer from empty string'),
            ('/api/games?limit=99999999999', 400, 'text',
             'Failed to deserialize query string: limit: number too large to fit in target type'),
            ('/api/games?sort=x', 400, 'text', 'Failed to deserialize query string: sort: unknown variant `x`, '
                                               'expected one of `white`, `black`, `result`, `plies`, `played`'),
            ('/api/games?order=x', 400, 'text',
             'Failed to deserialize query string: order: unknown variant `x`, expected `asc` or `desc`'),
            ('/api/games?colors=x', 400, 'text',
             'Failed to deserialize query string: colors: unknown variant `x`, expected `fixed` or `any`'),
            ('/api/games?outcome=all', 400, 'text', 'Failed to deserialize query string: outcome: unknown variant '
                                                    '`all`, expected one of `white`, `black`, `draw`, `decisive`, '
                                                    '`team-won`, `team-lost`'),
            ('/api/games?outcome=team-won', 400, 'json',
             {'error': 'Team outcomes require a team search in white and colors=any'}),
            ('/api/games?white=' + 'x' * 81, 400, 'json',
             {'error': 'Search must contain at most 80 printable characters'}),
            ('/api/games?cursor=g1.played.desc.5.4.0000000000000000', 400, 'json',
             {'error': 'Invalid archive cursor; refresh the games'}),
            ('/api/games/ABCDEFGH', 400, 'json',
             {'error': 'Game UID must contain exactly 8 lowercase ASCII letters or digits'}),
            ('/api/games/zzzzzzzz', 404, 'json', {'error': 'Completed replay not found'}),
            ('/api/games/zzzzzzzz/diagnostics', 404, 'json', {'error': 'Completed game not found'}),
            ('/api/nothing', 404, 'json', {'error': 'Unknown API endpoint'}),
            ('/ws', 400, 'text', "Connection header did not include 'upgrade'"),
        ]
        for path, status, kind, expected in cases:
            code, headers, body = self.call(path)
            self.assertEqual(code, status, path)
            if kind == 'json':
                self.assertEqual(headers['Content-Type'], 'application/json', path)
                self.assertEqual(json.loads(body), expected, path)
            else:
                self.assertEqual(headers['Content-Type'], 'text/plain; charset=utf-8', path)
                self.assertEqual(body.decode(), expected, path)
            self.assertRegex(headers['X-Request-Id'], r'^[a-f0-9]{32}$', path)

    def test_headers(self):
        code, headers, body = self.call('/api/leaderboard')
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(headers['Access-Control-Expose-Headers'], 'x-request-id,retry-after')
        self.assertNotIn(b': ', body[:200])   # compact JSON
        code, headers, _ = self.call('/api/health', method='HEAD')
        self.assertEqual(code, 200)
        code, headers, _ = self.call('/api/games', method='OPTIONS')
        self.assertEqual(code, 200)


class TeamApi(ServerTest):
    def test_submissions(self):
        data = self.json('/api/submissions', token=self.token)
        self.assertEqual(list(data), ['competitionEndsAt', 'limits', 'submissions', 'submissionsOpen', 'team',
                                      'teamRating'])
        self.assertEqual(data['limits'], {'maxEntries': 10000, 'maxExpandedBytes': 536870912, 'maxPending': 2,
                                          'maxVersions': 100, 'maxZipBytes': 134217728, 'minIntervalSeconds': 30})
        self.assertEqual(list(data['team']), ['external', 'id', 'name', 'notes', 'staff'])
        self.assertEqual(list(data['teamRating']), ['games', 'rating'])
        sub = data['submissions'][0]
        self.assertEqual(list(sub), SUBMISSION_KEYS)
        self.assertEqual(list(sub['stats']), ['draws', 'games', 'losses', 'wins'])
        self.assertRegex(sub['runtimeImage'], r'^sha256:[0-9a-f]{64}$')
        self.assertEqual(self.json('/api/submissions', 401, token='wrong'), {'error': 'Invalid team token.'})

    def test_game_logs(self):
        logs = self.json('/api/games/game0001/logs', token=self.token)
        self.assertEqual(list(logs), ['available', 'game', 'side', 'stderr', 'team', 'warnings'])
        self.assertEqual(logs['stderr'], 'loaded [path or address omitted] from [path or address omitted]')
        self.assertEqual(self.json('/api/games/game0008/logs', 403, token=self.token),
                         {'error': 'This team did not play in this game.'})
        self.json('/api/games/game0001/logs', 401)

    def wait_for(self, sql):
        for _ in range(100):   # the log row is written just after the answer is sent
            row = self.store.one(sql)
            if row is not None:
                return row
            threading.Event().wait(0.02)
        self.fail(sql)

    def test_requests_are_logged(self):
        self.call('/api/health')
        row = self.wait_for("SELECT * FROM requests WHERE route='/api/health' ORDER BY at DESC")
        self.assertEqual(row['status'], 200)
        self.assertEqual(row['kind'], 'public')
        self.assertRegex(row['id'], r'^[0-9a-f]{32}$')
        self.call('/api/submissions', token=self.token, headers={'X-Fow-Browser-Id': 'ab' * 16})
        row = self.wait_for("SELECT * FROM identities WHERE kind='browser'")
        self.assertEqual((row['key'], row['team']), ('ab' * 16, 'alpha'))
        row = self.wait_for("SELECT * FROM requests WHERE route='/api/submissions' AND team='alpha'")
        self.assertEqual(row['kind'], 'team')


class StaticFiles(ServerTest):
    def test_paths(self):
        code, headers, _ = self.call('/')
        self.assertEqual((code, headers['Location']), (302, '/fow/'))
        code, headers, _ = self.call('/fow/')
        self.assertEqual(code, 302)
        self.assertTrue(headers['Location'].startswith('/fow/?api=http%3A%2F%2F127.0.0.1%3A'))
        code, headers, body = self.call('/fow/?api=x')
        self.assertEqual((code, headers['Content-Type']), (200, 'text/html; charset=utf-8'))
        self.assertIn(b'./assets/main-', body)
        code, _, body = self.call('/fow/admin/?api=x')
        self.assertEqual(code, 200)
        code, _, body = self.call('/index.html')
        self.assertIn(b'MIT 6.7980', body)
        for path, ctype in (('/fow/fonts/SourceSans3-Regular.ttf', 'font/ttf'),
                            ('/fow/fonts/SourceSans3-Bold.ttf', 'font/ttf'),
                            ('/fow/admin/fonts/SourceSans3-Bold.ttf', 'font/ttf'),
                            ('/fow/starter/starter.zip', 'application/zip'),
                            ('/fow/starter/GPL-2.0.txt', 'text/plain; charset=utf-8'),
                            ('/fow/pieces/wK.svg', 'image/svg+xml'),
                            ('/fow/openapi.json', 'application/json')):
            code, headers, _ = self.call(path)
            self.assertEqual((code, headers['Content-Type']), (200, ctype), path)
        for path in ('/nope', '/fow/nope.js', '/fow/../core.py', '/admin/'):
            self.assertEqual(self.call(path)[0], 404, path)

    def test_caching_and_gzip(self):
        assets = os.listdir(os.path.join(ARENA, 'web', 'assets'))
        main = next(a for a in assets if a.startswith('main-') and a.endswith('.js'))
        code, headers, body = self.call('/fow/assets/' + main, headers={'Accept-Encoding': 'gzip'})
        self.assertEqual(headers['Cache-Control'], 'public, max-age=31536000, immutable')
        self.assertEqual(headers['Content-Encoding'], 'gzip')
        with open(os.path.join(ARENA, 'web', 'assets', main), 'rb') as f:
            self.assertEqual(gzip.decompress(body), f.read())
        code, headers, _ = self.call('/fow/api.html')
        self.assertEqual(headers['Cache-Control'], 'no-cache')
        code, _, _ = self.call('/fow/api.html', headers={'If-None-Match': headers['ETag']})
        self.assertEqual(code, 304)


class LiveUpdates(ServerTest):
    def test_websocket(self):
        port = int(self.base.rsplit(':', 1)[1])
        sock = socket.create_connection(('127.0.0.1', port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f'GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                      f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
        head = b''
        while b'\r\n\r\n' not in head:
            head += sock.recv(1024)
        self.assertTrue(head.startswith(b'HTTP/1.1 101'))
        for _ in range(50):   # wait until the server has registered the socket
            if server.Handler.sockets:
                break
            threading.Event().wait(0.05)
        self.league.changed()
        frame = sock.recv(1024)
        self.assertEqual(frame[0], 0x81)
        self.assertEqual(frame[2:2 + frame[1]], b'{"type":"invalidate"}')
        mask = os.urandom(4)
        sock.sendall(bytes([0x88, 0x80]) + mask)   # a masked, empty close frame
        reply = sock.recv(16)
        self.assertEqual(reply[:1], b'\x88')
        sock.close()


class RateLimits(ServerTest):
    rate_limits = True

    def test_game_searches_are_limited(self):
        codes = []
        for _ in range(12):
            code, headers, body = self.call('/api/games?limit=1')
            codes.append(code)
            if code == 429:
                self.assertEqual(headers['Retry-After'], '1')
                self.assertRegex(headers['X-Request-Id'], r'^[a-f0-9]{32}$')
        self.assertEqual(codes[:8], [200] * 8)
        self.assertIn(429, codes[8:])


class Sampling(unittest.TestCase):
    def test_history_downsampling(self):
        points = list(range(1500))
        kept = server.downsample(points)
        self.assertLessEqual(len(kept), 602)
        self.assertEqual((kept[0], kept[-1]), (0, 1499))
        self.assertEqual(server.downsample(points[:600]), points[:600])

    def test_redaction(self):
        self.assertEqual(core.redact_paths('fowcore loaded /tmp/x/fowcore.so\n'),
                         'fowcore loaded [path or address omitted]')
        self.assertEqual(core.redact_paths('PIMC=1/1 risk=0.000/1'), 'PIMC=1/1 risk=0.000/1')
        self.assertTrue(re.fullmatch(r'[0-9a-f]{32}', core.new_request_id()))


if __name__ == '__main__':
    unittest.main()
