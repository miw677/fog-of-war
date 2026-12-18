"""Tests of the staff dashboard API (arena/admin.py).

Run from the museum folder:
    python3 -m unittest discover -s arena/tests -p 'test_admin.py'
or  python3 arena/tests/test_admin.py

Each test builds a temporary database (teams, submissions, an uploaded ZIP, games, jobs, the request log, the
sign-in history and resource samples), calls Admin.handle like server.py does, and checks every response with
Python ports of the dashboard's own validators (web/assets/instructor-status-DXJUfW-5.js; the name and character
offset of each original function are given in the docstrings). JavaScript truthiness is kept: an empty object is
true there.
"""
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime

ARENA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ARENA)

import core  # noqa: E402
import admin as admin_module  # noqa: E402
from admin import Admin  # noqa: E402

MAX_SAFE = 2 ** 53 - 1
BROWSER_A = '9f86d081884c7d659a2feaa0c55ad015'
BROWSER_B = '0f1e2d3c4b5a69788796a5b4c3d2e1f0'
MY_TEAM = '0123456789abcdef0123456789abcdef'
CRASHY = 'c0ffee00c0ffee00c0ffee00c0ffee00'


# --- ports of the dashboard's validators ---------------------------------------------------------------
def truthy(x):
    """JavaScript truthiness."""
    if x is None or x is False:
        return False
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return x != 0 and not (isinstance(x, float) and math.isnan(x))
    if isinstance(x, str):
        return x != ''
    return True


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_finite(x):
    return is_num(x) and math.isfinite(x)


def is_safe_int(x):
    return is_finite(x) and float(x).is_integer() and abs(x) <= MAX_SAFE


def date_parse_ok(s):
    """A stand-in for Number.isFinite(Date.parse(s)) for RFC 3339 strings."""
    if not isinstance(s, str):
        return False
    t = s.replace('Z', '+00:00')
    t = re.sub(r'\.(\d{6})\d+', r'.\1', t)          # Python reads at most 6 fraction digits
    try:
        datetime.fromisoformat(t)
        return True
    except ValueError:
        return False


def is_obj(x):
    return isinstance(x, dict)


def on(e, t):
    """admin@2166 on: 1..t printable code points."""
    return bool(e.strip()) and len(e) <= t and all(ord(c) >= 32 and (ord(c) < 127 or ord(c) > 159) for c in e)


def sn(t):
    """admin@2291 sn: one team of the team list."""
    return (is_obj(t) and isinstance(t.get('id'), str) and re.fullmatch(r'[A-Za-z0-9_-]{1,70}', t['id']) is not None
            and isinstance(t.get('name'), str) and isinstance(t.get('hidden'), bool)
            and isinstance(t.get('staff'), bool) and isinstance(t.get('external'), bool) and on(t['name'], 25)
            and isinstance(t.get('notes'), list) and all(isinstance(n, str) and on(n, 512) for n in t['notes'])
            and sum(len(n) for n in t['notes']) <= 4096
            and isinstance(t.get('members'), list) and all(isinstance(m, str) and on(m, 128) for m in t['members'])
            and isinstance(t.get('token'), str) and re.fullmatch(r'[\x21-\x7e]{32,256}', t['token']) is not None)


def fn_hours(e):
    """admin@30333 Fn: an integer 1..48."""
    return is_num(e) and float(e).is_integer() and 1 <= e <= 48


def bn(n):
    """admin@30708 Bn: the games matrix (raises ValueError)."""
    def fail():
        raise ValueError('The arena returned unexpected game counts.')
    if not is_obj(n):
        fail()
    if (not is_safe_int(n.get('at')) or not is_safe_int(n.get('since')) or abs(n['at']) > 864e13
            or abs(n['since']) > 864e13 or not fn_hours(n.get('hours')) or n['at'] - n['since'] != n['hours'] * 36e5
            or not is_safe_int(n.get('totalGames')) or n['totalGames'] < 0 or not isinstance(n.get('teams'), list)
            or len(n['teams']) > 128 or not isinstance(n.get('matchups'), list) or len(n['matchups']) > 8128):
        fail()
    ids = set()
    for t in n['teams']:
        if (not is_obj(t) or not isinstance(t.get('id'), str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,70}', t['id'])
                or t['id'] in ids or not isinstance(t.get('name'), str) or not t['name'].strip()
                or len(t['name']) > 25 or not isinstance(t.get('staff'), bool)
                or not isinstance(t.get('external'), bool) or not isinstance(t.get('hidden'), bool)):
            fail()
        ids.add(t['id'])
    seen, total = {}, 0
    for m in n['matchups']:
        if not is_obj(m):
            fail()
        r, c, g = m.get('row'), m.get('column'), m.get('games')
        if r not in ids or c not in ids or r == c or not is_safe_int(g) or g <= 0 or c in seen.get(r, set()):
            fail()
        seen.setdefault(r, set()).add(c)
        seen.setdefault(c, set()).add(r)
        total += g
    if total != n['totalGames']:
        fail()


def gn(t):
    """admin@39689 Gn: the request history (raises ValueError)."""
    ok = (truthy(t) and isinstance(t.get('items'), list)
          and all(truthy(e) and isinstance(e.get('requestId'), str) and isinstance(e.get('route'), str)
                  and isinstance(e.get('method'), str) and is_num(e.get('status')) for e in t['items'])
          and ('nextCursor' in t and (t['nextCursor'] is None or (is_safe_int(t['nextCursor'])
                                                                  and t['nextCursor'] > 0)))
          and is_safe_int(t.get('retainedRequests')) and is_safe_int(t.get('retentionDays'))
          and truthy(t.get('ipTeams')) and truthy(t.get('browserTeams')))
    if not ok:
        raise ValueError('The arena returned an unreadable request history.')


def un_fields(e):
    """admin@39159 Un: the detail fields of one request (None means "Details unavailable")."""
    def fields(x):
        if not isinstance(x, list) or not all(is_obj(f) and isinstance(f.get('name'), str)
                                              and isinstance(f.get('value'), str)
                                              and isinstance(f.get('redacted'), bool)
                                              and isinstance(f.get('truncated'), bool) for f in x):
            return None
        return x
    body = e.get('body') if is_obj(e.get('body')) else {}
    return fields(e.get('pathParameters')), fields(e.get('query')), fields(body.get('fields'))


def tr(e):
    """admin@52421 tr: request timings (raises ValueError)."""
    def fail():
        raise ValueError('The arena returned unreadable request timings.')

    def nn(x):
        return is_safe_int(x) and x >= 0

    def rr(x):
        return is_finite(x) and x >= 0
    if not is_obj(e):
        fail()
    o = e.get('bucketsUpperMs')
    if (not isinstance(o, list) or len(o) < 2 or len(o) > 32 or o[-1] is not None
            or not all(is_finite(v) and v > (0 if i == 0 else o[i - 1]) for i, v in enumerate(o[:-1]))):
        fail()

    def s(x):
        if (not is_obj(x) or not nn(x.get('count')) or not isinstance(x.get('histogram'), list)
                or len(x['histogram']) != len(o) or not all(nn(h) for h in x['histogram'])
                or sum(x['histogram']) != x['count']):
            return False
        return all((k in x and x[k] is None) if x['count'] == 0 else rr(x.get(k))
                   for k in ('meanMs', 'p50Ms', 'p95Ms', 'p99Ms', 'maxMs'))

    def c(x):
        return (is_obj(x) and all(nn(x.get(k)) for k in ('handled', 'successes', 'clientErrors', 'serverErrors',
                                                          'rateLimited', 'busy'))
                and all(s(x.get(k)) for k in ('total', 'handler', 'logging', 'databaseWait')))
    if (not is_num(e.get('windowSeconds')) or e['windowSeconds'] not in (300, 900, 3600)
            or not date_parse_ok(e.get('collectedSince')) or not date_parse_ok(e.get('from'))
            or not date_parse_ok(e.get('to')) or not nn(e.get('resolutionSeconds')) or e['resolutionSeconds'] == 0
            or not rr(e.get('percentileRelativeError')) or e['percentileRelativeError'] > 1
            or not rr(e.get('percentileResolutionMs')) or e['percentileResolutionMs'] == 0 or not c(e.get('overall'))
            or not isinstance(e.get('routes'), list) or len(e['routes']) > 1024
            or not all(is_obj(r) and isinstance(r.get('method'), str) and isinstance(r.get('route'), str) and c(r)
                       for r in e['routes'])):
        fail()


def yf(s):
    """admin@178332 Yf: a date string ending in Z or +hh:mm/-hh:mm."""
    return isinstance(s, str) and re.search(r'(?:Z|[+-]\d\d:\d\d)$', s) is not None and date_parse_ok(s)


def xf(e, job_id):
    """admin@178474 Xf: a job log (raises ValueError)."""
    def fail():
        raise ValueError('The arena returned an invalid job log response.')
    if (not is_obj(e) or e.get('id') != job_id or not isinstance(e.get('state'), str)
            or not isinstance(e.get('kind'), str) or not isinstance(e.get('logs'), str)):
        fail()
    r = e.get('diagnostics')
    if (not is_obj(r) or str(r.get('status')) not in ('available', 'unavailable')
            or not is_safe_int(r.get('retentionDays')) or r['retentionDays'] <= 0
            or not isinstance(r.get('attempts'), list)
            or not all(is_obj(a) and is_safe_int(a.get('attempt')) and a['attempt'] > 0
                       and isinstance(a.get('workerId'), str) and yf(a.get('receivedAt')) and yf(a.get('expiresAt'))
                       and isinstance(a.get('logs'), str) for a in r['attempts'])):
        fail()


def cf(e):
    """admin@163346 Cf: job durations; True when the charts are shown."""
    if not is_obj(e):
        return False

    def n(x):
        return is_finite(x) and x >= 0

    def r(x):
        if (not is_obj(x) or not is_safe_int(x.get('count')) or x['count'] < 0 or not isinstance(x.get('bins'), list)
                or len(x['bins']) > 13):
            return False
        if x['count'] == 0:
            return len(x['bins']) == 0 and 'medianSeconds' in x and x['medianSeconds'] is None \
                and 'p95Seconds' in x and x['p95Seconds'] is None
        if not x['bins'] or not n(x.get('medianSeconds')) or not n(x.get('p95Seconds')):
            return False
        return (all(is_obj(b) and n(b.get('fromSeconds')) and n(b.get('toSeconds'))
                    and b['toSeconds'] > b['fromSeconds'] and is_safe_int(b.get('count')) and b['count'] >= 0
                    and b['fromSeconds'] == (x['bins'][i - 1]['toSeconds'] if i else 0)
                    for i, b in enumerate(x['bins']))
                and sum(b['count'] for b in x['bins']) == x['count'])
    return n(e.get('since')) and n(e.get('until')) and e['since'] <= e['until'] and r(e.get('play')) \
        and r(e.get('compile'))


def ff(t):
    """admin@166996 Ff: Elo history cache jobs; True when the charts are shown."""
    def kf(x):
        return is_finite(x) and x >= 0

    def af(x):
        return kf(x) and is_safe_int(x)

    def jf(x):
        return af(x) and abs(x) <= 864e13

    def mf(x):
        return x is None or af(x)

    def nf(x):
        return is_obj(x) and jf(x.get('at')) and kf(x.get('durationMs')) and mf(x.get('games', 0.5)) \
            and mf(x.get('totalGames', 0.5))
    if not is_obj(t):
        return False
    running = t.get('running', 'missing')
    if (t.get('available') is not True or not isinstance(t.get('persistenceHealthy'), bool) or not jf(t.get('since'))
            or not jf(t.get('until')) or t['since'] > t['until'] or not truthy(t.get('groups'))
            or not isinstance(t.get('recent'), list) or len(t['recent']) > 20
            or (running is not None and (not is_obj(running) or not jf(running.get('startedAt'))
                                         or not kf(running.get('elapsedMs'))))):
        return False
    for k in ('rebuild', 'incremental', 'check'):
        g = t['groups'].get(k)
        if (not is_obj(g) or not af(g.get('count')) or not af(g.get('failed')) or g['failed'] > g['count']
                or not isinstance(g.get('points'), list) or len(g['points']) > 722):
            return False
        if not g['count']:
            if (g.get('latest', 0) is not None or g.get('maxDurationMs', 0) is not None
                    or g.get('p95DurationMs', 0) is not None or g['points']):
                return False
        elif (not g.get('latest') or not nf(g['latest']) or not kf(g.get('maxDurationMs'))
              or not kf(g.get('p95DurationMs')) or g['p95DurationMs'] > g['maxDurationMs']):
            return False
        pts = g['points']
        if (not all(is_obj(p) and jf(p.get('at')) and kf(p.get('maxDurationMs')) and af(p.get('count'))
                    and p['count'] > 0 and (i == 0 or p['at'] > pts[i - 1]['at']) for i, p in enumerate(pts))
                or sum(p['count'] for p in pts) != g['count']):
            return False
    return all(nf(r) and r.get('kind') in ('rebuild', 'incremental', 'check', 'refresh')
               and r.get('status') in ('succeeded', 'failed') and r.get('trigger') in ('automatic', 'manual')
               for r in t['recent'])


def status_checks(c):
    """admin@193933 plus the fields that the overview, security and diagnostics panels dereference (a missing one
    breaks the panel; a missing security.unreviewed blanks the whole app through main's nav badge)."""
    errors = []
    if not (truthy(c.get('security')) and truthy(c.get('telemetry')) and truthy(c.get('queue'))):
        return ['security/telemetry/queue must be truthy (admin@193933)']
    sec, tel, q = c['security'], c['telemetry'], c['queue']
    need = [(is_num(sec.get('unreviewed')), 'security.unreviewed number'),
            (isinstance(sec.get('items'), list), 'security.items array'),
            (is_num(sec.get('omitted')), 'security.omitted number'),
            (is_obj(c.get('submissions')) and all(is_num(v) for v in c['submissions'].values()),
             'submissions object of numbers'),
            (is_num(c.get('games')), 'games number'),
            (is_num(c.get('registeredTeams')), 'registeredTeams number'),
            (isinstance(c.get('submissionsOpen'), bool), 'submissionsOpen bool'),
            (is_obj(q.get('states')), 'queue.states object'), (is_num(q.get('expiredLeases')), 'queue.expiredLeases'),
            (isinstance(tel.get('workers'), list), 'telemetry.workers array'),
            (is_safe_int(tel.get('uptimeSeconds')), 'telemetry.uptimeSeconds whole number (_p prints it)'),
            (all(is_num(tel.get(k)) for k in ('requests', 'authRejections', 'clientErrors', 'serverErrors')),
             'telemetry request counters'),
            (date_parse_ok(c.get('at')), 'at RFC 3339 string')]
    errors += [msg for ok, msg in need if not ok]
    history = sec.get('identityHistory')
    if not (is_obj(history) and is_obj(history.get('ipTeams')) and is_obj(history.get('browserTeams'))):
        errors.append('security.identityHistory {available, ipTeams, browserTeams}')
    for item in sec.get('items') or []:
        if not (isinstance(item.get('teams'), list) and isinstance(item.get('jobIds'), list)):
            errors.append(f'security item {item.get("id")}: teams and jobIds arrays')
        if item.get('kind') in ('authentication', 'shared_browser') and not isinstance(item.get('origins'), list):
            errors.append(f'security item {item.get("id")}: origins array')
        if item.get('kind') not in ('authentication', 'shared_browser', 'monitoring') and \
                not isinstance(item.get('uploads'), list):
            errors.append(f'security item {item.get("id")}: uploads array')
        if not re.fullmatch(r'[a-f0-9]{64}', str(item.get('id'))):
            errors.append('security item id must be 64 hex (mn, admin@4653)')
        if not all(is_num(item.get(k)) for k in ('count', 'firstAt', 'lastAt')):
            errors.append(f'security item {item.get("id")}: count, firstAt, lastAt numbers')
        if item.get('acknowledgedAt') is not None and not is_num(item['acknowledgedAt']):
            errors.append(f'security item {item.get("id")}: acknowledgedAt null or seconds')
        for origin in item.get('origins') or []:
            if not (is_num(origin.get('at')) and isinstance(origin.get('requestId'), str)):
                errors.append(f'security item {item.get("id")}: origin at/requestId')
    for w in c.get('workerActivity') or []:
        if w.get('state') not in ('idle', 'busy', 'unresponsive', 'expired'):
            errors.append('workerActivity[].state')
        if w.get('job') is not None and not isinstance(w['job'].get('participants'), list):
            errors.append('workerActivity[].job.participants array')
    for w in tel.get('workers') or []:
        if not (isinstance(w.get('recent'), bool) and is_num(w.get('lastSeen')) and isinstance(w.get('samples'), list)):
            errors.append('telemetry.workers[] {recent, lastSeen, samples}')
    for key in ('submissionHistory', 'gameHistory'):
        points = c.get(key)
        if not (isinstance(points, list) and all(is_safe_int(p.get('at')) and is_num(p.get('count')) for p in points)):
            errors.append(f'{key}: [{{at ms, count}}]')
    disk = c.get('diskUsage')
    if not (is_obj(disk) and isinstance(disk.get('available'), bool) and isinstance(disk.get('points'), list)
            and all(is_safe_int(p.get('at')) and is_num(p.get('bytes')) for p in disk['points'])):
        errors.append('diskUsage {available, points: [{at ms, bytes}]}')
    if not cf(c.get('jobDurations')):
        errors.append('jobDurations fails Cf (charts replaced by "unavailable")')
    if not ff(c.get('eloHistoryJobs')):
        errors.append('eloHistoryJobs fails Ff (charts replaced by "unavailable")')
    return errors


# --- the test arena --------------------------------------------------------------------------------------
class StubLeague:
    """The parts of the league that the dashboard reads."""

    def __init__(self):
        now = time.time()
        self.started_at = now - 3600
        self.changes = 0
        self.open = True
        self.status = [{'id': 'league-0', 'lastSeen': int(now - 2), 'state': 'busy',
                        'job': {'id': 'match-running', 'kind': 'match', 'stage': 'playing',
                                'participants': [{'team': 'justin_v35', 'version': 1},
                                                 {'team': 'baseline.py', 'version': 1}],
                                'startedAt': int(now - 95), 'stageStartedAt': int(now - 94)}},
                       {'id': 'league-1', 'lastSeen': int(now - 5), 'state': 'idle', 'job': None}]

    def worker_status(self):
        return self.status

    def scheduling_open(self):
        return self.open

    def changed(self):
        self.changes += 1


class ArenaCase(unittest.TestCase):
    """A small arena: five teams, games, jobs, requests, sign-ins and samples."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='fow-admin-test-')
        self.store = core.Store(os.path.join(self.tmp, 'arena.db'))
        self.store.db.execute('PRAGMA synchronous=OFF')          # a throwaway database: no need to wait for the disk
        self.token = self.store.set_admin_token()
        self.league = StubLeague()
        self.admin = Admin(self.store, self.league)
        self.assertEqual(self.admin.uploads_dir, os.path.join(self.tmp, 'uploads'))
        self.now = time.time()
        s = self.store
        s.add_team('baseline.py', staff=True, fixed_rating=1000, team_id='baseline',
                   notes=['(baseline.py provided in the starting kit)'])
        s.add_team('justin_v35', team_id='justin-v35', notes=['Course arena v25'])
        s.add_team('Champion imitation', team_id='champion-imitation')
        s.add_team('My team', team_id=MY_TEAM, members=['Student One', 'Student Two'], hidden=True)
        s.add_team('Crashy', team_id=CRASHY)
        for team_id, rating in (('justin-v35', 1700), ('champion-imitation', 1600), (MY_TEAM, 1550),
                                (CRASHY, 1400)):
            s.run('UPDATE teams SET rating=? WHERE id=?', (rating, team_id))
        for team_id in ('baseline', 'justin-v35', 'champion-imitation', MY_TEAM, CRASHY):
            sub_id, _ = s.add_submission(team_id, 'museum:test', status='validated')
            s.set_submission(sub_id, created_at=core.now_iso(self.now - 2 * 86400))
            s.activate(sub_id)
        # an upload of My team that failed validation, with its ZIP and its build job
        self.upload_request = self.add_request(self.now - 4000, 'POST', '/api/submissions', status=200,
                                               browser=BROWSER_A, team=MY_TEAM)
        self.upload_id, _ = s.add_submission(MY_TEAM, 'upload', status='rejected')
        self.build_job = f'build-{self.upload_id}'
        s.set_submission(self.upload_id, status_message='Validation failed: Illegal move', source_bytes=22,
                         created_at=core.now_iso(self.now - 4000),
                         job_id=self.build_job, uploaded_from=self.upload_request, logs='$ bash build.sh\nok')
        os.makedirs(os.path.join(self.tmp, 'uploads'))
        self.zip_bytes = b'PK\x05\x06' + b'\x00' * 18
        with open(os.path.join(self.tmp, 'uploads', f'{self.upload_id}.zip'), 'wb') as f:
            f.write(self.zip_bytes)
        s.add_job(self.build_job, 'build', [{'team': 'My team', 'version': 2}], [MY_TEAM], submission=self.upload_id)
        s.set_job(self.build_job, state='failed', worker='league-0', attempts=2, queued_at=self.now - 4000,
                  started_at=self.now - 3900, stage_started_at=self.now - 3900, finished_at=self.now - 3700, failed=1,
                  logs='Validation failed: Illegal move',
                  attempt_logs=json.dumps([self.attempt(1, 'league-0', self.now - 3850, 'first attempt output'),
                                           self.attempt(2, 'league-1', self.now - 3700, 'second attempt output')]))
        # games: Crashy fails five games in a row within 30 minutes; one game is older than a day
        self.add_game(CRASHY, 'baseline', '0-1', 60)
        self.crash_games = [self.add_game(CRASHY, 'baseline', '0-1', m, failed_side='white')
                            for m in (25, 20, 15, 10, 5)]
        self.add_game('justin-v35', 'champion-imitation', '1-0', 50)
        self.add_game('champion-imitation', 'justin-v35', '1/2-1/2', 40)
        self.add_game('justin-v35', 'baseline', '1-0', 30)
        self.add_game(MY_TEAM, 'justin-v35', '0-1', 35, failed_side='white', reason='Illegal move')
        self.add_game('justin-v35', 'champion-imitation', '0-1', 30 * 60)
        # running, queued and stale jobs
        s.add_job('match-running', 'match', [{'team': 'justin_v35', 'version': 1}, {'team': 'baseline.py',
                                                                                   'version': 1}],
                  ['justin-v35', 'baseline'])
        s.start_job('match-running', 'league-0', 'playing', 900)
        s.set_job('match-running', started_at=self.now - 95, stage_started_at=self.now - 94)
        s.add_job('match-queued', 'match', [{'team': 'Crashy', 'version': 1}, {'team': 'justin_v35', 'version': 1}],
                  [CRASHY, 'justin-v35'])
        s.add_job('match-stale', 'match', [{'team': 'Champion imitation', 'version': 1},
                                           {'team': 'baseline.py', 'version': 1}], ['champion-imitation', 'baseline'])
        s.set_job('match-stale', state='leased', worker='league-9', attempts=1, started_at=self.now - 2000,
                  stage_started_at=self.now - 2000, lease_expires_at=self.now - 100, stage='playing')
        # the request log: normal traffic, errors, rejected team tokens and signed-in requests
        for i in range(30):
            self.add_request(self.now - 200 + i, route='/api/games', duration=1.0 + i, browser=BROWSER_A)
        self.add_request(self.now - 150, route='/api/games/{id}', status=404, params=[('id', 'zzzzzzzz')])
        self.add_request(self.now - 140, route='/api/leaderboard', status=500, duration=40)
        self.add_request(self.now - 130, route='/api/leaderboard', status=503, busy=1)
        self.add_request(self.now - 120, route='/api/leaderboard', status=429, rate_limited=1)
        self.rejected = [self.add_request(self.now - t, route='/api/submissions', status=401, browser=BROWSER_A,
                                          auth_rejected=1) for t in (300, 240, 200)]
        self.add_request(self.now - 100, route='/api/submissions', status=401, ip='10.0.0.9', auth_rejected=1)
        self.add_request(self.now - 90, route='/api/submissions', team=MY_TEAM, browser=BROWSER_B)
        self.add_request(self.now - 80, route='/api/submissions', team=CRASHY, browser=BROWSER_B, ip='10.0.0.7')
        self.add_request(self.now - 70, 'POST', '/api/admin/teams/{id}/visibility', params=[('id', MY_TEAM)])
        # the sign-in history: browser B signed in as two teams
        for kind, key, team, ip in (('ip', '127.0.0.1', MY_TEAM, None), ('browser', BROWSER_A, MY_TEAM, '127.0.0.1'),
                                    ('browser', BROWSER_B, MY_TEAM, '127.0.0.1'),
                                    ('browser', BROWSER_B, CRASHY, '10.0.0.7'), ('ip', '10.0.0.7', CRASHY, None)):
            self.add_identity(kind, key, team, ip)
        s.add_sample('worker', 'league-0', {'cpuPercent': 150.5, 'memoryPercent': 12.5}, at=self.now - 30)
        s.add_sample('disk', 'data', {'bytes': 123456}, at=self.now - 30)

    def tearDown(self):
        self.store.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- builders ---------------------------------------------------------------------------------------
    @staticmethod
    def attempt(number, worker, at, logs, days=14):
        """One attempt log, as league.py records it."""
        return {'attempt': number, 'workerId': worker, 'receivedAt': core.now_iso(at),
                'expiresAt': core.now_iso(at + days * 86400), 'logs': logs}

    def add_game(self, white, black, result, minutes_ago, failed_side=None, reason='Checkmate', state='done'):
        s = self.store
        game_id = core.new_game_id()
        at = self.now - minutes_ago * 60
        ws, bs = s.active_submission(white), s.active_submission(black)
        names = {t['id']: t['name'] for t in s.q('SELECT id, name FROM teams')}
        job_id = f'match-{game_id}'
        s.run('INSERT INTO games(id, seq, white, black, white_sub, black_sub, result, reason, raw_reason, plies, '
              'created_at, created_ms, state, failed_side, base, increment, done_seq, white_name, black_name, job_id) '
              'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
              (game_id, s.next_seq(), white, black, ws['id'], bs['id'], result, reason, reason, 40,
               core.now_iso(at), int(at * 1000), state, failed_side, 180, 2,
               s.next_seq('done_seq') if state == 'done' else None, names[white], names[black], job_id))
        s.add_job(job_id, 'match', [{'team': names[white], 'version': ws['version']},
                                    {'team': names[black], 'version': bs['version']}], [white, black], game=game_id)
        s.set_job(job_id, state='completed', worker='league-1', attempts=1, queued_at=at - 300, started_at=at - 250,
                  stage_started_at=at - 250, finished_at=at, logs='',
                  attempt_logs=json.dumps([self.attempt(1, 'league-1', at, 'referee output')]))
        return game_id

    def add_request(self, at, method='GET', route='/api/games', status=200, duration=3.0, ip='127.0.0.1',
                    browser=None, team=None, auth_rejected=0, busy=0, rate_limited=0, params=()):
        request_id = core.new_request_id()
        path = route
        for name, value in params:
            path = path.replace('{' + name + '}', value)
        path_params = [{'name': n, 'value': v, 'redacted': False, 'truncated': False} for n, v in params]
        self.store.run('INSERT INTO requests(id, at, method, route, path, status, duration_ms, handler_ms, logging_ms, '
                       'db_wait_ms, ip, ip_source, browser, team, kind, path_params, query, auth_rejected, busy, '
                       'rate_limited) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (request_id, at, method, route, path, status, duration, duration * 0.8, 0.1, 0.0, ip, 'peer',
                        browser, team, 'public', json.dumps(path_params),
                        json.dumps([{'name': 'limit', 'value': '50', 'redacted': False, 'truncated': False}]),
                        auth_rejected, busy, rate_limited))
        return request_id

    def add_identity(self, kind, key, team, last_ip=None, first=None, last=None):
        self.store.run('INSERT OR REPLACE INTO identities(kind, key, team, first_seen, last_seen, last_ip) '
                       'VALUES(?,?,?,?,?,?)', (kind, key, team, first or self.now - 86400, last or self.now - 60,
                                               last_ip))

    # --- calling the API --------------------------------------------------------------------------------
    def call(self, method, path, body=None, token='admin', query=None):
        parts = path.split('?')[0].split('/')
        q = {}
        if '?' in path:
            for pair in path.split('?', 1)[1].split('&'):
                name, _, value = pair.partition('=')
                q.setdefault(name, []).append(value)
        q.update(query or {})
        raw = body if isinstance(body, bytes) else (b'' if body is None else json.dumps(body).encode())
        status, payload, ctype, headers = self.admin.handle(method, parts, q, raw,
                                                            self.token if token == 'admin' else token,
                                                            '127.0.0.1', BROWSER_A, 'f' * 32)
        if not isinstance(payload, bytes):
            json.dumps(payload)                       # every answer must be JSON-serialisable
            self.assertEqual(ctype, 'application/json')
        self.assertIn(('Cache-Control', 'no-store'), headers)
        return status, payload, ctype, headers

    def get(self, path, **kw):
        return self.call('GET', path, **kw)

    def ok(self, method, path, body=None, status=200):
        code, payload, _, _ = self.call(method, path, body)
        self.assertEqual(code, status, payload)
        return payload

    def error(self, method, path, status, text=None, body=None, **kw):
        code, payload, _, _ = self.call(method, path, body, **kw)
        self.assertEqual(code, status, payload)
        self.assertEqual(set(payload), {'error'})
        if text is not None:
            self.assertEqual(payload['error'], text)
        return payload


class AuthTests(ArenaCase):
    def test_missing_and_wrong_tokens(self):
        for token in (None, '', 'not-a-token'):
            self.error('GET', 'status', 401, 'Administrator token required.', token=token)
        _, _, _, headers = self.get('status', token=None)
        self.assertIn(('WWW-Authenticate', 'Bearer'), headers)

    def test_team_token_is_refused(self):
        team_token = self.store.team(MY_TEAM)['token']
        self.error('GET', 'status', 403, 'Team tokens do not grant instructor access.', token=team_token)
        self.error('POST', 'teams', 403, 'Team tokens do not grant instructor access.', token=team_token,
                   body={'id': 'f' * 32})

    def test_unknown_paths_and_methods(self):
        for path in ('nothing', 'teams/', 'status/x', 'jobs/x/y', ''):
            self.error('GET', path, 404, 'Unknown API endpoint')
        _, payload, _, headers = self.call('DELETE', 'teams')
        self.assertEqual(payload, {'error': 'Method not allowed.'})
        self.assertIn(('Allow', 'GET, POST'), headers)
        self.error('POST', 'status', 405)
        self.error('GET', f'teams/{MY_TEAM}/rotate-token', 405)
        status, payload, _, _ = self.call('HEAD', 'teams')
        self.assertEqual((status, len(payload['items'])), (200, 5))

    def test_unexpected_failures_answer_json(self):
        self.admin.status = None                       # any bug inside a handler
        stderr, sys.stderr = sys.stderr, open(os.devnull, 'w')
        try:
            self.error('GET', 'status', 500)
        finally:
            sys.stderr.close()
            sys.stderr = stderr


class StatusTests(ArenaCase):
    def status(self):
        payload = self.ok('GET', 'status')
        self.assertEqual(status_checks(payload), [])
        return payload

    def test_status_fields(self):
        st = self.status()
        self.assertIsInstance(st['security']['unreviewed'], int)
        self.assertEqual(st['games'], 11)
        self.assertEqual(st['registeredTeams'], 5)
        self.assertTrue(st['submissionsOpen'])
        self.assertEqual(st['submissions'], {'queued': 0, 'building': 0, 'validated': 0, 'active': 5, 'rejected': 1,
                                             'retired': 0, 'cancelled': 0})
        self.assertEqual(st['queue']['states'], {'queued': 1, 'leased': 2, 'completed': 11, 'failed': 1,
                                                 'cancelled': 0})
        self.assertEqual(st['queue']['expiredLeases'], 1)
        tel = st['telemetry']
        self.assertTrue(3590 <= tel['uptimeSeconds'] <= 3700)
        self.assertEqual(tel['requests'], self.store.one('SELECT COUNT(*) AS n FROM requests')['n'])
        self.assertEqual((tel['authRejections'], tel['clientErrors'], tel['serverErrors']), (4, 6, 2))
        self.assertEqual([w['id'] for w in tel['workers']], ['league-0', 'league-1'])
        self.assertTrue(all(w['recent'] for w in tel['workers']))
        self.assertEqual(tel['workers'][0]['samples'][-1]['cpuPercent'], 150.5)
        activity = {w['id']: w for w in st['workerActivity']}
        self.assertEqual(activity['league-0']['state'], 'busy')
        self.assertEqual(activity['league-0']['job']['id'], 'match-running')
        self.assertEqual(activity['league-0']['job']['stage'], 'playing')
        self.assertEqual(activity['league-1'], {'id': 'league-1', 'state': 'idle', 'lastSeen': activity['league-1']
                                                ['lastSeen'], 'job': None})
        self.assertEqual(activity['league-0']['job']['participants'][1], {'team': 'baseline.py', 'version': 1})
        self.assertEqual(activity['league-9']['state'], 'unresponsive')
        self.assertIsNone(activity['league-9']['lastSeen'])
        self.assertEqual(activity['league-9']['job']['id'], 'match-stale')
        self.assertEqual(st['submissionHistory'][-1]['count'], 6)
        self.assertEqual(st['gameHistory'][-1]['count'], 11)
        self.assertEqual(st['jobDurations']['play']['count'], 11)
        self.assertEqual(st['jobDurations']['compile']['count'], 1)
        self.assertEqual(st['diskUsage'], {'available': True, 'points': [{'at': int((self.now - 30) * 1000),
                                                                           'bytes': 123456}]})

    def test_worker_formats(self):
        now = time.time()
        self.league.status = {'league-0': {'lastSeen': now, 'state': 'busy', 'job': 'match-running'},
                              'league-1': {'lastSeen': 0, 'job': None}}
        activity = {w['id']: w for w in self.status()['workerActivity']}
        self.assertEqual(activity['league-0']['job']['participants'][0]['team'], 'justin_v35')
        self.assertEqual(activity['league-0']['job']['stage'], 'playing')
        self.assertEqual((activity['league-1']['state'], activity['league-1']['lastSeen']), ('unresponsive', None))
        self.store.set_job('match-running', lease_expires_at=now - 1)
        self.league.status = {'league-0': {'lastSeen': now, 'job': 'match-running'}}
        self.assertEqual({w['id']: w for w in self.status()['workerActivity']}['league-0']['state'], 'expired')

        class Threads:
            threads = [threading.Thread(name='league-0'), threading.Thread(name='league-telemetry')]
        self.admin.league = Threads()
        st = self.status()
        self.assertEqual(sorted(w['id'] for w in st['workerActivity']), ['league-0', 'league-9'])

    def test_disk_samples(self):
        self.assertEqual(len(self.status()['diskUsage']['points']), 1)       # a fresh sample: nothing to add
        self.store.run("DELETE FROM samples WHERE kind='disk'")
        points = self.status()['diskUsage']['points']
        self.assertEqual(len(points), 1)
        self.assertGreater(points[0]['bytes'], 0)                           # measured now
        self.store.run("DELETE FROM samples WHERE kind='disk'")
        self.league.sample_disk = lambda: None                              # the league samples it itself
        self.assertEqual(self.status()['diskUsage'], {'available': True, 'points': []})
        self.store.add_sample('disk', 'data', 4096, at=time.time() - 600)  # league.py stores plain numbers
        self.assertEqual(self.status()['diskUsage']['points'][0]['bytes'], 4096)
        self.assertFalse(self.status()['diskUsage']['available'])           # ten minutes old: stale

    def test_upload_origins(self):
        origin = self.admin.upload_origin(self.store.submission(self.upload_id))
        self.assertEqual((origin['requestId'], origin['browserId']), (self.upload_request, BROWSER_A))
        sub_id, _ = self.store.add_submission(CRASHY, 'upload', status='rejected')
        sub = self.store.submission(sub_id)
        self.assertIsNone(self.admin.upload_origin(sub))
        created = core.iso_to_ts(sub['created_at'])
        self.add_request(created - 30, 'POST', '/api/submissions', team=CRASHY)          # an earlier upload
        later = self.add_request(created + 2, 'POST', '/api/submissions', team=CRASHY, browser=BROWSER_B)
        self.assertEqual(self.admin.upload_origin(sub)['requestId'], later)
        self.assertIsNone(self.admin.upload_origin(self.store.active_submission(CRASHY)))  # not an upload

    def test_security_concerns(self):
        st = self.status()
        items = st['security']['items']
        kinds = sorted(i['kind'] for i in items)
        self.assertEqual(kinds, ['authentication', 'authentication', 'failures', 'shared_browser'])
        self.assertEqual(st['security']['unreviewed'], 4)
        failures = next(i for i in items if i['kind'] == 'failures')
        self.assertEqual(failures['teams'], [{'id': CRASHY, 'name': 'Crashy'}])
        self.assertEqual(failures['count'], 5)
        self.assertEqual(failures['jobIds'][-1], f'match-{self.crash_games[-1]}')
        self.assertEqual(failures['uploads'], [{'team': 'Crashy', 'version': 1, 'origin': None}])
        self.assertAlmostEqual(failures['firstAt'], self.now - 25 * 60, places=2)
        auth = sorted((i for i in items if i['kind'] == 'authentication'), key=lambda i: i['firstAt'])
        self.assertEqual([i['count'] for i in auth], [3, 1])
        self.assertEqual(auth[0]['teams'], [])
        self.assertEqual(auth[0]['origins'][0]['requestId'], self.rejected[-1])
        self.assertEqual(auth[0]['origins'][0]['browserId'], BROWSER_A)
        self.assertEqual(auth[1]['origins'][0]['clientIp'], '10.0.0.9')
        shared = next(i for i in items if i['kind'] == 'shared_browser')
        self.assertEqual(shared['correlation'], {'value': BROWSER_B})
        self.assertEqual(shared['count'], 2)
        self.assertEqual({t['id'] for t in shared['teams']}, {MY_TEAM, CRASHY})
        self.assertEqual({o['clientIp'] for o in shared['origins']}, {'127.0.0.1', '10.0.0.7'})
        history = st['security']['identityHistory']
        self.assertEqual([t['id'] for t in history['ipTeams']['127.0.0.1']], [MY_TEAM])
        self.assertEqual({t['id'] for t in history['browserTeams'][BROWSER_B]}, {MY_TEAM, CRASHY})
        self.assertIn('lastIp', history['browserTeams'][BROWSER_B][0])
        # a second scan finds nothing new
        self.admin.scan()
        again = self.status()['security']
        self.assertEqual([(i['id'], i['count']) for i in again['items']], [(i['id'], i['count']) for i in items])

    def test_acknowledge_and_reopen(self):
        items = {i['kind']: i for i in self.status()['security']['items']}
        for kind in ('failures', 'shared_browser'):
            ack = self.ok('POST', f'security/{items[kind]["id"]}/acknowledge')
            self.assertEqual(ack['id'], items[kind]['id'])
            self.assertIsInstance(ack['acknowledgedAt'], float)
            again = self.ok('POST', f'security/{items[kind]["id"]}/acknowledge')
            self.assertEqual(again, ack)
        self.admin.scan()
        sec = self.status()['security']
        self.assertEqual(sec['unreviewed'], 2)
        # one more failure of Crashy reopens its concern
        self.now += 60
        self.add_game('baseline', CRASHY, '1-0', 0, failed_side='black')
        self.admin.scan()
        items = {i['kind']: i for i in self.status()['security']['items']}
        self.assertIsNone(items['failures']['acknowledgedAt'])
        self.assertEqual(items['failures']['count'], 6)
        # a later sign-in from the shared browser by a known team does not reopen it ...
        self.add_identity('browser', BROWSER_B, MY_TEAM, '127.0.0.1', last=self.now)
        self.admin.scan()
        items = {i['kind']: i for i in self.status()['security']['items']}
        self.assertIsNotNone(items['shared_browser']['acknowledgedAt'])
        # ... but a third team does
        self.add_identity('browser', BROWSER_B, 'justin-v35', '127.0.0.1', first=self.now, last=self.now)
        self.admin.scan()
        items = {i['kind']: i for i in self.status()['security']['items']}
        self.assertIsNone(items['shared_browser']['acknowledgedAt'])
        self.assertEqual(items['shared_browser']['count'], 3)

    def test_new_rejections_join_and_reopen(self):
        auth = min((i for i in self.status()['security']['items'] if i['kind'] == 'authentication'),
                   key=lambda i: i['firstAt'])
        self.ok('POST', f'security/{auth["id"]}/acknowledge')
        self.add_request(time.time(), route='/api/submissions', status=401, browser=BROWSER_A, ip='10.9.9.9',
                         auth_rejected=1)
        same = next(i for i in self.status()['security']['items'] if i['id'] == auth['id'])   # seen at once
        self.assertIsNone(same['acknowledgedAt'])
        self.assertEqual(same['count'], 4)
        self.assertEqual(same['origins'][0]['clientIp'], '10.9.9.9')      # linked by the browser ID

    def test_shared_browser_origins(self):
        # each IP/browser pair shows its latest request, whatever order the requests were logged in
        self.add_request(self.now - 60, route='/api/submissions', team=CRASHY, browser=BROWSER_B, ip='10.5.5.5')
        newer = self.add_request(self.now - 50, route='/api/submissions', team=CRASHY, browser=BROWSER_B,
                                 ip='10.5.5.5')
        late = self.add_request(self.now - 500, route='/api/submissions', team=MY_TEAM, browser=BROWSER_B)
        shared = next(i for i in self.status()['security']['items'] if i['kind'] == 'shared_browser')
        by_ip = {o['clientIp']: o for o in shared['origins']}
        self.assertEqual(by_ip['10.5.5.5']['requestId'], newer)
        self.assertNotEqual(by_ip['127.0.0.1']['requestId'], late)
        self.assertAlmostEqual(by_ip['127.0.0.1']['at'], self.now - 90)
        self.ok('POST', f'security/{shared["id"]}/acknowledge')
        # later sign-ins of the same teams add their origins without reopening the concern
        for i in range(9):
            self.add_request(time.time(), route='/api/submissions', team=CRASHY, browser=BROWSER_B, ip=f'10.1.1.{i}')
        self.add_identity('browser', BROWSER_B, CRASHY, '10.1.1.8', last=time.time())
        shared = next(i for i in self.status()['security']['items'] if i['kind'] == 'shared_browser')
        self.assertIsNotNone(shared['acknowledgedAt'])
        self.assertEqual(len(shared['origins']), 8)
        self.assertTrue(shared['originsTruncated'])
        self.assertIn('10.1.1.8', {o['clientIp'] for o in shared['origins']})

    def test_acknowledge_errors(self):
        self.error('POST', f'security/{"a" * 64}/acknowledge', 404, 'Unknown security concern.')
        self.error('POST', 'security/not-hex/acknowledge', 404, 'Unknown security concern.')

    def test_concerns_are_capped(self):
        for i in range(260):
            self.store.run("INSERT INTO security(id, kind, severity, count, scope, detail, first_at, last_at, "
                           "acknowledged_at) VALUES(?, 'authentication', 'medium', 1, 'Team', 'x', ?, ?, ?)",
                           (f'{i:064x}', i, i, i if i % 2 else None))
        sec = self.status()['security']
        self.assertEqual(len(sec['items']), 256)
        self.assertEqual(sec['omitted'], 264 - 256)

    def test_plain_league_and_empty_arena(self):
        empty = core.Store(os.path.join(self.tmp, 'empty', 'arena.db'))
        empty.db.execute('PRAGMA synchronous=OFF')
        token = empty.set_admin_token()
        for league in (object(), self.league):
            admin = Admin(empty, league)
            status, payload, _, _ = admin.handle('GET', ['status'], {}, b'', token, '127.0.0.1', None, 'f' * 32)
            self.assertEqual(status, 200)
            self.assertEqual(status_checks(payload), [])
            self.assertEqual(payload['security']['unreviewed'], 0)
            self.assertEqual(payload['security']['items'], [])
            self.assertEqual(payload['submissionHistory'], [])
            self.assertEqual(payload['diskUsage']['points'][-1]['bytes'] > 0, True)
        empty.db.close()

    def test_paused_league_closes_uploads(self):
        self.league.open = False
        self.assertFalse(self.ok('GET', 'status')['submissionsOpen'])

        class Paused:
            paused = threading.Event()
        Paused.paused.set()
        self.admin.league = Paused()
        self.assertFalse(self.ok('GET', 'status')['submissionsOpen'])


class TeamTests(ArenaCase):
    NEW = 'fedcba9876543210fedcba9876543210'

    def create(self, **fields):
        body = {'id': self.NEW, 'staff': False, 'external': False, 'name': 'New team', 'notes': ['Public note'],
                'members': ['Student One']}
        body.update(fields)
        return body

    def test_team_list(self):
        items = self.ok('GET', 'teams')['items']
        self.assertEqual(len(items), 5)
        self.assertTrue(all(sn(t) for t in items))
        mine = next(t for t in items if t['id'] == MY_TEAM)
        self.assertEqual(mine['members'], ['Student One', 'Student Two'])
        self.assertTrue(mine['hidden'])
        self.assertTrue(next(t for t in items if t['id'] == 'baseline')['staff'])

    def test_create(self):
        body = self.create()
        team = self.ok('POST', 'teams', body, status=201)
        self.assertTrue(sn(team))
        self.assertEqual((team['id'], team['staff'], team['external'], team['hidden']), (self.NEW, False, False, False))
        self.assertEqual(self.store.team_by_token(team['token'])['id'], self.NEW)
        self.assertEqual(self.league.changes, 1)
        self.assertEqual(self.ok('POST', 'teams', body), team)            # a repeated create returns the team
        self.error('POST', 'teams', 409, admin_module.ID_DIFFERENT, self.create(members=['Someone else']))

    def test_create_rules(self):
        rules = 'Team names must have 1–25 printable characters; student names must have 1–128'
        self.assertEqual(admin_module.NAME_RULES, rules)
        for name in ('', '   ', 'x' * 26, 'tab\there', 'bell\x07', 'c1\x85', '\x1fedge', '\u2028'):
            self.error('POST', 'teams', 400, rules, self.create(name=name))
        self.error('POST', 'teams', 400, rules, self.create(members=['x' * 129]))
        self.error('POST', 'teams', 400, rules, self.create(members=['ok', 3]))
        self.error('POST', 'teams', 400, rules, self.create(name=None))
        self.ok('POST', 'teams', self.create(name='y' * 25, members=['m' * 128]), status=201)
        self.error('POST', 'teams', 400, admin_module.NOTE_RULES, {**self.create(id='e' * 32), 'notes': ['n' * 513]})
        self.error('POST', 'teams', 400, admin_module.NOTE_RULES, {**self.create(id='e' * 32),
                                                                   'notes': ['n' * 500] * 9})
        self.error('POST', 'teams', 400, 'Invalid team identifier.', self.create(id='NOT-HEX'))
        self.error('POST', 'teams', 400, None, self.create(id='e' * 32, staff='yes'))
        self.error('POST', 'teams', 400, None, b'not json')
        self.error('POST', 'teams', 400, None, [1, 2])
        self.error('POST', 'teams', 413, None, b'{' + b' ' * (32 * 1024) + b'}')

    def test_create_overlap_capacity_and_identity(self):
        overlap = admin_module.NAME_OVERLAP
        self.assertEqual(overlap, 'Team name overlaps an existing team name. Choose a different name.')
        for name in ('baseline', 'BASELINE.PY', 'justin_v35 again', 'crash', 'my  team'):
            self.error('POST', 'teams', 409, overlap, self.create(name=name))
        self.store.run('INSERT INTO identities(kind, key, team, first_seen, last_seen) VALUES(?,?,?,?,?)',
                       ('ip', '127.0.0.1', self.NEW, 1, 1))
        self.error('POST', 'teams', 409, 'Team identity is already in use', self.create())
        for i in range(core.MAX_TEAMS - 5):
            self.store.add_team(f'Filler {i:03d}')
        self.error('POST', 'teams', 409, 'At most 128 course teams are supported by this store',
                   self.create(id='d' * 32, name='One too many'))

    def test_edit(self):
        token = self.store.team(MY_TEAM)['token']
        body = {'staff': False, 'external': True, 'name': 'Renamed', 'notes': ['Note'], 'members': ['A', 'B', 'C']}
        team = self.ok('POST', f'teams/{MY_TEAM}', body)
        self.assertTrue(sn(team))
        self.assertEqual((team['name'], team['external'], team['members'], team['token'], team['hidden']),
                         ('Renamed', True, ['A', 'B', 'C'], token, True))
        self.error('POST', f'teams/{MY_TEAM}', 409, admin_module.NAME_OVERLAP, {**body, 'name': 'Champion'})
        self.error('POST', 'teams/nobody', 404, 'Unknown team.', body)
        self.error('POST', f'teams/{MY_TEAM}', 400, None, {**body, 'id': 'x' * 32})
        self.ok('POST', f'teams/{MY_TEAM}', {**body, 'name': 'RENAMED'})     # only the case changes

    def test_visibility(self):
        team = self.ok('POST', f'teams/{MY_TEAM}/visibility', {'hidden': False})
        self.assertTrue(sn(team))
        self.assertFalse(team['hidden'])
        self.assertEqual(self.store.team(MY_TEAM)['hidden'], 0)
        self.assertTrue(self.ok('POST', f'teams/{MY_TEAM}/visibility', {'hidden': True})['hidden'])
        self.assertEqual(self.league.changes, 2)
        for body in (None, {}, {'hidden': 'no'}, {'hidden': 0}):
            self.error('POST', f'teams/{MY_TEAM}/visibility', 400, None, body)
        self.error('POST', 'teams/nobody/visibility', 404, 'Unknown team.', {'hidden': True})

    def test_rotate_token(self):
        old = self.store.team(MY_TEAM)['token']
        team = self.ok('POST', f'teams/{MY_TEAM}/rotate-token')
        self.assertTrue(sn(team))
        self.assertNotEqual(team['token'], old)
        self.assertIsNone(self.store.team_by_token(old))
        self.assertEqual(self.store.team_by_token(team['token'])['id'], MY_TEAM)
        self.error('POST', 'teams/nobody/rotate-token', 404, 'Unknown team.')

    def test_name_helper(self):
        self.assertIsNone(admin_module.team_name_error(self.store, 'Fresh name'))
        self.assertEqual(admin_module.team_name_error(self.store, 'Crashy bot'), admin_module.NAME_OVERLAP)
        self.assertIsNone(admin_module.team_name_error(self.store, 'Crashy', CRASHY))
        self.assertEqual(admin_module.team_name_error(self.store, 'x' * 26), admin_module.NAME_RULES)


class SubmissionTests(ArenaCase):
    def test_list(self):
        page = self.ok('GET', 'status/submissions')
        self.assertIsNone(page['nextCursor'])
        items = page['items']
        self.assertEqual(len(items), 6)
        first = items[0]
        self.assertEqual((first['id'], first['team'], first['version'], first['status']),
                         (self.upload_id, 'My team', 2, 'rejected'))
        self.assertEqual((first['message'], first['sourceBytes'], first['sourceAvailable'], first['jobId']),
                         ('Validation failed: Illegal move', 22, True, self.build_job))
        self.assertTrue(date_parse_ok(first['createdAt']))
        self.assertTrue(all(isinstance(i['sourceBytes'], int) for i in items))
        self.assertFalse(any(i['sourceAvailable'] for i in items[1:]))
        self.assertEqual([i['id'] for i in self.ok('GET', 'status/submissions?state=rejected')['items']],
                         [self.upload_id])
        self.assertEqual({i['team'] for i in self.ok('GET', 'status/submissions?team=MY')['items']}, {'My team'})
        self.assertEqual(self.ok('GET', 'status/submissions?team=nobody')['items'], [])
        self.error('GET', 'status/submissions?state=lost', 400)
        self.error('GET', 'status/submissions?cursor=abc', 400)

    def test_paging(self):
        for _ in range(60):
            sub_id, _ = self.store.add_submission(CRASHY, 'upload', status='cancelled')
        page = self.ok('GET', 'status/submissions')
        self.assertEqual(len(page['items']), 50)
        self.assertIsNotNone(page['nextCursor'])
        rest = self.ok('GET', f'status/submissions?cursor={page["nextCursor"]}')
        self.assertEqual(len(rest['items']), 16)
        self.assertIsNone(rest['nextCursor'])
        ids = [i['id'] for i in page['items'] + rest['items']]
        self.assertEqual(len(set(ids)), 66)
        self.assertEqual(ids[0], sub_id)                                      # newest first

    def test_source(self):
        status, data, ctype, headers = self.get(f'submissions/{self.upload_id}/source')
        self.assertEqual((status, data, ctype), (200, self.zip_bytes, 'application/zip'))
        self.assertIn(('Content-Disposition', f'attachment; filename="{self.upload_id}.zip"'), headers)
        missing = self.store.active_submission(CRASHY)['id']
        self.error('GET', f'submissions/{missing}/source', 404, 'The submitted ZIP is unavailable.')
        self.error('GET', 'submissions/..%2Farena/source', 404)
        self.error('GET', 'submissions/nope/source', 404)


class GameTests(ArenaCase):
    def test_matchups(self):
        m = self.ok('GET', 'games/matchups?hours=24')
        bn(m)
        self.assertEqual(m['hours'], 24)
        self.assertEqual(m['at'] - m['since'], 24 * 3600000)
        self.assertEqual([t['id'] for t in m['teams']],
                         ['justin-v35', 'champion-imitation', MY_TEAM, CRASHY, 'baseline'])
        self.assertTrue(next(t for t in m['teams'] if t['id'] == MY_TEAM)['hidden'])
        cells = {(c['row'], c['column']): c['games'] for c in m['matchups']}
        self.assertEqual(cells, {('justin-v35', 'champion-imitation'): 2, ('justin-v35', MY_TEAM): 1,
                                 ('justin-v35', 'baseline'): 1, (CRASHY, 'baseline'): 6})
        self.assertEqual(m['totalGames'], 10)
        wide = self.ok('GET', 'games/matchups?hours=48')
        bn(wide)
        self.assertEqual(wide['totalGames'], 11)
        for hours in ('0', '49', 'x', '', '1.5', '²'):
            self.error('GET', f'games/matchups?hours={hours}', 400)

    def test_new_team_is_listed_last(self):
        self.store.add_team('Newcomer', team_id='e' * 32)
        m = self.ok('GET', 'games/matchups?hours=1')
        bn(m)
        self.assertEqual(m['teams'][-1]['id'], 'e' * 32)
        self.assertEqual(m['totalGames'], 9)                                   # the 60-minute-old game is out


class JobTests(ArenaCase):
    def jobs(self, query=''):
        page = self.ok('GET', 'jobs?' + query)
        self.assertIsInstance(page['items'], list)
        self.assertTrue(is_safe_int(page['total']))
        for item in page['items']:
            self.assertIsInstance(item['participants'], list)
            self.assertTrue(item['startedAt'] is None or is_num(item['startedAt']))
        return page

    def test_list_and_filters(self):
        page = self.jobs('sort=queued&order=desc')
        self.assertEqual(page['total'], 15)
        self.assertIsNone(page['nextCursor'])
        self.assertEqual(self.jobs('state=failed')['items'][0]['id'], self.build_job)
        self.assertEqual(self.jobs('kind=build')['total'], 1)
        self.assertEqual(self.jobs('state=leased&kind=match')['total'], 2)
        self.assertEqual({j['id'] for j in self.jobs('worker=LEAGUE-9')['items']}, {'match-stale'})
        self.assertEqual(self.jobs('team=crashy')['total'], 7)
        self.assertEqual(self.jobs('team=' + CRASHY)['total'], 7)
        self.assertEqual(self.jobs('team=nobody')['total'], 0)
        for bad in ('sort=size', 'order=up', 'state=lost', 'kind=test', 'offset=-1', 'offset=x'):
            self.error('GET', 'jobs?' + bad, 400)

    def test_sorting_and_paging(self):
        for sort in admin_module.JOB_SORTS:
            for order in ('asc', 'desc'):
                page = self.jobs(f'sort={sort}&order={order}')
                self.assertEqual(len(page['items']), 15)
        started = [j['startedAt'] for j in self.jobs('sort=started&order=desc')['items']]
        self.assertEqual(started[-1], None)                                  # jobs that have not run go last
        known = [s for s in started if s is not None]
        self.assertEqual(known, sorted(known, reverse=True))
        teams = [j['participants'][0]['team'].lower() for j in self.jobs('sort=team&order=asc')['items']]
        self.assertEqual(teams, sorted(teams))
        for i in range(60):
            self.store.add_job(f'match-extra-{i:02d}', 'match', [{'team': 'Crashy', 'version': 1}], [CRASHY])
        first = self.jobs()
        self.assertEqual((len(first['items']), first['total'], first['nextCursor']), (50, 75, 50))
        second = self.jobs(f'offset={first["nextCursor"]}')
        self.assertEqual((len(second['items']), second['nextCursor']), (25, None))
        self.assertEqual(len({j['id'] for j in first['items'] + second['items']}), 75)

    def test_logs(self):
        log = self.ok('GET', f'jobs/{self.build_job}/logs')
        xf(log, self.build_job)
        self.assertEqual((log['kind'], log['state'], log['logs']),
                         ('build', 'failed', 'Validation failed: Illegal move'))
        attempts = log['diagnostics']['attempts']
        self.assertEqual([a['attempt'] for a in attempts], [2, 1])                  # newest first
        self.assertEqual([a['workerId'] for a in attempts], ['league-1', 'league-0'])
        self.assertEqual(attempts[0]['logs'], 'second attempt output')
        self.assertEqual(log['diagnostics']['status'], 'available')
        game = self.crash_games[0]
        log = self.ok('GET', f'jobs/match-{game}/logs')
        xf(log, f'match-{game}')
        self.assertIn('Crashy vs. baseline.py: 0-1', log['logs'])                   # summary from the game
        running = self.ok('GET', 'jobs/match-running/logs')
        xf(running, 'match-running')
        self.assertEqual(running['diagnostics'], {'status': 'unavailable', 'retentionDays': 14, 'attempts': []})
        self.error('GET', 'jobs/nothing/logs', 404, 'Unknown job.')

    def test_old_attempt_logs_expire(self):
        self.store.set_job(self.build_job, attempt_logs=json.dumps([
            self.attempt(1, 'league-0', self.now - 15 * 86400, 'old'),
            self.attempt(2, 'league-0', self.now - 15 * 86400, 'kept longer', days=30),
            {'attempt': 3, 'at': self.now - 15 * 86400, 'logs': 'old, numeric time'}]))
        log = self.ok('GET', f'jobs/{self.build_job}/logs')
        xf(log, self.build_job)
        self.assertEqual([a['logs'] for a in log['diagnostics']['attempts']], ['kept longer'])

    def test_other_attempt_formats(self):
        self.store.set_job(self.build_job, attempt_logs=json.dumps(['plain text', {'worker': 'league-1',
                                                                                   'output': 'dict', 'at': None}]))
        log = self.ok('GET', f'jobs/{self.build_job}/logs')
        xf(log, self.build_job)
        self.assertEqual([(a['attempt'], a['workerId'], a['logs']) for a in log['diagnostics']['attempts']],
                         [(2, 'league-1', 'dict'), (1, 'league-0', 'plain text')])


class RequestTests(ArenaCase):
    def page(self, query=''):
        page = self.ok('GET', 'requests?' + query)
        gn(page)
        for item in page['items']:
            self.assertEqual(un_fields(item), (item['pathParameters'], item['query'], item['body']['fields']))
        return page

    def test_list(self):
        page = self.page('filter=all')
        total = self.store.one('SELECT COUNT(*) AS n FROM requests')['n']
        self.assertEqual(page['retainedRequests'], total)
        self.assertEqual(page['retentionDays'], 30)
        self.assertEqual(len(page['items']), 42)
        self.assertIsNone(page['nextCursor'])
        newest = page['items'][0]
        self.assertEqual((newest['method'], newest['route']), ('POST', '/api/admin/teams/{id}/visibility'))
        self.assertEqual(newest['pathParameters'][0]['value'], MY_TEAM)
        signed = next(i for i in page['items'] if i['authenticatedTeam'])
        self.assertEqual(signed['authenticatedTeam'], {'id': CRASHY, 'name': 'Crashy'})
        self.assertEqual({t['id'] for t in page['browserTeams'][BROWSER_B]}, {MY_TEAM, CRASHY})
        self.assertEqual([t['id'] for t in page['ipTeams']['127.0.0.1']], [MY_TEAM])
        self.assertTrue(page['requestHistoryAvailable'] and page['identityHistoryAvailable'])

    def test_filters_and_search(self):
        def count(query):
            return len(self.page(query)['items'])
        self.assertEqual(count('filter=errors'), 8)
        self.assertEqual(count('filter=auth'), 4)
        self.assertEqual(count('filter=server'), 2)
        self.assertEqual(count('filter=all&ip=10.0.0.9'), 1)
        self.assertEqual(count('filter=all&browser=' + BROWSER_B), 2)
        self.assertEqual(count('filter=all&team=Crashy'), 1)
        self.assertEqual(count('filter=all&team=' + MY_TEAM), 2)
        self.assertEqual(count('filter=all&route=/api/leaderboard'), 3)
        self.assertEqual(count('filter=all&method=post'), 2)
        self.assertEqual(count('filter=all&reference=' + self.rejected[0].upper()), 1)
        self.assertEqual(count('filter=all&q=zzzzzzzz'), 1)                  # a path parameter
        self.assertEqual(count('filter=all&q=crash'), 1)                     # a team name
        self.assertEqual(count('filter=errors&q=/api/leaderboard'), 3)
        # requests from any IP or browser that Crashy signed in from (10.0.0.7 and browser B)
        self.assertEqual(count('filter=all&associatedTeam=Crashy'), 2)
        self.assertEqual(count('filter=all&associatedTeam=Nobody'), 0)
        self.error('GET', 'requests?filter=all&q=ab', 400)
        self.error('GET', 'requests?filter=some', 400)
        self.error('GET', 'requests?filter=all&cursor=0', 400)

    def test_paging(self):
        for i in range(60):
            self.add_request(self.now - 1000 - i)
        first = self.page('filter=all')
        self.assertEqual(len(first['items']), 50)
        second = self.page(f'filter=all&cursor={first["nextCursor"]}')
        third = self.page(f'filter=all&cursor={second["nextCursor"]}')
        self.assertIsNone(third['nextCursor'])
        ids = [i['requestId'] for i in first['items'] + second['items'] + third['items']]
        self.assertEqual(len(set(ids)), 102)

    def test_latency(self):
        for window, seconds in (('5m', 300), ('15m', 900), ('1h', 3600)):
            lat = self.ok('GET', f'requests/latency?window={window}')
            tr(lat)
            self.assertEqual(lat['windowSeconds'], seconds)
            for stats in [lat['overall']] + lat['routes']:
                for key in ('total', 'handler', 'logging', 'databaseWait'):
                    timing = stats[key]
                    self.assertEqual(len(timing['histogram']), len(lat['bucketsUpperMs']))
                    for p in ('meanMs', 'p50Ms', 'p95Ms', 'p99Ms', 'maxMs'):
                        self.assertEqual(timing[p] is None, timing['count'] == 0)
        lat = self.ok('GET', 'requests/latency?window=15m')
        overall = lat['overall']
        self.assertEqual((overall['busy'], overall['rateLimited']), (1, 1))
        self.assertEqual(overall['handled'], overall['successes'] + overall['clientErrors'] + overall['serverErrors'])
        games = next(r for r in lat['routes'] if r['route'] == '/api/games')
        self.assertEqual(games['total']['count'], 30)
        self.assertEqual((games['total']['p50Ms'], games['total']['maxMs']), (15.0, 30.0))
        self.assertEqual(games['databaseWait']['histogram'][0], 30)
        busy = next(r for r in lat['routes'] if r['route'] == '/api/leaderboard')
        self.assertEqual(busy['handled'], 1)
        self.assertEqual(self.ok('GET', 'requests/latency')['windowSeconds'], 900)
        self.error('GET', 'requests/latency?window=2h', 400)

    def test_latency_resets_with_the_api(self):
        self.league.started_at = time.time() + 1
        lat = self.ok('GET', 'requests/latency?window=1h')
        tr(lat)
        self.assertEqual(lat['overall']['handled'], 0)
        self.assertEqual(lat['routes'], [])


class HelperTests(unittest.TestCase):
    def test_validators_reject_broken_examples(self):
        """The ports must still fail where the dashboard fails."""
        self.assertFalse(sn({'id': 'x', 'name': 'x' * 26, 'hidden': False, 'staff': False, 'external': False,
                             'notes': [], 'members': [], 'token': 'a' * 32}))
        with self.assertRaises(ValueError):
            bn({'at': 7200000, 'since': 0, 'hours': 1, 'totalGames': 0, 'teams': [], 'matchups': []})
        with self.assertRaises(ValueError):
            gn({'items': [], 'nextCursor': 0, 'retainedRequests': 0, 'retentionDays': 30, 'ipTeams': {},
                'browserTeams': {}})
        self.assertIn('security.unreviewed number', status_checks({'security': {'items': []}, 'telemetry': {'x': 1},
                                                                   'queue': {'x': 1}}))


if __name__ == '__main__':
    unittest.main()
