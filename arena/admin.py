"""Home arena: the staff dashboard API (/api/admin/...).

The course arena's web app contains a staff dashboard at /admin/. This module answers its requests from the
home arena's database, with the fields, units and rules that the dashboard checks. server.py sends every
/api/admin/* request to Admin.handle. The dashboard signs in with the administrator token (kept as a SHA-256 in
the meta table); team tokens are refused.

Units, as the dashboard expects them: status.at, job-log and latency dates are RFC 3339 strings; worker, job,
request, identity and security times are Unix seconds; history series, job durations and the games matrix use
milliseconds.

Security concerns are found in the stored data (games, builds, the request log and the sign-in history) each time
the dashboard reads the status, or when scan() is called:
  failures        5 or more consecutive build or game failures of one team within 30 minutes (one concern per
                  team; new failures reopen it)
  authentication  rejected team tokens, linked by IP or browser ID, with gaps of at most 10 minutes (new
                  rejections reopen it)
  shared_browser  one browser ID that signed in as several teams (reopens only when another team appears)
The other kinds need the course sandbox's monitoring and are never reported.
"""
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
import traceback
import unicodedata
from collections import defaultdict

import core
from core import MAX_TEAMS, iso_to_ts, now_iso, printable

PAGE = 50                        # rows per page (submissions, jobs, requests)
MAX_BODY = 32 * 1024             # the dashboard never sends more than 32 KiB
STATUSES = ('queued', 'building', 'validated', 'active', 'rejected', 'retired', 'cancelled')
JOB_STATES = ('queued', 'leased', 'completed', 'failed', 'cancelled')
JOB_KINDS = ('build', 'match')
JOB_SORTS = {'queued': 'queued_at',
             'team': "lower(COALESCE(CASE WHEN json_valid(participants) THEN json_extract(participants, '$[0].team') "
                     "END, ''))",
             'state': 'state', 'worker': 'worker', 'started': 'started_at', 'attempts': 'attempts',
             'lease': 'lease_expires_at'}
REQUEST_FILTERS = ('all', 'errors', 'auth', 'server')
SEARCH_FIELDS = ('q', 'ip', 'browser', 'team', 'associatedTeam', 'route', 'method', 'reference')
WINDOWS = {'5m': 300, '15m': 900, '1h': 3600}
BUCKETS_MS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, None]
BIN_WIDTHS = (1, 2, 5, 10, 15, 30, 60, 120, 180, 240, 300, 600, 900, 1200, 1800, 3600, 7200, 14400, 28800)
HISTORY_POINTS = 500             # cumulative charts and disk usage are thinned to about this many points
REQUEST_DAYS = 30                # request log retention (days, and at most MAX_REQUESTS rows)
MAX_REQUESTS = 200000
IDENTITY_DAYS = 180              # sign-in history: kept 180 days after last use, at most 10,000 pairs per kind
MAX_IDENTITIES = 10000
LOG_DAYS = 14                    # detailed attempt logs are shown for 14 days
MAX_CONCERNS = 256
FAILURE_RUN = 5                  # consecutive failures ...
FAILURE_WINDOW = 30 * 60         # ... within 30 minutes
REJECTION_GAP = 10 * 60          # rejected logins of one concern are at most 10 minutes apart
FIRST_SCAN_DAYS = 30             # how far back the first scan of a database looks
MAX_ORIGINS = 8                  # IP/browser combinations kept per concern
WORKER_RECENT = 90               # "seen recently": contact within 90 seconds
WORKER_VISIBLE = 3600            # workers not seen for an hour leave the telemetry list
DISK_EVERY = 60                  # seconds between disk usage samples
DISK_KEEP = 180 * 86400
MAX_LOG_CHARS = 1 << 20          # longer logs keep their last 1 MiB

HEX32 = re.compile(r'^[a-f0-9]{32}$')
HEX64 = re.compile(r'^[a-f0-9]{64}$')
SUB_ID = re.compile(r'^[A-Za-z0-9_-]{1,100}$')
JSON_TYPE = 'application/json'
# String.prototype.trim() in the dashboard removes exactly these (Python's strip() also removes control characters)
JS_SPACE = ('\t\n\x0b\x0c\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a'
            '\u2028\u2029\u202f\u205f\u3000\ufeff')
NO_STORE = [('Cache-Control', 'no-store')]

# The only team-save errors that the dashboard shows word for word (note the en dash and the missing periods).
NAME_OVERLAP = 'Team name overlaps an existing team name. Choose a different name.'
NAME_RULES = 'Team names must have 1–25 printable characters; student names must have 1–128'
TOO_MANY = f'At most {MAX_TEAMS} course teams are supported by this store'
ID_DIFFERENT = 'Team identity already exists with different details'
ID_IN_USE = 'Team identity is already in use'
NOTE_RULES = 'Public notes need printable lines of at most 512 characters, totaling at most 4096.'

# method, path after /api/admin/ ('{id}' is a path parameter), handler
ENDPOINTS = (
    ('GET', 'status', 'status'),
    ('GET', 'status/submissions', 'submissions'),
    ('GET', 'teams', 'teams'),
    ('POST', 'teams', 'create_team'),
    ('POST', 'teams/{id}', 'edit_team'),
    ('POST', 'teams/{id}/visibility', 'set_visibility'),
    ('POST', 'teams/{id}/rotate-token', 'rotate_token'),
    ('GET', 'submissions/{id}/source', 'source'),
    ('GET', 'games/matchups', 'matchups'),
    ('GET', 'jobs', 'jobs'),
    ('GET', 'jobs/{id}/logs', 'job_logs'),
    ('POST', 'security/{id}/acknowledge', 'acknowledge'),
    ('GET', 'requests', 'requests'),
    ('GET', 'requests/latency', 'latency'),
)


class AdminError(Exception):
    def __init__(self, status, message, headers=()):
        super().__init__(message)
        self.status = status
        self.headers = list(headers)


# --- small helpers ---------------------------------------------------------------------------------------
def match_endpoint(parts):
    """(method, handler, path parameter) for each endpoint whose path matches parts."""
    out = []
    for method, pattern, handler in ENDPOINTS:
        segments = pattern.split('/')
        if len(segments) != len(parts):
            continue
        param = None
        for seg, part in zip(segments, parts):
            if seg == '{id}':
                if not part:
                    break
                param = part
            elif seg != part:
                break
        else:
            out.append((method, handler, param))
    return out


def name_key(name):
    """Team names are compared without case, width or spacing differences."""
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().split())


def team_name_error(store, name, team_id=None):
    """Why name cannot be used for a new team (or for team_id), as the dashboard words it; None if it can.
    arena.py can use this to apply the dashboard's rules to teams made on the command line."""
    if not printable(name, 25):
        return NAME_RULES
    if team_id is None or store.team(team_id) is None:
        if store.one('SELECT COUNT(*) AS n FROM teams')['n'] >= MAX_TEAMS:
            return TOO_MANY
    key = name_key(name)
    for t in store.q('SELECT id, name FROM teams'):
        if t['id'] == team_id:
            continue
        other = name_key(t['name'])
        if key in other or other in key:
            return NAME_OVERLAP
    return None


def to_ts(value):
    """Unix seconds of a number (seconds or milliseconds) or an RFC 3339 string; None if unknown."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        return value / 1000 if value > 1e11 else float(value)
    if isinstance(value, str):
        return iso_to_ts(value)
    return None


def parse(text):
    """A JSON value, or None if text is empty or not JSON."""
    try:
        return json.loads(text) if text else None
    except (TypeError, ValueError):
        return None


def loads(text, default):
    """A JSON list or object of the same type as default (default otherwise)."""
    value = parse(text)
    return value if isinstance(value, type(default)) else default


def number(text, digits=18):
    """A whole number written with 1..digits ASCII digits, else None."""
    return int(text) if isinstance(text, str) and re.fullmatch(f'[0-9]{{1,{digits}}}', text) else None


def json_list(column):
    """SQL for a JSON list column that is safe to pass to json_each even if the stored text is broken."""
    return f"(CASE WHEN json_valid({column}) THEN {column} ELSE '[]' END)"


def percentile(values, p):
    """Nearest-rank percentile of a sorted list."""
    return values[max(0, math.ceil(p / 100 * len(values)) - 1)]


def thin(points, n=HISTORY_POINTS):
    """At most about n evenly spread points, always keeping the last one."""
    if len(points) <= n:
        return points
    step = len(points) / n
    picked = [points[int(i * step)] for i in range(n)]
    if picked[-1] is not points[-1]:
        picked.append(points[-1])
    return picked


def folder_size(path, skip=()):
    """Bytes used by the files under path (symbolic links are not followed; folders in skip are left out)."""
    skip = {os.path.realpath(p) for p in skip if p}
    total, stack = 0, [path]
    while stack:
        folder = stack.pop()
        if os.path.realpath(folder) in skip:
            continue
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                pass
    return total


def tail(text, limit=MAX_LOG_CHARS):
    text = text if isinstance(text, str) else ('' if text is None else str(text))
    return text if len(text) <= limit else text[-limit:]


def concern_id(kind, scope, key):
    return hashlib.sha256(f'{kind}|{scope}|{key}'.encode('utf-8')).hexdigest()


class Admin:
    """The staff dashboard API. league may be a stub: worker_status(), scheduling_open(), started_at, paused,
    threads and changed() are all optional."""

    def __init__(self, store, league):
        self.store = store
        self.league = league
        self.created_at = time.time()
        db_file = next((r['file'] for r in store.q('PRAGMA database_list') if r['name'] == 'main'), '') or ''
        self.data_dir = os.path.dirname(db_file) if db_file else core.DATA
        same = os.path.realpath(self.data_dir) == os.path.realpath(core.DATA)
        self.uploads_dir = core.UPLOADS_DIR if same else os.path.join(self.data_dir, 'uploads')
        self.runtime_dir = core.RUNTIME_DIR
        self.lock = threading.Lock()          # team changes
        self.scan_lock = threading.Lock()     # security scans
        self.pruned_at = 0.0

    # --- entry point --------------------------------------------------------------------------------------
    def handle(self, method, parts, query, body, token, client_ip, browser_id, request_id):
        """Answer one /api/admin/* request. Returns (status, payload, content type, extra headers); payload is
        JSON-serialisable, or bytes for the ZIP download. client_ip, browser_id and request_id are part of the
        request log, which server.py writes."""
        try:
            self.check_token(token)
            method = 'GET' if method == 'HEAD' else method
            found = match_endpoint(list(parts))
            if not found:
                raise AdminError(404, 'Unknown API endpoint')
            for m, handler, param in found:
                if m == method:
                    args = [] if param is None else [param]
                    if m == 'POST' and handler in ('create_team', 'edit_team', 'set_visibility'):
                        args.append(self.json_body(body or b''))
                    status, payload, headers = getattr(self, handler)(*args, query=query or {})
                    break
            else:
                allowed = ', '.join(sorted({m for m, _, _ in found}))
                raise AdminError(405, 'Method not allowed.', [('Allow', allowed)])
        except AdminError as exc:
            if exc.status == 401:
                exc.headers.append(('WWW-Authenticate', 'Bearer'))
            return exc.status, {'error': str(exc)}, JSON_TYPE, NO_STORE + exc.headers
        except Exception:
            traceback.print_exc()
            return 500, {'error': 'The arena could not complete this request.'}, JSON_TYPE, list(NO_STORE)
        if isinstance(payload, (bytes, bytearray)):
            return status, bytes(payload), 'application/zip', NO_STORE + headers
        return status, payload, JSON_TYPE, NO_STORE + headers

    def check_token(self, token):
        if token and self.store.is_admin_token(token):
            return
        if token and self.store.team_by_token(token) is not None:
            raise AdminError(403, 'Team tokens do not grant instructor access.')
        raise AdminError(401, 'Administrator token required.')

    @staticmethod
    def json_body(body):
        if len(body) > MAX_BODY:
            raise AdminError(413, 'The request body is too large.')
        try:
            return json.loads(body.decode('utf-8')) if body else None
        except (UnicodeDecodeError, ValueError):
            raise AdminError(400, 'The request body must be JSON.')

    @staticmethod
    def arg(query, name):
        value = query.get(name)
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        return value if isinstance(value, str) else None

    def notify(self):
        fn = getattr(self.league, 'changed', None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def team_names(self):
        return {t['id']: t['name'] for t in self.store.q('SELECT id, name FROM teams')}

    def started_at(self):
        """When the API started (the league's start time if it has one)."""
        ts = to_ts(getattr(self.league, 'started_at', None))
        return ts if ts else self.created_at

    def submissions_open(self):
        fn = getattr(self.league, 'scheduling_open', None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return True
        paused = getattr(self.league, 'paused', None)
        if paused is not None and hasattr(paused, 'is_set'):
            return not paused.is_set()
        return True

    # --- status -------------------------------------------------------------------------------------------
    def status(self, query):
        """GET status: the overview, the security summary and the diagnostics totals."""
        now = time.time()
        self.housekeeping(now)
        self.scan(now)
        if not callable(getattr(self.league, 'sample_disk', None)):     # the league samples it itself
            self.sample_disk(now)
        counts = {s: 0 for s in STATUSES}
        for r in self.store.q('SELECT status, COUNT(*) AS n FROM submissions GROUP BY status'):
            counts[r['status']] = r['n']
        states = {s: 0 for s in JOB_STATES}
        for r in self.store.q('SELECT state, COUNT(*) AS n FROM jobs GROUP BY state'):
            states[r['state']] = r['n']
        expired = self.store.one("SELECT COUNT(*) AS n FROM jobs WHERE state='leased' AND lease_expires_at IS NOT NULL "
                                 "AND lease_expires_at < ?", (now,))['n']
        workers = self.workers(now)
        return 200, {
            'at': now_iso(now),
            'games': self.store.one("SELECT COUNT(*) AS n FROM games WHERE state='done'")['n'],
            'registeredTeams': self.store.one('SELECT COUNT(*) AS n FROM teams')['n'],
            'submissionsOpen': self.submissions_open(),
            'submissions': counts,
            'queue': {'states': states, 'expiredLeases': expired},
            'telemetry': self.telemetry(now, workers),
            'security': self.security_summary(),
            'workerActivity': [self.worker_activity(w, now) for w in workers],
            'submissionHistory': self.submission_history(),
            'gameHistory': self.game_history(),
            'jobDurations': self.job_durations(now),
            'eloHistoryJobs': self.elo_history_jobs(now),
            'diskUsage': self.disk_usage(now),
        }, []

    def telemetry(self, now, workers):
        row = self.store.one('SELECT COUNT(*) AS n, '
                             'SUM(CASE WHEN status IN (401, 403) OR auth_rejected=1 THEN 1 ELSE 0 END) AS auth, '
                             'SUM(CASE WHEN status >= 400 AND status < 500 THEN 1 ELSE 0 END) AS client, '
                             'SUM(CASE WHEN status >= 500 THEN 1 ELSE 0 END) AS server FROM requests')
        seen = []
        for w in workers:
            if w['lastSeen'] is None or now - w['lastSeen'] >= WORKER_VISIBLE:
                continue
            seen.append({'id': w['id'], 'recent': now - w['lastSeen'] < WORKER_RECENT, 'lastSeen': w['lastSeen'],
                         'samples': self.worker_samples(w['id'], now)})
        return {'uptimeSeconds': int(max(0, now - self.started_at())), 'requests': row['n'] or 0,
                'authRejections': row['auth'] or 0, 'clientErrors': row['client'] or 0,
                'serverErrors': row['server'] or 0, 'workers': seen}

    # --- workers ------------------------------------------------------------------------------------------
    def workers(self, now):
        """The league's workers: [{'id', 'lastSeen' (s or None), 'state' (or None), 'job' (jobs row or None)}].

        league.worker_status() may return a list (or a dict keyed by worker id) of dicts with 'id', 'lastSeen'
        (Unix seconds), 'state' and 'job' (a job id, or a dict with 'id'). Without it, the league's threads,
        the leased jobs and the resource samples are used."""
        found = {}
        fn = getattr(self.league, 'worker_status', None)
        raw = None
        if callable(fn):
            try:
                raw = fn()
            except Exception:
                raw = None
        if isinstance(raw, dict):
            raw = [dict(v, id=v.get('id') or v.get('worker') or k) if isinstance(v, dict) else {'id': k}
                   for k, v in raw.items()]
        if isinstance(raw, (list, tuple)):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                wid = item.get('id') or item.get('worker') or item.get('workerId') or item.get('name')
                if not wid:
                    continue
                job = item.get('job', item.get('job_id', item.get('jobId')))
                live = job if isinstance(job, dict) else None
                job = live.get('id') if live else job
                seen = to_ts(item.get('lastSeen', item.get('last_seen')))
                found[str(wid)] = {'id': str(wid), 'lastSeen': seen if seen and seen > 0 else None,
                                   'state': item.get('state'), 'job': job if isinstance(job, str) else None,
                                   'live': live}
        else:
            for t in getattr(self.league, 'threads', None) or []:
                name = getattr(t, 'name', None)
                if name and re.search(r'-[0-9]+$', name):        # game workers, not helper threads
                    alive = getattr(t, 'is_alive', lambda: False)()
                    found[name] = {'id': name, 'lastSeen': now if alive else None, 'state': None, 'job': None,
                                   'live': None}
        leased = self.store.q("SELECT * FROM jobs WHERE state='leased' AND worker IS NOT NULL "
                              "ORDER BY started_at DESC")
        for job in leased:
            w = found.setdefault(job['worker'], {'id': job['worker'], 'lastSeen': None, 'state': None, 'job': None,
                                                 'live': None})
            if w['job'] is None:
                w['job'] = job['id']
            if raw is None:
                seen = job['stage_started_at'] or job['started_at']
                w['lastSeen'] = max(w['lastSeen'] or 0, seen or 0) or None
        for r in self.store.q("SELECT key, MAX(at) AS at FROM samples WHERE kind='worker' AND at>=? GROUP BY key",
                              (now - WORKER_VISIBLE,)):
            w = found.setdefault(r['key'], {'id': r['key'], 'lastSeen': None, 'state': None, 'job': None,
                                            'live': None})
            if raw is None or w['lastSeen'] is None:
                w['lastSeen'] = max(w['lastSeen'] or 0, r['at']) or None
        jobs = {j['id']: j for j in leased}
        for w in found.values():
            if w['job'] and w['job'] not in jobs:
                jobs[w['job']] = self.store.one('SELECT * FROM jobs WHERE id=?', (w['job'],))
            w['job'] = jobs.get(w['job']) if w['job'] else None
        return sorted(found.values(), key=lambda w: w['id'])

    def worker_activity(self, w, now):
        job = w['job']
        expired = job is not None and job['state'] == 'leased' and job['lease_expires_at'] is not None \
            and job['lease_expires_at'] < now
        if w['lastSeen'] is None or now - w['lastSeen'] >= WORKER_RECENT:
            state = 'unresponsive'
        elif w['state'] in ('idle', 'busy', 'expired'):      # the league knows best
            state = w['state']
        else:
            state = 'expired' if expired else 'busy' if job else 'idle'
        info = {}
        if job is not None:
            info = {'id': job['id'], 'kind': job['kind'], 'stage': job['stage'],
                    'participants': loads(job['participants'], []), 'startedAt': job['started_at'],
                    'stageStartedAt': job['stage_started_at'] or job['started_at']}
        live = w.get('live')
        if isinstance(live, dict) and live.get('id'):           # the league's own view is the most recent
            info.update({k: live[k] for k in ('id', 'kind', 'stage') if live.get(k) is not None})
            if isinstance(live.get('participants'), list):
                info['participants'] = live['participants']
            for key in ('startedAt', 'stageStartedAt'):
                if to_ts(live.get(key)):
                    info[key] = to_ts(live.get(key))
            info.setdefault('kind', 'match')
        ok = info.get('id') and isinstance(info.get('participants'), list)
        return {'id': w['id'], 'state': state, 'lastSeen': w['lastSeen'], 'job': info if ok else None}

    def worker_samples(self, worker_id, now):
        """Resource samples of one worker (kind 'worker', value {'cpuPercent', 'memoryPercent'}), last hour."""
        rows = self.store.q("SELECT at, value FROM samples WHERE kind='worker' AND key=? AND at>=? "
                            "ORDER BY at DESC LIMIT 60", (worker_id, now - WORKER_VISIBLE))
        out = []
        for r in reversed(rows):
            value = loads(r['value'], {})
            cpu = value.get('cpuPercent', value.get('cpu'))
            mem = value.get('memoryPercent', value.get('memory'))
            out.append({'at': r['at'],
                        'cpuPercent': cpu if isinstance(cpu, (int, float)) and not isinstance(cpu, bool) else None,
                        'memoryPercent': mem if isinstance(mem, (int, float)) and not isinstance(mem, bool)
                        else None})
        return out

    # --- charts -------------------------------------------------------------------------------------------
    def submission_history(self):
        """Cumulative received versions (all statuses), by upload time."""
        times = sorted(t for t in (iso_to_ts(r['created_at']) for r in self.store.q('SELECT created_at '
                                                                                     'FROM submissions'))
                       if t is not None)
        return thin([{'at': int(t * 1000), 'count': i} for i, t in enumerate(times, 1)])

    def game_history(self):
        """Cumulative completed games, counted when their results were recorded."""
        row = self.store.one("SELECT COUNT(*) AS n, MIN(created_ms) AS lo, MAX(created_ms) AS hi FROM games "
                             "WHERE state='done' AND created_ms IS NOT NULL")
        if not row['n']:
            return []
        width = max(1, -(-(row['hi'] - row['lo'] + 1) // HISTORY_POINTS))
        total, points = 0, []
        for r in self.store.q("SELECT CAST((created_ms - ?) / ? AS INTEGER) AS b, COUNT(*) AS n, "
                              "MAX(created_ms) AS at FROM games WHERE state='done' AND created_ms IS NOT NULL "
                              "GROUP BY b ORDER BY b", (row['lo'], width)):
            total += r['n']
            points.append({'at': r['at'], 'count': total})
        return points

    def job_durations(self, now):
        """Wall clock time of the jobs finished in the past 48 hours, from worker claim to completion."""
        since = now - 48 * 3600

        def durations(sql):
            return [max(0.0, r['d']) for r in self.store.q(sql, (since,)) if r['d'] is not None]
        play = durations("SELECT finished_at - started_at AS d FROM jobs WHERE kind='match' AND state='completed' "
                         "AND finished_at >= ? AND started_at IS NOT NULL")
        build = durations("SELECT finished_at - started_at AS d FROM jobs WHERE kind='build' AND state IN "
                          "('completed', 'failed') AND finished_at >= ? AND started_at IS NOT NULL")
        return {'since': int(since * 1000), 'until': int(now * 1000), 'play': self.duration_stats(play),
                'compile': self.duration_stats(build)}

    @staticmethod
    def duration_stats(values):
        values = sorted(values)
        if not values:
            return {'count': 0, 'bins': [], 'medianSeconds': None, 'p95Seconds': None}
        top = values[-1]
        width = next((w for w in BIN_WIDTHS if top < w * 12), None) or (int(top // 12) + 1)
        bins = [{'fromSeconds': i * width, 'toSeconds': (i + 1) * width, 'count': 0}
                for i in range(int(top // width) + 1)]
        for v in values:
            bins[min(len(bins) - 1, int(v // width))]['count'] += 1
        return {'count': len(values), 'bins': bins, 'medianSeconds': round(percentile(values, 50), 3),
                'p95Seconds': round(percentile(values, 95), 3)}

    @staticmethod
    def elo_history_jobs(now):
        """The home arena computes the Elo history on demand (no cache jobs): an empty but valid record."""
        until = int(now * 1000)

        def group():
            return {'count': 0, 'failed': 0, 'points': [], 'latest': None, 'maxDurationMs': None,
                    'p95DurationMs': None}
        return {'available': True, 'persistenceHealthy': True, 'since': until - 30 * 86400000, 'until': until,
                'running': None, 'recent': [], 'groups': {k: group() for k in ('rebuild', 'incremental', 'check')}}

    def sample_disk(self, now=None, force=False):
        """Record the size of the arena data (database, uploads, builds, replays; not the runtime) at most once a
        minute. The status call does this when the league does not sample the disk itself."""
        now = time.time() if now is None else now
        last = self.store.one("SELECT MAX(at) AS at FROM samples WHERE kind='disk'")['at']
        if not force and last is not None and now - last < DISK_EVERY:
            return
        if not os.path.isdir(self.data_dir):
            return
        size = folder_size(self.data_dir, skip=[self.runtime_dir])
        self.store.add_sample('disk', 'data', {'bytes': size}, at=now, keep_seconds=DISK_KEEP)

    def disk_usage(self, now):
        points = []
        for r in self.store.q("SELECT at, value FROM samples WHERE kind='disk' ORDER BY at"):
            value = parse(r['value'])
            size = value.get('bytes') if isinstance(value, dict) else value
            if isinstance(size, (int, float)) and not isinstance(size, bool) and size >= 0:
                points.append({'at': int(r['at'] * 1000), 'bytes': int(size)})
        fresh = not points or now * 1000 - points[-1]['at'] <= 180000
        return {'available': fresh, 'points': thin(points)}

    # --- security -----------------------------------------------------------------------------------------
    def security_summary(self):
        names = self.team_names()
        items = [self.concern_json(r, names) for r in self.store.q('SELECT * FROM security ORDER BY last_at DESC')]
        ips, browsers = set(), set()
        for item in items:
            origins = item['origins'] + [u['origin'] for u in item['uploads'] if isinstance(u.get('origin'), dict)]
            for o in origins:
                if o.get('clientIp'):
                    ips.add(o['clientIp'])
                if o.get('browserId'):
                    browsers.add(o['browserId'])
        return {'unreviewed': sum(1 for i in items if i['acknowledgedAt'] is None and i['kind'] != 'monitoring'),
                'omitted': int(self.store.meta('security_omitted', 0) or 0),
                'identityHistory': self.identity_history(ips, browsers, names), 'items': items}

    @staticmethod
    def concern_json(r, names):
        teams = [{'id': t.get('id'), 'name': names.get(t.get('id'), t.get('name') or t.get('id') or '')}
                 for t in loads(r['teams'], []) if isinstance(t, dict)]
        uploads = []
        for u in loads(r['uploads'], []):
            if isinstance(u, dict):
                uploads.append({'team': names.get(u.get('teamId'), u.get('team') or ''), 'version': u.get('version'),
                                'origin': u.get('origin') if isinstance(u.get('origin'), dict) else None})
        item = {'id': r['id'], 'kind': r['kind'], 'severity': r['severity'], 'count': r['count'],
                'countIsLowerBound': bool(r['count_lower_bound']), 'teams': teams, 'scope': r['scope'],
                'detail': r['detail'], 'firstAt': r['first_at'], 'lastAt': r['last_at'],
                'acknowledgedAt': r['acknowledged_at'], 'jobIds': loads(r['job_ids'], []), 'uploads': uploads,
                'origins': loads(r['origins'], []), 'originsTruncated': bool(r['origins_truncated'])}
        if r['correlation']:
            item['correlation'] = loads(r['correlation'], {})
        return item

    def identity_history(self, ips, browsers, names=None):
        """Sign-in history of some IPs and browser IDs: which teams signed in from them, newest first."""
        names = names if names is not None else self.team_names()
        out = {'available': True, 'ipTeams': {}, 'browserTeams': {}}
        for kind, keys, field in (('ip', ips, 'ipTeams'), ('browser', browsers, 'browserTeams')):
            if not keys:
                continue
            for r in self.store.q('SELECT * FROM identities WHERE kind=? ORDER BY last_seen DESC', (kind,)):
                if r['key'] not in keys:
                    continue
                entry = {'id': r['team'], 'name': names.get(r['team'], r['team']), 'firstSeen': r['first_seen'],
                         'lastSeen': r['last_seen']}
                if kind == 'browser':
                    entry['lastIp'] = r['last_ip']
                out[field].setdefault(r['key'], []).append(entry)
        return out

    def acknowledge(self, concern, query):
        """POST security/{id}/acknowledge: mark a concern reviewed (it may reopen, see the module docstring)."""
        row = self.store.one('SELECT * FROM security WHERE id=?', (concern,)) if HEX64.match(concern) else None
        if row is None:
            raise AdminError(404, 'Unknown security concern.')
        at = row['acknowledged_at']
        if at is None:
            at = time.time()
            self.store.run('UPDATE security SET acknowledged_at=? WHERE id=?', (at, concern))
        return 200, {'id': concern, 'acknowledgedAt': at}, []

    def scan(self, now=None):
        """Look for new security concerns in the games, builds, request log and sign-in history."""
        with self.scan_lock:
            now = time.time() if now is None else now
            self.scan_failures(now)
            self.scan_rejections(now)
            self.scan_shared_browsers(now)
            self.trim_concerns()

    def save_concern(self, row, fields, reopen):
        """Insert a concern, or update it (and mark it unreviewed again when reopen is true)."""
        for key in ('teams', 'job_ids', 'uploads', 'origins'):
            if key in fields and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key])
        if 'correlation' in fields and fields['correlation'] is not None and not isinstance(fields['correlation'], str):
            fields['correlation'] = json.dumps(fields['correlation'])
        if row is None:
            cols = ', '.join(fields)
            self.store.run(f'INSERT INTO security({cols}) VALUES({", ".join("?" * len(fields))})',
                           tuple(fields.values()))
            return
        if reopen:
            fields['acknowledged_at'] = None
        cols = ', '.join(f'{k}=?' for k in fields if k != 'id')
        self.store.run(f'UPDATE security SET {cols} WHERE id=?',
                       (*[v for k, v in fields.items() if k != 'id'], row['id']))

    def scan_failures(self, now):
        """5 or more consecutive build or game failures of one team within 30 minutes."""
        last = self.store.meta('admin_failures_scan')
        start = (last - 3600) if isinstance(last, (int, float)) else now - FIRST_SCAN_DAYS * 86400
        events = defaultdict(list)
        for g in self.store.q("SELECT id, white, black, white_sub, black_sub, failed_side, state, created_ms, "
                              "reason, raw_reason, job_id FROM games WHERE state IN ('done', 'void') "
                              "AND created_ms >= ?", (int(start * 1000),)):
            for side in ('white', 'black'):
                failed = g['failed_side'] == side
                if g['state'] == 'void' and not failed:
                    continue
                events[g[side]].append({'at': g['created_ms'] / 1000, 'key': f'game:{g["id"]}', 'failed': failed,
                                        'sub': g[f'{side}_sub'], 'job': g['job_id'],
                                        'what': f'game {g["id"]}', 'reason': g['raw_reason'] or g['reason'] or ''})
        for s in self.store.q("SELECT s.id, s.team, s.version, s.status, s.status_message, s.created_at, s.job_id, "
                              "j.finished_at FROM submissions s LEFT JOIN jobs j ON j.id = s.job_id "
                              "WHERE s.status IN ('validated', 'active', 'retired', 'rejected')"):
            at = s['finished_at'] or iso_to_ts(s['created_at'])
            if at is None or at < start:
                continue
            events[s['team']].append({'at': at, 'key': f'build:{s["id"]}', 'failed': s['status'] == 'rejected',
                                      'sub': s['id'], 'job': s['job_id'], 'what': 'build',
                                      'reason': s['status_message'] or ''})
        self.store.set_meta('admin_failures_scan', now)
        names = self.team_names()
        for team_id, evs in events.items():
            if team_id not in names:
                continue
            evs.sort(key=lambda e: (e['at'], e['key']))
            flagged, run = [], []
            for e in evs + [None]:
                if e is not None and e['failed']:
                    run.append(e)
                    continue
                marks = set()
                for i in range(len(run) - FAILURE_RUN + 1):
                    if run[i + FAILURE_RUN - 1]['at'] - run[i]['at'] <= FAILURE_WINDOW:
                        marks.update(range(i, i + FAILURE_RUN))
                flagged += [run[i] for i in sorted(marks)]
                run = []
            if flagged:
                self.add_failures(team_id, names[team_id], flagged)

    def add_failures(self, team_id, team_name, flagged):
        cid = concern_id('failures', 'Team', team_id)
        row = self.store.one('SELECT * FROM security WHERE id=?', (cid,))
        new = [e for e in flagged if row is None or e['at'] > row['last_at']]
        if not new:
            return
        job_ids = loads(row['job_ids'], []) if row else []
        for e in new:
            if e['job'] and e['job'] not in job_ids:
                job_ids.append(e['job'])
        uploads = loads(row['uploads'], []) if row else []
        for sub_id in dict.fromkeys(e['sub'] for e in new):
            sub = self.store.submission(sub_id)
            if sub is None:
                continue
            uploads = [u for u in uploads if u.get('version') != sub['version']]
            uploads.append({'teamId': team_id, 'team': team_name, 'version': sub['version'],
                            'origin': self.upload_origin(sub)})
        latest = new[-1]
        version = latest['sub'].rsplit('-v', 1)[-1]
        reason = f': {latest["reason"]}' if latest['reason'] else ''
        detail = (f'At least {FAILURE_RUN} consecutive build or game failures within 30 minutes. '
                  f'Latest: v{version} {latest["what"]}{reason}')[:500]
        self.save_concern(row, {'id': cid, 'kind': 'failures', 'severity': 'medium',
                                'count': (row['count'] if row else 0) + len(new),
                                'teams': [{'id': team_id, 'name': team_name}], 'scope': 'Team', 'detail': detail,
                                'first_at': row['first_at'] if row else new[0]['at'], 'last_at': latest['at'],
                                'job_ids': job_ids[-20:], 'uploads': uploads[-MAX_ORIGINS:]}, reopen=True)

    def upload_origin(self, sub):
        """Where an upload came from: submissions.uploaded_from holds the upload's request id (32 hex) or a JSON
        object {clientIp, ipSource, browserId, at, requestId}. Without it, the team's successful upload request
        logged just after the submission was created is used. None if nothing was recorded."""
        value = sub['uploaded_from'] if 'uploaded_from' in sub.keys() else None
        if not value:
            created = iso_to_ts(sub['created_at']) if sub['source'] == 'upload' else None
            row = None if created is None else self.store.one(
                "SELECT * FROM requests WHERE at >= ? AND at <= ? AND team=? AND method='POST' "
                "AND route='/api/submissions' AND status < 400 ORDER BY at LIMIT 1",
                (created - 1, created + 300, sub['team']))
            return self.origin_of(row) if row else None
        data = parse(value)
        if data is None and isinstance(value, str) and HEX32.match(value):
            row = self.store.one('SELECT * FROM requests WHERE id=?', (value,))
            return self.origin_of(row) if row else None
        if not isinstance(data, dict):
            return None
        at = to_ts(data.get('at')) or iso_to_ts(sub['created_at']) or 0
        return {'clientIp': data.get('clientIp', data.get('ip')),
                'ipSource': data.get('ipSource', data.get('ip_source')) or 'peer',
                'browserId': data.get('browserId', data.get('browser')), 'at': at,
                'requestId': str(data.get('requestId', data.get('request_id')) or '')}

    @staticmethod
    def origin_of(r):
        return {'clientIp': r['ip'], 'ipSource': r['ip_source'] or 'peer', 'browserId': r['browser'], 'at': r['at'],
                'requestId': r['id']}

    @staticmethod
    def merge_origins(origins, new, truncated):
        """Keep the latest request of each IP/browser combination, at most eight combinations."""
        key = (new['clientIp'], new['browserId'])
        if any((o.get('clientIp'), o.get('browserId')) == key and (o.get('at') or 0) >= (new['at'] or 0)
               for o in origins):
            return origins, truncated
        origins = [o for o in origins if (o.get('clientIp'), o.get('browserId')) != key] + [new]
        origins.sort(key=lambda o: -(o.get('at') or 0))
        return origins[:MAX_ORIGINS], truncated or len(origins) > MAX_ORIGINS

    def scan_rejections(self, now):
        """Rejected team tokens, linked by IP or browser ID, at most 10 minutes apart: one concern each."""
        last = self.store.meta('admin_rejections_rowid', 0) or 0
        top = self.store.one('SELECT MAX(rowid) AS r FROM requests')['r'] or 0
        if top < last:                     # the request log was emptied
            last = 0
        rows = self.store.q('SELECT rowid AS rid, * FROM requests WHERE rowid > ? AND rowid <= ? AND auth_rejected=1 '
                            'AND at >= ? ORDER BY rowid', (last, top, now - FIRST_SCAN_DAYS * 86400))
        for r in rows:
            self.add_rejection(r)
        self.store.set_meta('admin_rejections_rowid', top)

    def add_rejection(self, r):
        origin = self.origin_of(r)
        row = None
        for c in self.store.q("SELECT * FROM security WHERE kind='authentication' AND last_at >= ? "
                              "ORDER BY last_at DESC", (r['at'] - REJECTION_GAP,)):
            origins = loads(c['origins'], [])
            if any((r['ip'] and o.get('clientIp') == r['ip']) or (r['browser'] and o.get('browserId') == r['browser'])
                   for o in origins):
                row = c
                break
        origins, truncated = self.merge_origins(loads(row['origins'], []) if row else [], origin,
                                                bool(row['origins_truncated']) if row else False)
        detail = f'Team token rejected. Latest request: {r["method"]} {r["route"]} ({r["status"]}).'[:500]
        self.save_concern(row, {'id': row['id'] if row else concern_id('authentication', 'Team', r['id']),
                                'kind': 'authentication', 'severity': 'medium',
                                'count': (row['count'] if row else 0) + 1, 'teams': [], 'scope': 'Team',
                                'detail': detail, 'first_at': min(row['first_at'], r['at']) if row else r['at'],
                                'last_at': max(row['last_at'], r['at']) if row else r['at'], 'job_ids': [],
                                'uploads': [], 'origins': origins, 'origins_truncated': int(truncated)}, reopen=True)

    def scan_shared_browsers(self, now):
        """One browser ID that signed in as several teams. Reopens only when another team appears."""
        groups = defaultdict(list)
        for r in self.store.q("SELECT * FROM identities WHERE kind='browser' ORDER BY first_seen, team"):
            groups[r['key']].append(r)
        names = None
        for browser, rows in groups.items():
            if len(rows) < 2:
                continue
            cid = concern_id('shared_browser', 'Team', browser)
            row = self.store.one('SELECT * FROM security WHERE id=?', (cid,))
            last_at = max(r['last_seen'] for r in rows)
            known = {t.get('id') for t in loads(row['teams'], [])} if row else set()
            new_team = any(r['team'] not in known for r in rows)
            if row is not None and not new_team and last_at <= row['last_at']:
                continue
            names = names if names is not None else self.team_names()
            if row is None or new_team:
                origins, truncated = [], False
                found = self.store.q('SELECT * FROM requests WHERE browser=? AND team IS NOT NULL '
                                     'ORDER BY rowid DESC LIMIT 500', (browser,))
            else:                              # only the requests since the last update (the "at" index)
                origins, truncated = loads(row['origins'], []), bool(row['origins_truncated'])
                found = self.store.q('SELECT * FROM requests WHERE at > ? AND browser=? AND team IS NOT NULL',
                                     (row['last_at'] - 60, browser))
            for q in found:
                origins, truncated = self.merge_origins(origins, self.origin_of(q), truncated)
            teams = [{'id': r['team'], 'name': names.get(r['team'], r['team'])} for r in rows]
            self.save_concern(row, {'id': cid, 'kind': 'shared_browser', 'severity': 'medium', 'count': len(rows),
                                    'teams': teams, 'scope': 'Team',
                                    'detail': f'One browser ID signed in as {len(rows)} different teams.',
                                    'first_at': row['first_at'] if row else rows[1]['first_seen'],
                                    'last_at': last_at, 'job_ids': [], 'uploads': [], 'origins': origins,
                                    'origins_truncated': int(truncated), 'correlation': {'value': browser}},
                              reopen=new_team)

    def trim_concerns(self):
        """Keep at most 256 concerns (reviewed ones go first); count the rest as omitted."""
        n = self.store.one('SELECT COUNT(*) AS n FROM security')['n']
        if n <= MAX_CONCERNS:
            return
        extra = n - MAX_CONCERNS
        for r in self.store.q('SELECT id FROM security ORDER BY (acknowledged_at IS NULL), last_at LIMIT ?', (extra,)):
            self.store.run('DELETE FROM security WHERE id=?', (r['id'],))
        self.store.set_meta('security_omitted', int(self.store.meta('security_omitted', 0) or 0) + extra)

    def housekeeping(self, now):
        """Retention: the request log 30 days (at most 200,000 rows); sign-in history 180 days after last use
        (at most 10,000 pairs per kind). Runs at most every 10 minutes."""
        if now - self.pruned_at < 600:
            return
        self.pruned_at = now
        self.store.run('DELETE FROM requests WHERE at < ?', (now - REQUEST_DAYS * 86400,))
        row = self.store.one('SELECT rowid AS r FROM requests ORDER BY rowid DESC LIMIT 1 OFFSET ?', (MAX_REQUESTS,))
        if row:
            self.store.run('DELETE FROM requests WHERE rowid <= ?', (row['r'],))
        self.store.run('DELETE FROM identities WHERE last_seen < ?', (now - IDENTITY_DAYS * 86400,))
        for kind in ('ip', 'browser'):
            row = self.store.one('SELECT last_seen FROM identities WHERE kind=? ORDER BY last_seen DESC '
                                 'LIMIT 1 OFFSET ?', (kind, MAX_IDENTITIES))
            if row:
                self.store.run('DELETE FROM identities WHERE kind=? AND last_seen <= ?', (kind, row['last_seen']))

    # --- teams --------------------------------------------------------------------------------------------
    def team_json(self, team_id):
        t = self.store.team(team_id)
        if t is None:
            raise AdminError(404, 'Unknown team.')
        token = t['token'] or self.store.set_token(team_id)
        return {'id': t['id'], 'name': t['name'], 'hidden': bool(t['hidden']), 'staff': bool(t['staff']),
                'external': bool(t['external']), 'notes': loads(t['notes'], []), 'members': loads(t['members'], []),
                'token': token}

    def teams(self, query):
        """GET teams: every team with its private members and its token."""
        rows = self.store.q('SELECT id FROM teams ORDER BY name')
        return 200, {'items': [self.team_json(r['id']) for r in rows]}, []

    @staticmethod
    def team_details(body):
        """The fields of a create or edit request, checked with the dashboard's rules."""
        if not isinstance(body, dict):
            raise AdminError(400, 'Send the team details as a JSON object.')
        staff, external = body.get('staff', False), body.get('external', False)
        if not isinstance(staff, bool) or not isinstance(external, bool):
            raise AdminError(400, 'Staff and External must be on or off.')
        name, members, notes = body.get('name'), body.get('members', []), body.get('notes', [])
        if (not isinstance(name, str) or not isinstance(members, list)
                or not all(isinstance(m, str) for m in members)):
            raise AdminError(400, NAME_RULES)
        name, members = name.strip(JS_SPACE), [m.strip(JS_SPACE) for m in members]
        if not printable(name, 25) or not all(printable(m, 128) for m in members):
            raise AdminError(400, NAME_RULES)
        if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
            raise AdminError(400, NOTE_RULES)
        notes = [n.strip(JS_SPACE) for n in notes]
        if not all(printable(n, 512) for n in notes) or sum(len(n) for n in notes) > 4096:
            raise AdminError(400, NOTE_RULES)
        return {'name': name, 'staff': staff, 'external': external, 'notes': notes, 'members': members}

    def create_team(self, body, query):
        """POST teams: create a team with the id chosen by the dashboard. Repeating an identical create returns
        the team; a different one with the same id is refused."""
        team_id = body.get('id') if isinstance(body, dict) else None
        if not isinstance(team_id, str) or not HEX32.match(team_id):
            raise AdminError(400, 'Invalid team identifier.')
        details = self.team_details(body)
        with self.lock:
            t = self.store.team(team_id)
            if t is not None:
                same = (t['name'] == details['name'] and bool(t['staff']) == details['staff']
                        and bool(t['external']) == details['external']
                        and loads(t['notes'], []) == details['notes'] and loads(t['members'], []) == details['members'])
                if not same:
                    raise AdminError(409, ID_DIFFERENT)
                return 200, self.team_json(team_id), []
            used = self.store.one('SELECT 1 FROM submissions WHERE team=? UNION ALL SELECT 1 FROM games WHERE white=? '
                                  'OR black=? UNION ALL SELECT 1 FROM identities WHERE team=? LIMIT 1',
                                  (team_id, team_id, team_id, team_id))
            if used is not None:
                raise AdminError(409, ID_IN_USE)
            problem = team_name_error(self.store, details['name'])
            if problem is not None:
                raise AdminError(400 if problem == NAME_RULES else 409, problem)
            try:
                self.store.add_team(details['name'], staff=details['staff'], external=details['external'],
                                    team_id=team_id, notes=details['notes'], members=details['members'])
            except sqlite3.IntegrityError:
                raise AdminError(409, NAME_OVERLAP)
        self.notify()
        return 201, self.team_json(team_id), []

    def edit_team(self, team_id, body, query):
        """POST teams/{id}: change the name, students, public notes and labels. Token, submissions and Elo stay."""
        if self.store.team(team_id) is None:
            raise AdminError(404, 'Unknown team.')
        if isinstance(body, dict) and body.get('id') not in (None, team_id):
            raise AdminError(400, 'The team identifier cannot change.')
        details = self.team_details(body)
        with self.lock:
            t = self.store.team(team_id)
            if name_key(t['name']) != name_key(details['name']):
                problem = team_name_error(self.store, details['name'], team_id)
                if problem is not None:
                    raise AdminError(400 if problem == NAME_RULES else 409, problem)
            try:
                self.store.run('UPDATE teams SET name=?, staff=?, external=?, notes=?, members=? WHERE id=?',
                               (details['name'], int(details['staff']), int(details['external']),
                                json.dumps(details['notes']), json.dumps(details['members']), team_id))
            except sqlite3.IntegrityError:
                raise AdminError(409, NAME_OVERLAP)
        self.notify()
        return 200, self.team_json(team_id), []

    def set_visibility(self, team_id, body, query):
        """POST teams/{id}/visibility {"hidden": bool}: hidden teams leave the public standings and matchmaking
        (server.py and league.py read teams.hidden); their tokens, submissions, Elo and games stay."""
        if not isinstance(body, dict) or not isinstance(body.get('hidden'), bool):
            raise AdminError(400, 'Send {"hidden": true} or {"hidden": false}.')
        if self.store.team(team_id) is None:
            raise AdminError(404, 'Unknown team.')
        self.store.run('UPDATE teams SET hidden=? WHERE id=?', (int(body['hidden']), team_id))
        hidden_by_config = self.store.meta('config_hidden', [])
        if team_id in hidden_by_config:               # staff decided: players.json no longer shows or hides it
            self.store.set_meta('config_hidden', [t for t in hidden_by_config if t != team_id])
        self.notify()
        return 200, self.team_json(team_id), []

    def rotate_token(self, team_id, query):
        """POST teams/{id}/rotate-token: a new token; the old one stops working at once."""
        if self.store.team(team_id) is None:
            raise AdminError(404, 'Unknown team.')
        self.store.set_token(team_id)
        return 200, self.team_json(team_id), []

    # --- submissions --------------------------------------------------------------------------------------
    def zip_path(self, sub_id):
        if not SUB_ID.match(sub_id):
            return None
        path = os.path.join(self.uploads_dir, f'{sub_id}.zip')
        root = os.path.realpath(self.uploads_dir)
        return path if os.path.realpath(path).startswith(root + os.sep) and os.path.isfile(path) else None

    def submissions(self, query):
        """GET status/submissions?state&team&cursor: every received version, newest first, 50 per page."""
        state, team, cursor = self.arg(query, 'state'), self.arg(query, 'team'), self.arg(query, 'cursor')
        where, args = [], []
        if state:
            if state not in STATUSES:
                raise AdminError(400, 'Unknown submission status.')
            where.append('s.status=?')
            args.append(state)
        if team and team.strip():
            text = team.strip().lower()
            ids = [t['id'] for t in self.store.q('SELECT id, name FROM teams')
                   if text in t['name'].lower() or t['id'] == team.strip()]
            where.append(f's.team IN ({", ".join("?" * len(ids))})' if ids else '0')
            args += ids
        if cursor:
            if not number(cursor):
                raise AdminError(400, 'Invalid cursor.')
            where.append('s.rowid < ?')
            args.append(number(cursor))
        rows = self.store.q(f'SELECT s.rowid AS rid, s.*, t.name AS team_name FROM submissions s LEFT JOIN teams t '
                            f'ON t.id = s.team {"WHERE " + " AND ".join(where) if where else ""} '
                            f'ORDER BY s.rowid DESC LIMIT ?', (*args, PAGE + 1))
        items = []
        for s in rows[:PAGE]:
            path = self.zip_path(s['id'])
            size = s['source_bytes'] if s['source_bytes'] is not None else (os.path.getsize(path) if path else 0)
            items.append({'id': s['id'], 'team': s['team_name'] or s['team'], 'teamId': s['team'],
                          'version': s['version'], 'status': s['status'], 'message': s['status_message'] or '',
                          'createdAt': s['created_at'], 'sourceBytes': size, 'sourceAvailable': path is not None,
                          'jobId': s['job_id']})
        more = len(rows) > PAGE
        return 200, {'items': items, 'nextCursor': rows[PAGE - 1]['rid'] if more else None}, []

    def source(self, sub_id, query):
        """GET submissions/{id}/source: the uploaded ZIP as it was received."""
        path = self.zip_path(sub_id) if self.store.submission(sub_id) is not None else None
        if path is None:
            raise AdminError(404, 'The submitted ZIP is unavailable.')
        with open(path, 'rb') as f:
            data = f.read()
        return 200, data, [('Content-Disposition', f'attachment; filename="{sub_id}.zip"')]

    # --- games --------------------------------------------------------------------------------------------
    def matchups(self, query):
        """GET games/matchups?hours=1..48: completed games per pair of teams (both colours, all versions)."""
        hours = number(self.arg(query, 'hours'), 2)
        if hours is None or not 1 <= hours <= 48:
            raise AdminError(400, 'hours must be a whole number from 1 to 48.')
        at = core.now_ms()
        since = at - hours * 3600000
        played = defaultdict(int)
        for r in self.store.q("SELECT team, COUNT(*) AS n FROM (SELECT white AS team FROM games WHERE state='done' "
                              "UNION ALL SELECT black FROM games WHERE state='done') GROUP BY team"):
            played[r['team']] = r['n']
        rows = self.store.q('SELECT * FROM teams')
        ranked = sorted((t for t in rows if played[t['id']] or t['fixed_rating'] is not None),
                        key=lambda t: (-t['rating'], t['name'].lower()))
        unranked = sorted((t for t in rows if not (played[t['id']] or t['fixed_rating'] is not None)),
                          key=lambda t: t['name'].lower())
        order = (ranked + unranked)[:MAX_TEAMS]
        index = {t['id']: i for i, t in enumerate(order)}
        pairs = defaultdict(int)
        for g in self.store.q("SELECT white, black FROM games WHERE state='done' AND created_ms > ? "
                              "AND created_ms <= ?", (since, at)):
            a, b = g['white'], g['black']
            if a != b and a in index and b in index:
                pairs[tuple(sorted((a, b), key=index.get))] += 1
        matchups = [{'row': a, 'column': b, 'games': n}
                    for (a, b), n in sorted(pairs.items(), key=lambda kv: (index[kv[0][0]], index[kv[0][1]]))]
        teams = [{'id': t['id'], 'name': t['name'], 'staff': bool(t['staff']), 'external': bool(t['external']),
                  'hidden': bool(t['hidden'])} for t in order]
        return 200, {'at': at, 'since': since, 'hours': hours, 'totalGames': sum(pairs.values()), 'teams': teams,
                     'matchups': matchups}, []

    # --- jobs ---------------------------------------------------------------------------------------------
    def jobs(self, query):
        """GET jobs?sort&order&team&state&kind&worker&offset: builds and matches, 50 per page."""
        sort, order = self.arg(query, 'sort') or 'queued', self.arg(query, 'order') or 'desc'
        if sort not in JOB_SORTS or order not in ('asc', 'desc'):
            raise AdminError(400, 'Unknown sort or order.')
        where, args = [], []
        state, kind = self.arg(query, 'state'), self.arg(query, 'kind')
        if state:
            if state not in JOB_STATES:
                raise AdminError(400, 'Unknown job state.')
            where.append('state=?')
            args.append(state)
        if kind:
            if kind not in JOB_KINDS:
                raise AdminError(400, 'Unknown job type.')
            where.append('kind=?')
            args.append(kind)
        worker = (self.arg(query, 'worker') or '').strip().lower()
        if worker:
            where.append("instr(lower(COALESCE(worker, '')), ?) > 0")
            args.append(worker)
        team = (self.arg(query, 'team') or '').strip()
        if team:
            ids = [t['id'] for t in self.store.q('SELECT id, name FROM teams')
                   if team.lower() in t['name'].lower() or t['id'] == team]
            cond = (f"EXISTS (SELECT 1 FROM json_each({json_list('jobs.participants')}) p "
                    "WHERE instr(lower(COALESCE(json_extract(p.value, '$.team'), '')), ?) > 0)")
            args.append(team.lower())
            if ids:
                cond += (f" OR EXISTS (SELECT 1 FROM json_each({json_list('jobs.team_ids')}) t "
                         f"WHERE t.value IN ({', '.join('?' * len(ids))}))")
                args += ids
            where.append(f'({cond})')
        offset = number(self.arg(query, 'offset') or '0')
        if offset is None:
            raise AdminError(400, 'Invalid offset.')
        clause = ('WHERE ' + ' AND '.join(where)) if where else ''
        total = self.store.one(f'SELECT COUNT(*) AS n FROM jobs {clause}', args)['n']
        col, direction = JOB_SORTS[sort], order.upper()
        rows = self.store.q(f'SELECT * FROM jobs {clause} ORDER BY ({col}) IS NULL, {col} {direction}, '
                            f'queued_at {direction}, id {direction} LIMIT ? OFFSET ?', (*args, PAGE, offset))
        items = [{'id': j['id'], 'kind': j['kind'], 'state': j['state'], 'stage': j['stage'],
                  'participants': loads(j['participants'], []), 'workerId': j['worker'],
                  'queuedAt': j['queued_at'], 'startedAt': j['started_at'], 'finishedAt': j['finished_at'],
                  'attempts': j['attempts'], 'leaseExpiresAt': j['lease_expires_at']} for j in rows]
        return 200, {'items': items, 'total': total,
                     'nextCursor': offset + PAGE if offset + PAGE < total else None}, []

    def job_logs(self, job_id, query):
        """GET jobs/{id}/logs: the job summary and the logs of each attempt (newest first, 14 days)."""
        job = self.store.one('SELECT * FROM jobs WHERE id=?', (job_id,))
        if job is None:
            raise AdminError(404, 'Unknown job.')
        now = time.time()
        attempts = []
        items = loads(job['attempt_logs'], [])
        for i, item in enumerate(items, 1):
            if isinstance(item, dict):
                attempt = item.get('attempt')
                worker = item.get('workerId') or item.get('worker') or job['worker'] or ''
                at = to_ts(item.get('receivedAt', item.get('at', item.get('finishedAt'))))
                logs = item.get('logs', item.get('output', ''))
            else:
                attempt, worker, at, logs = None, job['worker'] or '', None, item
            if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
                attempt = i
            if at is None:
                at = (job['finished_at'] if i == len(items) else None) or job['started_at'] or job['queued_at']
            expires = (to_ts(item.get('expiresAt')) if isinstance(item, dict) else None) or at + LOG_DAYS * 86400
            if expires < now:
                continue
            attempts.append({'attempt': attempt, 'workerId': str(worker), 'receivedAt': now_iso(at),
                             'expiresAt': now_iso(expires), 'logs': tail(logs)})
        attempts.reverse()
        return 200, {'id': job['id'], 'kind': job['kind'], 'state': job['state'],
                     'logs': tail(job['logs'] or self.job_summary(job)),
                     'diagnostics': {'status': 'available' if attempts else 'unavailable', 'retentionDays': LOG_DAYS,
                                     'attempts': attempts}}, []

    def job_summary(self, job):
        """A summary for jobs whose own summary is empty: the build log, or the game result."""
        if job['kind'] == 'build' and job['submission']:
            s = self.store.submission(job['submission'])
            if s is not None:
                return '\n'.join(x for x in (s['status_message'], s['logs']) if x)
        if job['kind'] == 'match' and job['game']:
            g = self.store.one('SELECT * FROM games WHERE id=?', (job['game'],))
            if g is not None and g['result']:
                names = self.team_names()
                white = g['white_name'] or names.get(g['white'], g['white'])
                black = g['black_name'] or names.get(g['black'], g['black'])
                return f'{white} vs. {black}: {g["result"]}, {g["raw_reason"] or g["reason"]}; {g["plies"]} plies'
        return ''

    # --- request log --------------------------------------------------------------------------------------
    def requests(self, query):
        """GET requests?filter&<field>&cursor: the request log, newest first, 50 per page."""
        kind = self.arg(query, 'filter') or 'all'
        if kind not in REQUEST_FILTERS:
            raise AdminError(400, 'Unknown filter.')
        where = {'all': [], 'errors': ['status >= 400'], 'auth': ['(status IN (401, 403) OR auth_rejected=1)'],
                 'server': ['status >= 500']}[kind]
        args = []
        for field in SEARCH_FIELDS:
            value = (self.arg(query, field) or '').strip()
            if not value:
                continue
            if field == 'q':
                if len(value) < 3:
                    raise AdminError(400, 'Enter at least 3 characters for text search, or choose an exact field.')
                text = value.lower()[:128]
                where.append("(instr(lower(id || ' ' || method || ' ' || route || ' ' || path || ' ' || "
                             "COALESCE(ip, '') || ' ' || COALESCE(browser, '') || ' ' || COALESCE(team, '') || ' ' || "
                             "status), ?) > 0 OR team IN (SELECT id FROM teams WHERE instr(lower(name), ?) > 0) OR "
                             f"EXISTS (SELECT 1 FROM json_each({json_list('requests.query')}) j "
                             "WHERE instr(lower(COALESCE(json_extract(j.value, '$.value'), '')), ?) > 0) OR "
                             f"EXISTS (SELECT 1 FROM json_each({json_list('requests.path_params')}) j "
                             "WHERE instr(lower(COALESCE(json_extract(j.value, '$.value'), '')), ?) > 0))")
                args += [text] * 4
            elif field in ('ip', 'route'):
                where.append(f'{field}=?')
                args.append(value)
            elif field == 'browser':
                where.append('browser=?')
                args.append(value.lower())
            elif field == 'method':
                where.append('method=?')
                args.append(value.upper())
            elif field == 'reference':
                where.append('id=?')
                args.append(value.lower())
            else:
                ids = [t['id'] for t in self.store.q('SELECT id, name FROM teams') if value in (t['name'], t['id'])]
                ids = ids or [value]
                marks = ', '.join('?' * len(ids))
                if field == 'team':
                    where.append(f'team IN ({marks})')
                    args += ids
                else:
                    where.append(f"(ip IN (SELECT key FROM identities WHERE kind='ip' AND team IN ({marks})) OR "
                                 f"browser IN (SELECT key FROM identities WHERE kind='browser' AND team IN ({marks})))")
                    args += ids + ids
        cursor = self.arg(query, 'cursor')
        if cursor:
            if not number(cursor):
                raise AdminError(400, 'Invalid cursor.')
            where.append('rowid < ?')
            args.append(number(cursor))
        clause = ('WHERE ' + ' AND '.join(where)) if where else ''
        rows = self.store.q(f'SELECT rowid AS rid, * FROM requests {clause} ORDER BY rowid DESC LIMIT ?',
                            (*args, PAGE + 1))
        names = self.team_names()
        page = rows[:PAGE]
        history = self.identity_history({r['ip'] for r in page if r['ip']},
                                        {r['browser'] for r in page if r['browser']}, names)
        return 200, {'items': [self.request_json(r, names) for r in page],
                     'nextCursor': page[-1]['rid'] if len(rows) > PAGE else None,
                     'retainedRequests': self.store.one('SELECT COUNT(*) AS n FROM requests')['n'],
                     'retentionDays': REQUEST_DAYS, 'requestHistoryAvailable': True,
                     'identityHistoryAvailable': True, 'ipTeams': history['ipTeams'],
                     'browserTeams': history['browserTeams']}, []

    @staticmethod
    def request_json(r, names):
        body = loads(r['body'], {})
        return {'requestId': r['id'], 'at': r['at'], 'method': r['method'], 'route': r['route'], 'path': r['path'],
                'status': r['status'], 'durationMs': round(r['duration_ms'] or 0, 1), 'clientIp': r['ip'],
                'ipSource': r['ip_source'] or 'peer', 'browserId': r['browser'],
                'authenticatedTeam': {'id': r['team'], 'name': names.get(r['team'], r['team'])} if r['team'] else None,
                'queryTruncated': bool(r['query_truncated']), 'pathParameters': loads(r['path_params'], []),
                'query': loads(r['query'], []),
                'body': {'fields': body.get('fields') if isinstance(body.get('fields'), list) else [],
                         'note': body.get('note') if isinstance(body.get('note'), str) else ''}}

    def latency(self, query):
        """GET requests/latency?window=5m|15m|1h: timing histograms per route since the API started."""
        window = self.arg(query, 'window') or '15m'
        if window not in WINDOWS:
            raise AdminError(400, 'window must be 5m, 15m or 1h.')
        seconds = WINDOWS[window]
        now, start = time.time(), self.started_at()
        rows = self.store.q('SELECT method, route, status, duration_ms, handler_ms, logging_ms, db_wait_ms, busy, '
                            'rate_limited FROM requests WHERE at >= ? AND at <= ?', (max(now - seconds, start), now))
        groups = defaultdict(list)
        for r in rows:
            groups[(r['method'], r['route'])].append(r)
        routes = [{'method': m, 'route': route, **self.route_stats(rs)}
                  for (m, route), rs in sorted(groups.items())][:1024]
        return 200, {'windowSeconds': seconds, 'collectedSince': now_iso(start), 'from': now_iso(now - seconds),
                     'to': now_iso(now), 'resolutionSeconds': 1, 'percentileRelativeError': 0.01,
                     'percentileResolutionMs': 0.1, 'bucketsUpperMs': BUCKETS_MS, 'overall': self.route_stats(rows),
                     'routes': routes}, []

    @classmethod
    def route_stats(cls, rows):
        """Admitted requests (not busy, not rate limited) are timed; rejections are only counted."""
        handled = [r for r in rows if not r['busy'] and not r['rate_limited']]
        return {'handled': len(handled), 'successes': sum(1 for r in handled if r['status'] < 400),
                'clientErrors': sum(1 for r in handled if 400 <= r['status'] < 500),
                'serverErrors': sum(1 for r in handled if r['status'] >= 500),
                'rateLimited': sum(1 for r in rows if r['rate_limited']), 'busy': sum(1 for r in rows if r['busy']),
                'total': cls.timing([r['duration_ms'] for r in handled]),
                'handler': cls.timing([r['handler_ms'] for r in handled]),
                'logging': cls.timing([r['logging_ms'] for r in handled]),
                'databaseWait': cls.timing([r['db_wait_ms'] for r in handled])}

    @staticmethod
    def timing(values):
        values = sorted(v if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else 0.0 for v in values)
        histogram = [0] * len(BUCKETS_MS)
        for v in values:
            histogram[next((i for i, top in enumerate(BUCKETS_MS) if top is None or v <= top))] += 1
        if not values:
            return {'count': 0, 'histogram': histogram, 'meanMs': None, 'p50Ms': None, 'p95Ms': None, 'p99Ms': None,
                    'maxMs': None}
        return {'count': len(values), 'histogram': histogram, 'meanMs': round(sum(values) / len(values), 3),
                'p50Ms': round(percentile(values, 50), 3), 'p95Ms': round(percentile(values, 95), 3),
                'p99Ms': round(percentile(values, 99), 3), 'maxMs': round(values[-1], 3)}
