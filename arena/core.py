"""Home arena: storage (SQLite), Elo ratings and small helpers shared by the league, the server and the
staff dashboard API.

Everything lives under arena/data/ (not tracked by git): the database, game replays, bot builds, uploaded
archives, the runtime and the local tokens. Times: teams/submissions/games keep RFC 3339 strings in the course
arena's format (nanoseconds, +00:00); jobs, requests, identities and security concerns keep Unix seconds (float).
"""
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import string
import threading
import time
import uuid

ARENA = os.path.dirname(os.path.abspath(__file__))
MUSEUM = os.path.dirname(ARENA)
DATA = os.path.abspath(os.environ.get('FOW_ARENA_DATA', os.path.join(ARENA, 'data')))
DB_PATH = os.path.join(DATA, 'arena.db')
GAMES_DIR = os.path.join(DATA, 'games')
BOTS_DIR = os.path.join(DATA, 'bots')
UPLOADS_DIR = os.path.join(DATA, 'uploads')
RUNTIME_DIR = os.path.abspath(os.environ.get('FOW_ARENA_RUNTIME', os.path.join(DATA, 'runtime')))

START_RATING = 1500.0
K = 8.0                      # every rated game moves a team's rating by at most K points
BASELINE_RATING = 1000.0     # the course baseline keeps this rating
HISTORY_LEN = 200            # leaderboard "history": the last ratings of each team
PROVISIONAL_GAMES = 20
MAX_TEAMS = 128              # the course arena's store limit

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, staff INTEGER NOT NULL DEFAULT 0,
    external INTEGER NOT NULL DEFAULT 0, fixed_rating REAL, rating REAL NOT NULL,
    token_sha256 TEXT, created_at TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS submissions (
    id TEXT PRIMARY KEY, team TEXT NOT NULL REFERENCES teams(id), version INTEGER NOT NULL,
    status TEXT NOT NULL, status_message TEXT NOT NULL DEFAULT '', auto_activate INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL, source_sha256 TEXT, folder TEXT, created_at TEXT NOT NULL,
    activated_at TEXT, logs TEXT NOT NULL DEFAULT '', reports TEXT NOT NULL DEFAULT '[]',
    warnings TEXT NOT NULL DEFAULT '[]', UNIQUE(team, version));
CREATE TABLE IF NOT EXISTS games (
    id TEXT PRIMARY KEY, seq INTEGER NOT NULL, white TEXT NOT NULL, black TEXT NOT NULL,
    white_sub TEXT NOT NULL, black_sub TEXT NOT NULL, result TEXT, reason TEXT, plies INTEGER,
    created_at TEXT, created_ms INTEGER, state TEXT NOT NULL, failed_side TEXT,
    white_before REAL, black_before REAL, white_after REAL, black_after REAL, base REAL, increment REAL);
CREATE INDEX IF NOT EXISTS games_state ON games(state, seq);
CREATE INDEX IF NOT EXISTS games_white ON games(white, seq);
CREATE INDEX IF NOT EXISTS games_black ON games(black, seq);
CREATE TABLE IF NOT EXISTS points (team TEXT NOT NULL, at INTEGER NOT NULL, rating REAL NOT NULL, seq INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS points_team ON points(team, seq);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL, stage TEXT,
    participants TEXT NOT NULL DEFAULT '[]', team_ids TEXT NOT NULL DEFAULT '[]',
    submission TEXT, game TEXT, worker TEXT, attempts INTEGER NOT NULL DEFAULT 0,
    queued_at REAL NOT NULL, started_at REAL, stage_started_at REAL, finished_at REAL, lease_expires_at REAL,
    logs TEXT NOT NULL DEFAULT '', attempt_logs TEXT NOT NULL DEFAULT '[]', failed INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, queued_at);
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY, at REAL NOT NULL, method TEXT NOT NULL, route TEXT NOT NULL, path TEXT NOT NULL,
    status INTEGER NOT NULL, duration_ms REAL NOT NULL, handler_ms REAL NOT NULL, logging_ms REAL NOT NULL DEFAULT 0,
    db_wait_ms REAL NOT NULL DEFAULT 0, ip TEXT, ip_source TEXT NOT NULL DEFAULT 'peer', browser TEXT,
    team TEXT, kind TEXT NOT NULL, path_params TEXT NOT NULL DEFAULT '[]', query TEXT NOT NULL DEFAULT '[]',
    query_truncated INTEGER NOT NULL DEFAULT 0, body TEXT NOT NULL DEFAULT '{"fields":[],"note":""}',
    rate_limited INTEGER NOT NULL DEFAULT 0, busy INTEGER NOT NULL DEFAULT 0, auth_rejected INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS requests_at ON requests(at);
CREATE TABLE IF NOT EXISTS identities (
    kind TEXT NOT NULL, key TEXT NOT NULL, team TEXT NOT NULL, first_seen REAL NOT NULL, last_seen REAL NOT NULL,
    last_ip TEXT, PRIMARY KEY(kind, key, team));
CREATE TABLE IF NOT EXISTS security (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, severity TEXT NOT NULL, count INTEGER NOT NULL,
    count_lower_bound INTEGER NOT NULL DEFAULT 0, teams TEXT NOT NULL DEFAULT '[]', scope TEXT NOT NULL,
    detail TEXT NOT NULL, first_at REAL NOT NULL, last_at REAL NOT NULL, acknowledged_at REAL,
    job_ids TEXT NOT NULL DEFAULT '[]', uploads TEXT NOT NULL DEFAULT '[]', origins TEXT NOT NULL DEFAULT '[]',
    origins_truncated INTEGER NOT NULL DEFAULT 0, correlation TEXT);
CREATE TABLE IF NOT EXISTS samples (kind TEXT NOT NULL, key TEXT NOT NULL, at REAL NOT NULL, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS samples_kind ON samples(kind, key, at);
"""

# columns added after the first published version (older databases are upgraded in place)
MIGRATIONS = {
    'teams': [('token', 'TEXT'), ('members', "TEXT NOT NULL DEFAULT '[]'"), ('hidden', 'INTEGER NOT NULL DEFAULT 0')],
    'submissions': [('reviewed_at', 'TEXT'), ('source_bytes', 'INTEGER'), ('expanded_bytes', 'INTEGER'),
                    ('artifact_bytes', 'INTEGER'), ('artifact_sha256', 'TEXT'), ('source_root', "TEXT NOT NULL DEFAULT ''"),
                    ('job_id', 'TEXT'), ('uploaded_from', 'TEXT')],
    'games': [('started_at', 'TEXT'), ('done_seq', 'INTEGER'), ('white_name', 'TEXT'), ('black_name', 'TEXT'),
              ('raw_reason', 'TEXT'), ('retries', 'INTEGER NOT NULL DEFAULT 0'), ('job_id', 'TEXT')],
}

_lock = threading.RLock()
_wait = threading.local()          # time this thread spent waiting for the store (the dashboard's "Database wait")


class _Timed:
    """`with _timed:` takes the store lock and adds the wait to this thread's total."""

    def __enter__(self):
        started = time.perf_counter()
        _lock.acquire()
        _wait.ms = getattr(_wait, 'ms', 0.0) + (time.perf_counter() - started) * 1000

    def __exit__(self, exc_type, exc, tb):
        _lock.release()


_timed = _Timed()


def db_wait_ms(reset=False):
    """Milliseconds this thread has waited for the store since the last reset."""
    value = getattr(_wait, 'ms', 0.0)
    if reset:
        _wait.ms = 0.0
    return value


def now_iso(ts=None, ns=None):
    """RFC 3339 in the course arena's format: nanoseconds and +00:00 (from Unix seconds or nanoseconds)."""
    if ns is None:
        ns = time.time_ns() if ts is None else int(ts * 1e9)
    sec, frac = divmod(ns, 10 ** 9)
    return dt.datetime.fromtimestamp(sec, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + f'.{frac:09d}+00:00'


def iso_to_ts(text):
    """Unix seconds of an RFC 3339 string (also the older '...Z' format), or None."""
    if not text:
        return None
    t = text.replace('Z', '+00:00')
    head, _, rest = t.partition('.')
    if rest:
        frac, sign, tz = '', '', ''
        for i, ch in enumerate(rest):
            if ch in '+-':
                frac, tz = rest[:i], rest[i:]
                break
        else:
            frac = rest
        t = f'{head}.{frac[:6]}{tz}'
    try:
        return dt.datetime.fromisoformat(t).timestamp()
    except ValueError:
        return None


def now_ms():
    return int(time.time() * 1000)


def new_team_id():
    return uuid.uuid4().hex


def new_game_id():
    alphabet = string.ascii_lowercase + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(8))


def new_token():
    return secrets.token_urlsafe(24)          # 32 printable characters, as the dashboard requires


def new_request_id():
    return secrets.token_hex(16)


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected(r_a, r_b):
    """Expected score of a player rated r_a against one rated r_b."""
    return 1.0 / (1.0 + math.pow(10.0, (r_b - r_a) / 400.0))


def elo_update(r_white, r_black, score_white, fixed_white=None, fixed_black=None):
    """New ratings after one game (score_white is 1, 0.5 or 0). A fixed rating never moves."""
    e = expected(r_white, r_black)
    new_white = r_white + K * (score_white - e)
    new_black = r_black + K * ((1.0 - score_white) - (1.0 - e))
    return (fixed_white if fixed_white is not None else new_white,
            fixed_black if fixed_black is not None else new_black)


def score_of(result):
    return {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}.get(result)


_PATH_TOKEN = re.compile(r'(?<!\S)\(?(?:/[^\s]*|(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?[^\s]*)')


OMITTED = '[path or address omitted]'


def _host_folders():
    """This computer's folders that bot output may show: the museum (and arena data and runtime), the home folder and
    the user's runtime folder (workspaces), longest first."""
    folders = {MUSEUM, DATA, RUNTIME_DIR, os.path.expanduser('~'),
               os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}'}
    folders |= {os.path.realpath(f) for f in folders if f}
    return sorted((f.rstrip('/') for f in folders if f and len(f.rstrip('/')) > 1), key=len, reverse=True)


def redact_paths(text):
    """Bot output as the course arena shows it: every token that starts with an absolute path (also inside an
    opening parenthesis) or an IPv4 address becomes "[path or address omitted]"; trailing newlines are removed.
    "PIMC=1/1" and similar tokens stay. Paths inside this computer's own folders are removed whole first, also
    when they contain spaces or follow a quote (as in Python tracebacks)."""
    text = text or ''
    for folder in _host_folders():
        if folder in text:
            text = re.sub(re.escape(folder) + r"(?:/[^\s\"']*)?", OMITTED, text)
    return _PATH_TOKEN.sub(OMITTED, text).rstrip('\n')


def printable(text, limit):
    """The dashboard's rule for names, notes and members: 1..limit characters, no control characters."""
    return (isinstance(text, str) and text.strip() != '' and len(text) <= limit and
            all(ord(c) >= 32 and (ord(c) < 127 or ord(c) > 159) for c in text))


class Store:
    """A small thread-safe wrapper around one SQLite connection."""

    def __init__(self, path=DB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')     # with WAL still crash-safe; a commit needs no fsync
        with _timed:
            self.db.executescript(SCHEMA)
            for table, columns in MIGRATIONS.items():
                have = {r['name'] for r in self.db.execute(f'PRAGMA table_info({table})').fetchall()}
                for col, kind in columns:
                    if col not in have:
                        self.db.execute(f'ALTER TABLE {table} ADD COLUMN {col} {kind}')
            self.db.execute('CREATE INDEX IF NOT EXISTS games_done ON games(state, done_seq)')
            # databases from before done_seq: number every completed game in completion order (one transaction)
            if self.db.execute("SELECT 1 FROM games WHERE state='done' AND done_seq IS NULL LIMIT 1").fetchone():
                self.db.execute('BEGIN')
                done = self.db.execute("SELECT id FROM games WHERE state='done' ORDER BY created_ms, seq").fetchall()
                for n, row in enumerate(done, 1):
                    self.db.execute('UPDATE games SET done_seq=? WHERE id=?', (n, row['id']))
                self.db.execute('COMMIT')
            # the completion counter never falls behind the numbers already given
            top = self.db.execute("SELECT COALESCE(MAX(done_seq), 0) FROM games").fetchone()[0]
            row = self.db.execute("SELECT value FROM meta WHERE key='done_seq'").fetchone()
            if row is None or json.loads(row[0]) < top:
                self.db.execute('INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET '
                                'value=excluded.value', ('done_seq', json.dumps(top)))
            # every team needs a token; a team from an older database keeps its token (only its hash was stored)
            # until the staff dashboard shows it, which then gives the team a new one
            for row in self.db.execute('SELECT id FROM teams WHERE token IS NULL AND token_sha256 IS NULL').fetchall():
                token = new_token()
                self.db.execute('UPDATE teams SET token=?, token_sha256=? WHERE id=?',
                                (token, sha256_text(token), row['id']))

    def q(self, sql, args=()):
        with _timed:
            return self.db.execute(sql, args).fetchall()

    def one(self, sql, args=()):
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def run(self, sql, args=()):
        with _timed:
            return self.db.execute(sql, args)

    def tx(self):
        return _Tx(self.db)

    # --- meta -------------------------------------------------------------------------------------------
    def meta(self, key, default=None):
        row = self.one('SELECT value FROM meta WHERE key=?', (key,))
        return json.loads(row['value']) if row else default

    def set_meta(self, key, value):
        self.run('INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (key, json.dumps(value)))

    def next_seq(self, name='seq'):
        with _timed:
            seq = self.meta(name, 0) + 1
            self.set_meta(name, seq)
            return seq

    # --- administrator token ----------------------------------------------------------------------------
    def set_admin_token(self):
        token = secrets.token_urlsafe(32)
        self.set_meta('admin_token_sha256', sha256_text(token))
        return token

    def is_admin_token(self, token):
        want = self.meta('admin_token_sha256')
        return bool(token and want and secrets.compare_digest(sha256_text(token), want))

    # --- teams and submissions ------------------------------------------------------------------------
    def team(self, team_id):
        return self.one('SELECT * FROM teams WHERE id=?', (team_id,))

    def team_by_name(self, name):
        return self.one('SELECT * FROM teams WHERE name=?', (name,))

    def team_by_token(self, token):
        if not token:
            return None
        return self.one('SELECT * FROM teams WHERE token_sha256=?', (sha256_text(token),))

    def add_team(self, name, staff=False, external=False, fixed_rating=None, team_id=None, notes=(), members=(),
                 hidden=False):
        team_id = team_id or new_team_id()
        rating = fixed_rating if fixed_rating is not None else START_RATING
        token = new_token()
        self.run('INSERT INTO teams(id, name, staff, external, fixed_rating, rating, created_at, notes, members, '
                 'hidden, token, token_sha256) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                 (team_id, name, int(staff), int(external), fixed_rating, rating, now_iso(),
                  json.dumps(list(notes)), json.dumps(list(members)), int(hidden), token, sha256_text(token)))
        return team_id

    def set_token(self, team_id):
        token = new_token()
        self.run('UPDATE teams SET token=?, token_sha256=? WHERE id=?', (token, sha256_text(token), team_id))
        return token

    def submissions(self, team_id):
        return self.q('SELECT * FROM submissions WHERE team=? ORDER BY version DESC', (team_id,))

    def submission(self, sub_id):
        return self.one('SELECT * FROM submissions WHERE id=?', (sub_id,))

    def active_submission(self, team_id):
        return self.one("SELECT * FROM submissions WHERE team=? AND status='active'", (team_id,))

    def add_submission(self, team_id, source, folder=None, source_sha256=None, auto_activate=True, status='queued'):
        with _timed:
            row = self.one('SELECT COALESCE(MAX(version), 0) AS v FROM submissions WHERE team=?', (team_id,))
            version = row['v'] + 1
            sub_id = f'{team_id}-v{version}'
            self.run('INSERT INTO submissions(id, team, version, status, auto_activate, source, source_sha256, folder, '
                     'created_at) VALUES(?,?,?,?,?,?,?,?,?)',
                     (sub_id, team_id, version, status, int(auto_activate), source, source_sha256, folder, now_iso()))
            return sub_id, version

    def set_submission(self, sub_id, **fields):
        if not fields:
            return
        cols = ', '.join(f'{k}=?' for k in fields)
        self.run(f'UPDATE submissions SET {cols} WHERE id=?', (*fields.values(), sub_id))

    def activate(self, sub_id):
        """Make sub_id its team's active version. The previously active version becomes 'validated' again
        ("Available to play again. Assigned games will finish."); pending automatic activations of the team's
        other uploads are cancelled, as in the course arena. autoActivate means "activate when validated": the
        course arena shows it as false once a version has activated, so activation clears it."""
        with self.tx():
            sub = self.submission(sub_id)
            if sub is None or sub['status'] not in ('validated', 'active'):
                return False
            self.run("UPDATE submissions SET auto_activate=0 WHERE team=? AND status IN ('queued', 'building', "
                     "'validated') AND id!=?", (sub['team'], sub_id))
            if sub['status'] == 'active':
                return True
            now = now_iso()
            self.run("UPDATE submissions SET status='validated', status_message=? WHERE team=? AND status='active'",
                     ('Available to play again. Assigned games will finish.', sub['team']))
            self.run("UPDATE submissions SET auto_activate=0 WHERE team=? AND status IN ('queued', 'building', "
                     "'validated') AND id!=?", (sub['team'], sub_id))
            self.run("UPDATE submissions SET status='active', status_message=?, activated_at=?, reviewed_at=?, "
                     "auto_activate=0 WHERE id=?", ('Playing in the arena.', now, now, sub_id))
            return True

    def activate_if_pending(self, sub_id):
        """Activate a version that has just validated if its upload asked for it (and no other activation has
        cancelled that since); otherwise only clear the flag. One step, so a manual choice made meanwhile wins."""
        with _timed:
            sub = self.submission(sub_id)
            if sub is None or sub['status'] != 'validated':
                return False
            if sub['auto_activate']:
                return self.activate(sub_id)
            return False

    # --- results ----------------------------------------------------------------------------------------
    def record_result(self, game_id, result, reason, plies, failed_side=None, raw_reason=None):
        """Store a finished game and update both ratings (rated games only). One transaction: a crash never leaves
        half an update, and a game that is already recorded is not recorded again (returns False)."""
        with self.tx():
            game = self.one('SELECT * FROM games WHERE id=?', (game_id,))
            if game is None or game['state'] in ('done', 'void'):
                return False
            white, black = self.team(game['white']), self.team(game['black'])
            score = score_of(result)
            ns = time.time_ns()
            created_ms = ns // 1_000_000
            fields = dict(result=result, reason=reason, plies=plies, failed_side=failed_side,
                          raw_reason=raw_reason if raw_reason is not None else reason,
                          created_at=now_iso(ns=ns), created_ms=created_ms,
                          state='done' if score is not None else 'void',
                          white_before=white['rating'], black_before=black['rating'])
            if score is not None:
                new_w, new_b = elo_update(white['rating'], black['rating'], score,
                                          white['fixed_rating'], black['fixed_rating'])
                seq = self.next_seq('done_seq')        # consecutive completion numbers, like the course arena
                fields.update(white_after=new_w, black_after=new_b, done_seq=seq)
                self.run('UPDATE teams SET rating=? WHERE id=?', (new_w, white['id']))
                self.run('UPDATE teams SET rating=? WHERE id=?', (new_b, black['id']))
                point = self.next_seq()
                self.run('INSERT INTO points(team, at, rating, seq) VALUES(?,?,?,?)', (white['id'], created_ms, new_w, point))
                self.run('INSERT INTO points(team, at, rating, seq) VALUES(?,?,?,?)', (black['id'], created_ms, new_b, point))
            cols = ', '.join(f'{k}=?' for k in fields)
            self.run(f'UPDATE games SET {cols} WHERE id=?', (*fields.values(), game_id))
            return True

    # --- jobs (the staff dashboard's view of builds and games) -----------------------------------------
    def add_job(self, job_id, kind, participants, team_ids, submission=None, game=None, state='queued'):
        self.run('INSERT OR REPLACE INTO jobs(id, kind, state, participants, team_ids, submission, game, queued_at) '
                 'VALUES(?,?,?,?,?,?,?,?)', (job_id, kind, state, json.dumps(participants), json.dumps(team_ids),
                                            submission, game, time.time()))

    def set_job(self, job_id, **fields):
        if not fields:
            return
        cols = ', '.join(f'{k}=?' for k in fields)
        self.run(f'UPDATE jobs SET {cols} WHERE id=?', (*fields.values(), job_id))

    def start_job(self, job_id, worker, stage, lease_seconds):
        now = time.time()
        with _timed:
            job = self.one('SELECT attempts FROM jobs WHERE id=?', (job_id,))
            attempts = (job['attempts'] if job else 0) + 1
            self.set_job(job_id, state='leased', stage=stage, worker=worker, attempts=attempts, started_at=now,
                         stage_started_at=now, lease_expires_at=now + lease_seconds)
        return attempts

    def finish_job(self, job_id, state, logs='', attempt_logs=None):
        fields = dict(state=state, stage=None, finished_at=time.time(), lease_expires_at=None,
                      failed=int(state == 'failed'))
        if logs:
            fields['logs'] = logs
        if attempt_logs is not None:
            job = self.one('SELECT attempt_logs FROM jobs WHERE id=?', (job_id,))
            items = json.loads(job['attempt_logs']) if job else []
            items.append(attempt_logs)
            fields['attempt_logs'] = json.dumps(items)
        self.set_job(job_id, **fields)

    # --- samples (worker CPU/memory, disk usage) ----------------------------------------------------------
    def add_sample(self, kind, key, value, at=None, keep_seconds=48 * 3600):
        at = time.time() if at is None else at
        self.run('INSERT INTO samples(kind, key, at, value) VALUES(?,?,?,?)', (kind, key, at, json.dumps(value)))
        self.run('DELETE FROM samples WHERE kind=? AND at<?', (kind, at - keep_seconds))


class _Tx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        _timed.__enter__()
        self.db.execute('BEGIN')
        return self.db

    def __exit__(self, exc_type, exc, tb):
        try:
            self.db.execute('COMMIT' if exc_type is None else 'ROLLBACK')
        finally:
            _lock.release()


def read_json(path, default=None):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    os.replace(tmp, path)
