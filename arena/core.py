"""Home arena: storage (SQLite), Elo ratings and small helpers shared by the league and the server.

Everything lives under arena/data/ (not tracked by git): the database, game replays, bot builds,
uploaded archives and the local team tokens.
"""
import datetime as dt
import hashlib
import json
import math
import os
import secrets
import sqlite3
import string
import threading
import time
import uuid

ARENA = os.path.dirname(os.path.abspath(__file__))
MUSEUM = os.path.dirname(ARENA)
DATA = os.environ.get('FOW_ARENA_DATA', os.path.join(ARENA, 'data'))
DB_PATH = os.path.join(DATA, 'arena.db')
GAMES_DIR = os.path.join(DATA, 'games')
BOTS_DIR = os.path.join(DATA, 'bots')
UPLOADS_DIR = os.path.join(DATA, 'uploads')

START_RATING = 1500.0
K = 8.0                      # every rated game moves a team's rating by at most K points
BASELINE_RATING = 1000.0     # the course baseline keeps this rating
HISTORY_LEN = 200            # leaderboard "history": the last ratings of each team
PROVISIONAL_GAMES = 20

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
"""

_lock = threading.RLock()


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat().replace('+00:00', 'Z')


def now_ms():
    return int(time.time() * 1000)


def new_team_id():
    return uuid.uuid4().hex


def new_game_id():
    alphabet = string.ascii_lowercase + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(8))


def new_token():
    return secrets.token_urlsafe(24)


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


class Store:
    """A small thread-safe wrapper around one SQLite connection."""

    def __init__(self, path=DB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        with _lock:
            self.db.executescript(SCHEMA)
            have = {r['name'] for r in self.db.execute('PRAGMA table_info(games)').fetchall()}
            for col, kind in (('started_at', 'TEXT'), ('done_seq', 'INTEGER')):
                if col not in have:
                    self.db.execute(f'ALTER TABLE games ADD COLUMN {col} {kind}')
            self.db.execute('CREATE INDEX IF NOT EXISTS games_done ON games(state, done_seq)')

    def q(self, sql, args=()):
        with _lock:
            return self.db.execute(sql, args).fetchall()

    def one(self, sql, args=()):
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def run(self, sql, args=()):
        with _lock:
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

    def next_seq(self):
        with _lock:
            seq = self.meta('seq', 0) + 1
            self.set_meta('seq', seq)
            return seq

    # --- teams and submissions ------------------------------------------------------------------------
    def team(self, team_id):
        return self.one('SELECT * FROM teams WHERE id=?', (team_id,))

    def team_by_name(self, name):
        return self.one('SELECT * FROM teams WHERE name=?', (name,))

    def team_by_token(self, token):
        if not token:
            return None
        return self.one('SELECT * FROM teams WHERE token_sha256=?', (sha256_text(token),))

    def add_team(self, name, staff=False, external=False, fixed_rating=None, team_id=None, notes=()):
        team_id = team_id or new_team_id()
        rating = fixed_rating if fixed_rating is not None else START_RATING
        self.run('INSERT INTO teams(id, name, staff, external, fixed_rating, rating, created_at, notes) '
                 'VALUES(?,?,?,?,?,?,?,?)',
                 (team_id, name, int(staff), int(external), fixed_rating, rating, now_iso(), json.dumps(list(notes))))
        return team_id

    def set_token(self, team_id):
        token = new_token()
        self.run('UPDATE teams SET token_sha256=? WHERE id=?', (sha256_text(token), team_id))
        return token

    def submissions(self, team_id):
        return self.q('SELECT * FROM submissions WHERE team=? ORDER BY version DESC', (team_id,))

    def active_submission(self, team_id):
        return self.one("SELECT * FROM submissions WHERE team=? AND status='active'", (team_id,))

    def add_submission(self, team_id, source, folder=None, source_sha256=None, auto_activate=True, status='queued'):
        with _lock:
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
        """Make sub_id its team's active version; the previous active one goes back to 'validated'."""
        with _lock:
            sub = self.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
            if sub is None or sub['status'] not in ('validated', 'active'):
                return False
            self.run("UPDATE submissions SET status='validated' WHERE team=? AND status='active'", (sub['team'],))
            self.run("UPDATE submissions SET status='active', activated_at=? WHERE id=?", (now_iso(), sub_id))
            return True

    # --- results ----------------------------------------------------------------------------------------
    def record_result(self, game_id, result, reason, plies, failed_side=None):
        """Store a finished game and update both ratings (rated games only)."""
        with _lock:
            game = self.one('SELECT * FROM games WHERE id=?', (game_id,))
            white, black = self.team(game['white']), self.team(game['black'])
            score = score_of(result)
            created_ms = now_ms()
            fields = dict(result=result, reason=reason, plies=plies, failed_side=failed_side,
                          created_at=now_iso(), created_ms=created_ms, state='done' if score is not None else 'void',
                          white_before=white['rating'], black_before=black['rating'])
            if score is not None:
                new_w, new_b = elo_update(white['rating'], black['rating'], score,
                                          white['fixed_rating'], black['fixed_rating'])
                seq = self.next_seq()  # completion order: the games list pages and sorts by it
                fields.update(white_after=new_w, black_after=new_b, done_seq=seq)
                self.run('UPDATE teams SET rating=? WHERE id=?', (new_w, white['id']))
                self.run('UPDATE teams SET rating=? WHERE id=?', (new_b, black['id']))
                self.run('INSERT INTO points(team, at, rating, seq) VALUES(?,?,?,?)', (white['id'], created_ms, new_w, seq))
                self.run('INSERT INTO points(team, at, rating, seq) VALUES(?,?,?,?)', (black['id'], created_ms, new_b, seq))
            cols = ', '.join(f'{k}=?' for k in fields)
            self.run(f'UPDATE games SET {cols} WHERE id=?', (*fields.values(), game_id))


class _Tx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        _lock.acquire()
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
