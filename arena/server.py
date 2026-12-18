"""Home arena web server: the course arena's web app plus the same JSON API, served from one origin.

The web app accepts a plain-HTTP arena only on its own origin and only on localhost, 127.0.0.1 or [::1]; so the
app, /api/... and the /ws live-update socket are all served here, on one port. Binds to 127.0.0.1 by default.

The API follows the course arena (api.html, openapi.json and answers saved from the live server): the same
fields in the same order, the same status codes and error texts (including the plain-text 400s of its query
parser), X-Request-Id on every API response, the same rate limits and the staff dashboard under /api/admin/.
"""
import base64
import gzip
import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core import (ARENA, GAMES_DIR, K, PROVISIONAL_GAMES, RUNTIME_DIR, Store, db_wait_ms, new_request_id, now_ms,
                  read_json, redact_paths, sha256_text)

WEB = os.path.join(ARENA, 'web')
VERSION = '0.1.0'
LIMITS = {'maxEntries': 10000, 'maxExpandedBytes': 512 * 1024 * 1024, 'maxPending': 2, 'maxVersions': 100,
          'maxZipBytes': 128 * 1024 * 1024, 'minIntervalSeconds': 30}
GAME_ID = re.compile(r'^[a-z0-9]{8}$')
TEAM_ID = re.compile(r'^[A-Za-z0-9_-]{1,70}$')
SORTS = ('white', 'black', 'result', 'plies', 'played')
OUTCOMES = ('white', 'black', 'draw', 'decisive', 'team-won', 'team-lost')
CURSOR = re.compile(r'^g1\.(white|black|result|plies|played)\.(asc|desc)\.([1-9][0-9]{0,18})\.([1-9][0-9]{0,18})'
                    r'\.([a-f0-9]{16})$')
MAX_HISTORY_POINTS = 600
PAGE = 50
APP = '/fow/'
APP_ROUTES = {APP, APP + 'index.html', APP + 'admin', APP + 'admin/', APP + 'admin/index.html'}
COURSE_PAGE = os.path.join(ARENA, 'course', 'index.html')
COMPRESSIBLE = {'.html', '.js', '.css', '.svg', '.json', '.txt', '.py'}
GZIP_CACHE = {}
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
        '.ttf': 'font/ttf', '.zip': 'application/zip', '.json': 'application/json', '.txt': 'text/plain; charset=utf-8',
        '.py': 'text/plain; charset=utf-8', '.png': 'image/png', '.ico': 'image/x-icon'}
ALLOWED_ORIGINS = {'https://www.mit.edu'}    # CORS: the course website (as the course arena answers it)
ADMIN_BODY = 64 * 1024                       # the dashboard sends at most 32 KiB
LOGGED_BODY = 64 * 1024                      # larger request bodies are not parsed for the request log
# the query fields each endpoint knows: a repeated one is refused, as the course arena's query parser does
QUERY_FIELDS = {'/api/games': ('sort', 'order', 'limit', 'player', 'white', 'black', 'colors', 'outcome', 'cursor'),
                '/api/leaderboard/matchups': ('current',), '/api/leaderboard/{team}/versions': ('cursor',),
                '/api/submissions/{id}/failures': ('cursor',), '/api/submissions': ('autoActivate',)}
API_HEADERS = [('Cache-Control', 'no-store'), ('X-Content-Type-Options', 'nosniff'),
               ('Vary', 'origin, access-control-request-method, access-control-request-headers'),
               ('Access-Control-Expose-Headers', 'x-request-id,retry-after')]
# title, expected and hint shown for each failure code of the course referee. "exited" is the course arena's
# text (seen in a real report); the others follow its public reasons.
FAILURE_TEXT = {
    'exited': ('Bot stopped responding', 'Keep the process alive until the game ends.',
               'Check for exceptions, missing files, memory exhaustion or an early return. Reproduce locally with '
               'the same submission version and protocol exchange.'),
    'illegal_move': ('Illegal move', 'A legal move in the current position.',
                     'Check castling, en passant and promotions against referee.py.'),
    'malformed_move': ('Malformed move', 'One line such as "move e2e4".', 'Send exactly one move line per turn.'),
    'early_move': ('Move sent too early', 'A move only after the clock line.', 'Wait for the clock line before moving.'),
    'initialization_timeout': ('Initialization timed out', '"ready" within 15 seconds.',
                               'Load models and compile before printing ready, within the limit.'),
    'time_limit': ('Time forfeit', 'A move before the clock runs out.', 'Keep a safety margin on every move.'),
    'memory_limit': ('Memory limit exceeded', 'At most 4 GiB of memory, including the workspace and /tmp.',
                     'Reduce model sizes, caches and worker processes.'),
    'output_limit': ('Too much output', 'Only "ready" and "move ..." lines on stdout.', 'Write debug text to stderr.'),
    'invalid_output': ('Invalid output', 'Only "ready" and "move ..." lines on stdout.', 'Write debug text to stderr.'),
    'input_not_read': ('Input not read', 'The bot reads every line it is sent.', 'Read stdin continuously.'),
    'protocol_failure': ('Protocol failure', 'The course bot protocol.', 'Compare your bot with the starter kit.'),
}
REPORT_KEYS = ('atMs', 'code', 'title', 'side', 'phase', 'ply', 'clockSeconds', 'observation', 'received', 'expected',
               'hint', 'transcript', 'truncated')


class ApiError(Exception):
    """An error answered as JSON {"error": message}."""

    def __init__(self, status, message, headers=()):
        super().__init__(message)
        self.status = status
        self.headers = list(headers)


class TextError(Exception):
    """An error answered as text/plain, like the course arena's query-string parser."""

    def __init__(self, status, text):
        super().__init__(text)
        self.status = status


def compact(payload):
    """JSON as the course arena sends it: compact, UTF-8."""
    return json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def query_error(field, message):
    raise TextError(400, f'Failed to deserialize query string: {field}: {message}')


def enum_param(q, name, allowed, default):
    value = q.get(name)
    if value is None:
        return default
    if value not in allowed:
        expected = (f'expected `{allowed[0]}` or `{allowed[1]}`' if len(allowed) == 2 else
                    'expected one of ' + ', '.join(f'`{a}`' for a in allowed))
        query_error(name, f'unknown variant `{value}`, {expected}')
    return value


def uint_param(q, name, default, bits=32):
    value = q.get(name)
    if value is None:
        return default
    if value == '':
        query_error(name, 'cannot parse integer from empty string')
    if not re.fullmatch(r'\+?[0-9]+', value):
        query_error(name, 'invalid digit found in string')
    digits = value.lstrip('+').lstrip('0') or '0'
    if len(digits) > 20 or int(digits) >= 2 ** bits:
        query_error(name, 'number too large to fit in target type')
    return int(digits)


def bool_param(q, name, default=False):
    value = q.get(name)
    if value is None:
        return default
    if value not in ('true', 'false'):
        query_error(name, 'provided string was not `true` or `false`')
    return value == 'true'


def enrich(report):
    """A referee failure report in the course arena's FailureReport form (fields and order)."""
    title, expected, hint = FAILURE_TEXT.get(report.get('code'), (report.get('code') or 'Failure', '', ''))
    out = {'atMs': report.get('atMs'), 'code': report.get('code') or 'protocol_failure', 'title': title,
           'side': report.get('side'), 'phase': report.get('phase'), 'ply': report.get('ply', 0),
           'clockSeconds': float(report.get('clockSeconds') or 0), 'observation': report.get('observation'),
           'received': report.get('received'), 'expected': expected, 'hint': hint,
           'transcript': [{'atMs': e.get('atMs'), 'direction': e.get('direction'), 'text': e.get('text', '')}
                          for e in report.get('transcript') or []],
           'truncated': bool(report.get('truncated'))}
    return {k: out[k] for k in REPORT_KEYS}


def parse_query_name(text):
    """A games-list search text: a case-insensitive name part and an optional trailing 'vN' version."""
    t = text.strip()
    m = re.search(r'(?:^|\s)[vV]([0-9]+)$', t)
    if not m:
        return t.lower(), None
    v = int(m.group(1))
    return t[:m.start()].strip().lower(), (v if v <= 4294967295 else 0)


def downsample(points, cap=MAX_HISTORY_POINTS):
    """The course arena's Elo-history sampling: every point up to `cap` games; above that a stride s = ceil(n/cap),
    keeping the first point and the last point of each block of s games."""
    n = len(points)
    if n <= cap:
        return points
    s = -(-n // cap)
    keep = {0} | {min(n - 1, i + s - 1) for i in range(0, n, s)}
    return [points[i] for i in sorted(keep)]


def runtime_image():
    """A content digest of the installed runtime, in the course arena's "sha256:<hex>" form."""
    manifest = os.path.join(RUNTIME_DIR, 'runtime.json')
    try:
        with open(manifest, 'rb') as f:
            data = f.read()
    except OSError:
        data = f'python {sys.version}'.encode()
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def client_group(ip):
    """The course arena counts budgets per IPv4 address or per IPv6 /64."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if addr.version == 6:
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network(f'{addr}/64', strict=False))
    return str(addr)


class RateLimiter:
    """The course arena's budgets (api.html, "Limits & retries"): 10 requests/s with a burst of 40 per client, an extra
    2/s with a burst of 8 for game searches, protocol reports and Elo history, 100/s with a burst of 200 for all
    clients together, and at most eight requests processed at once."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.buckets = {}
        self.inflight = 0

    def _level(self, key, rate, burst, now):
        tokens, last = self.buckets.get(key, (burst, now))
        return min(burst, tokens + (now - last) * rate)

    def admit(self, ip, heavy):
        """Returns None when admitted (call release() later), 'rate' or 'busy' otherwise."""
        now = time.monotonic()
        group = client_group(ip)
        with self.lock:
            if not self.enabled:
                self.inflight += 1
                return None
            if self.inflight >= 8:
                return 'busy'
            budgets = [(('all',), 100, 200), (('ip', group), 10, 40)] + ([(('heavy', group), 2, 8)] if heavy else [])
            levels = [(key, self._level(key, rate, burst, now)) for key, rate, burst in budgets]
            if any(level < 1 for _, level in levels):
                for key, level in levels:
                    self.buckets[key] = (level, now)
                return 'rate'
            for key, level in levels:
                self.buckets[key] = (level - 1, now)
            self.inflight += 1
            return None

    def release(self):
        with self.lock:
            self.inflight -= 1


class Ctx:
    """One API request: who sent it, and what the handlers learnt (the authenticated team)."""

    def __init__(self, token, ip, browser, request_id):
        self.token, self.ip, self.browser, self.request_id = token, ip, browser, request_id
        self.team = None
        self.auth_rejected = False
        self.route = None
        self.params = []
        self.body_note = None


class Api:
    """The public and team JSON API, read from the store."""

    def __init__(self, store: Store, league):
        self.store = store
        self.league = league
        self.image = runtime_image()

    # --- helpers ----------------------------------------------------------------------------------------
    def scheduling_open(self):
        fn = getattr(self.league, 'scheduling_open', None)
        if fn is not None:
            return bool(fn())
        return not self.league.paused.is_set()

    def ends_at(self):
        value = getattr(self.league, 'ends_at', None)
        return int(value) if value else None

    def visible_teams(self):
        return self.store.q('SELECT * FROM teams WHERE hidden=0')

    def record(self, team_id, sub_id=None):
        """games, wins, draws and losses of a team (or of one of its submissions), rated games only."""
        if sub_id:
            rows = self.store.q("SELECT white_sub AS w, result FROM games WHERE state='done' AND "
                                "(white_sub=? OR black_sub=?)", (sub_id, sub_id))
            mine = sub_id
        else:
            rows = self.store.q("SELECT white AS w, result FROM games WHERE state='done' AND (white=? OR black=?)",
                                (team_id, team_id))
            mine = team_id
        w = d = l = 0
        for r in rows:
            if r['result'] == '1/2-1/2':
                d += 1
            elif (r['result'] == '1-0') == (r['w'] == mine):
                w += 1
            else:
                l += 1
        return {'games': w + d + l, 'wins': w, 'draws': d, 'losses': l}

    def current_versions(self):
        return {r['team']: r['version'] for r in self.store.q("SELECT team, version FROM submissions "
                                                             "WHERE status='active'")}

    @staticmethod
    def sub_version(sub_id):
        return int(sub_id.rsplit('-v', 1)[1])

    def names(self, g, teams):
        return (g['white_name'] or teams[g['white']]['name'], g['black_name'] or teams[g['black']]['name'])

    def game_row(self, g, teams, current):
        wt, bt = teams[g['white']], teams[g['black']]
        white, black = self.names(g, teams)
        return {'whiteStaff': bool(wt['staff']), 'whiteExternal': bool(wt['external']),
                'blackStaff': bool(bt['staff']), 'blackExternal': bool(bt['external']),
                'id': g['id'], 'white': white, 'black': black, 'result': g['result'], 'reason': g['reason'],
                'plies': g['plies'], 'createdAt': g['created_at'], 'whitePlayerId': wt['id'], 'blackPlayerId': bt['id'],
                'whiteSubmissionId': g['white_sub'], 'blackSubmissionId': g['black_sub'],
                'whiteVersion': self.sub_version(g['white_sub']), 'blackVersion': self.sub_version(g['black_sub']),
                'whiteCurrentVersion': current.get(wt['id']), 'blackCurrentVersion': current.get(bt['id'])}

    def playing_row(self, g, teams, current):
        wt, bt = teams[g['white']], teams[g['black']]
        white, black = wt['name'], bt['name']
        return {'whiteStaff': bool(wt['staff']), 'whiteExternal': bool(wt['external']),
                'blackStaff': bool(bt['staff']), 'blackExternal': bool(bt['external']),
                'id': g['id'], 'status': 'playing', 'white': white, 'black': black,
                'whitePlayerId': wt['id'], 'blackPlayerId': bt['id'],
                'whiteVersion': self.sub_version(g['white_sub']), 'blackVersion': self.sub_version(g['black_sub']),
                'whiteCurrentVersion': current.get(wt['id']), 'blackCurrentVersion': current.get(bt['id']),
                'createdAt': g['started_at'] or g['created_at'] or '1970-01-01T00:00:00.000000000+00:00',
                'result': None, 'plies': None, 'reason': ''}

    # --- public endpoints -------------------------------------------------------------------------------
    def health(self, q, ctx):
        return {'mode': 'live', 'status': 'ok', 'version': VERSION}

    def leaderboard(self, q, ctx):
        current = {r['team']: r for r in self.store.q("SELECT * FROM submissions WHERE status='active'")}
        players = []
        for t in self.visible_teams():
            rec = self.record(t['id'])
            sub = current.get(t['id'])
            hist = [r['rating'] for r in self.store.q(
                'SELECT rating FROM points WHERE team=? ORDER BY seq DESC LIMIT 200', (t['id'],))][::-1]
            fixed = t['fixed_rating'] is not None
            players.append({'staff': bool(t['staff']), 'external': bool(t['external']), 'id': t['id'],
                            'name': t['name'], 'notes': json.loads(t['notes']),
                            'rating': t['rating'] if (sub or fixed) else None,
                            'wins': rec['wins'], 'draws': rec['draws'], 'losses': rec['losses'], 'games': rec['games'],
                            'activeRecord': self.record(t['id'], sub['id']) if sub else None,
                            'history': hist,
                            'activeSubmissionId': sub['id'] if sub else None,
                            'activeVersion': sub['version'] if sub else None,
                            'provisional': bool(sub) and rec['games'] < PROVISIONAL_GAMES and not fixed})
        players.sort(key=lambda p: -(p['rating'] if p['rating'] is not None else -1e9))
        return {'mode': 'live', 'ratingSystem': 'elo', 'ratingK': K, 'players': players,
                'competitionEndsAt': self.ends_at(), 'schedulingOpen': self.scheduling_open()}

    def history(self, q, ctx):
        teams = []
        for t in sorted(self.visible_teams(), key=lambda t: t['id']):
            pts = [{'at': r['at'], 'rating': r['rating']} for r in self.store.q(
                'SELECT at, rating FROM points WHERE team=? ORDER BY seq', (t['id'],))]
            teams.append({'staff': bool(t['staff']), 'external': bool(t['external']), 'teamId': t['id'],
                          'points': downsample(pts)})
        total = self.store.one("SELECT COUNT(*) AS n FROM games WHERE state='done'")['n']
        return {'computedAt': now_ms(), 'games': total, 'ratingK': K, 'teams': teams}

    def matchups(self, q, ctx):
        current_only = bool_param(q, 'current')
        visible = {t['id'] for t in self.visible_teams()}
        current = {r['id'] for r in self.store.q("SELECT id FROM submissions WHERE status='active'")}
        cells = {}
        for g in self.store.q("SELECT white, black, white_sub, black_sub, result FROM games WHERE state='done'"):
            if current_only and not (g['white_sub'] in current and g['black_sub'] in current):
                continue
            if g['white'] == g['black'] or g['white'] not in visible or g['black'] not in visible:
                continue
            for row, col, as_white in ((g['white'], g['black'], True), (g['black'], g['white'], False)):
                c = cells.setdefault((row, col), {'row': row, 'column': col, 'wins': 0, 'losses': 0, 'draws': 0})
                if g['result'] == '1/2-1/2':
                    c['draws'] += 1
                elif (g['result'] == '1-0') == as_white:
                    c['wins'] += 1
                else:
                    c['losses'] += 1
        return [cells[k] for k in sorted(cells)]

    def versions(self, team_id, q, ctx):
        cursor = uint_param(q, 'cursor', None)
        team = self.store.team(team_id)
        if team is None or team['hidden']:
            raise ApiError(404, 'Unknown team')
        subs = self.store.submissions(team_id)
        if cursor is not None:
            subs = [s for s in subs if s['version'] < cursor]
        page = subs[:PAGE]
        out = []
        for s in page:
            rec = self.record(team_id, s['id'])
            out.append({'version': s['version'], 'createdAt': s['created_at'], 'active': s['status'] == 'active',
                        'wins': rec['wins'], 'draws': rec['draws'], 'losses': rec['losses'], 'games': rec['games']})
        more = len(page) == PAGE and len(subs) > PAGE
        return {'staff': bool(team['staff']), 'external': bool(team['external']), 'teamId': team_id,
                'versions': out, 'nextCursor': page[-1]['version'] if more else None}

    def games(self, q, ctx):
        sort = enum_param(q, 'sort', SORTS, 'played')
        order = enum_param(q, 'order', ('asc', 'desc'), 'desc')
        colors = enum_param(q, 'colors', ('fixed', 'any'), 'fixed')
        outcome = enum_param(q, 'outcome', OUTCOMES, None)
        limit = uint_param(q, 'limit', PAGE)
        player = q.get('player')
        if not 1 <= limit <= 100 or (player is not None and not TEAM_ID.match(player)):
            raise ApiError(400, 'Use a limit of 1–100 and a valid player id')
        white_q, black_q = q.get('white', ''), q.get('black', '')
        for text in (white_q, black_q):
            if len(text) > 80 or not text.isprintable():
                raise ApiError(400, 'Search must contain at most 80 printable characters')
        team_outcome = outcome in ('team-won', 'team-lost')
        if team_outcome and (not white_q.strip() or colors != 'any'):
            raise ApiError(400, 'Team outcomes require a team search in white and colors=any')
        digest = sha256_text(json.dumps([player, colors, outcome, white_q.strip(), black_q.strip(), sort, order]))[:16]
        cursor = q.get('cursor')
        teams = {t['id']: t for t in self.store.q('SELECT * FROM teams')}
        current = self.current_versions()
        done = self.store.q("SELECT * FROM games WHERE state='done' ORDER BY done_seq")
        if cursor is not None:
            m = CURSOR.match(cursor)
            if not m or m.group(1) != sort or m.group(2) != order or m.group(5) != digest or int(m.group(4)) > int(m.group(3)):
                raise ApiError(400, 'Invalid archive cursor; refresh the games')
            snapshot, after = int(m.group(3)), int(m.group(4))
        else:
            snapshot, after = (done[-1]['done_seq'] if done else 0), None
        a, b = parse_query_name(white_q), parse_query_name(black_q)

        def matches(g, side, query):
            name, version = query
            recorded = (g[f'{side}_name'] or teams[g[side]]['name']).lower()
            return name in recorded and (version is None or self.sub_version(g[f'{side}_sub']) == version)

        rows = []
        blank = not white_q.strip() and not black_q.strip()
        for g in done:
            if g['done_seq'] > snapshot or (player and player not in (g['white'], g['black'])):
                continue
            fixed = matches(g, 'white', a) and matches(g, 'black', b)
            swapped = colors == 'any' and matches(g, 'black', a) and matches(g, 'white', b)
            if team_outcome:
                won = '1-0' if outcome == 'team-won' else '0-1'
                lost = '0-1' if won == '1-0' else '1-0'
                ok = (fixed and g['result'] == won) or (swapped and g['result'] == lost)
            elif blank and outcome is None:
                ok = True
            else:
                ok = (fixed or swapped) and (outcome is None or (outcome == 'white' and g['result'] == '1-0') or
                                             (outcome == 'black' and g['result'] == '0-1') or
                                             (outcome == 'draw' and g['result'] == '1/2-1/2') or
                                             (outcome == 'decisive' and g['result'] in ('1-0', '0-1')))
            if ok:
                rows.append(g)

        def key(g):
            if sort in ('white', 'black'):
                k = ((g[f'{sort}_name'] or teams[g[sort]]['name']).lower(), self.sub_version(g[f'{sort}_sub']))
            elif sort == 'result':
                k = ({'0-1': 0, '1-0': 2}.get(g['result'], 1),)
            elif sort == 'plies':
                k = (g['plies'] if g['plies'] is not None else -1,)
            else:
                k = (g['created_ms'] or 0, g['done_seq'])
            return (k, g['id'])
        rows.sort(key=key, reverse=(order == 'desc'))
        start = 0
        if after is not None:
            pos = next((i for i, g in enumerate(rows) if g['done_seq'] == after), None)
            if pos is None:
                raise ApiError(400, 'Invalid archive cursor; refresh the games')
            start = pos + 1
        page = rows[start:start + limit]
        more = start + limit < len(rows) and bool(page)
        playing = self.store.q("SELECT * FROM games WHERE state='playing' ORDER BY seq LIMIT 256")
        return {'games': [self.game_row(g, teams, current) for g in page],
                'playing': [self.playing_row(g, teams, current) for g in playing],
                'nextCursor': f'g1.{sort}.{order}.{snapshot}.{page[-1]["done_seq"]}.{digest}' if more else None,
                'sort': sort, 'order': order,
                'summary': None if cursor is not None else self.summary(rows, white_q, black_q, a, b, matches)}

    @staticmethod
    def summary(rows, white_q, black_q, a, b, matches):
        white = {'wins': 0, 'losses': 0, 'draws': 0}
        team1 = {'wins': 0, 'losses': 0, 'draws': 0, 'ambiguous': 0} if white_q.strip() else None
        team2 = {'wins': 0, 'losses': 0, 'draws': 0, 'ambiguous': 0} if black_q.strip() else None
        for g in rows:
            r = g['result']
            white['wins' if r == '1-0' else 'losses' if r == '0-1' else 'draws'] += 1
            as_listed = matches(g, 'white', a) and matches(g, 'black', b)   # team1 = White, team2 = Black
            swapped = matches(g, 'black', a) and matches(g, 'white', b)     # team1 = Black, team2 = White
            for counts, team1_side in ((team1, True), (team2, False)):
                if counts is None:
                    continue
                if as_listed and swapped:
                    counts['ambiguous'] += 1
                    continue
                team_is_white = as_listed == team1_side
                if r == '1/2-1/2':
                    counts['draws'] += 1
                elif (r == '1-0') == team_is_white:
                    counts['wins'] += 1
                else:
                    counts['losses'] += 1
        return {'total': len(rows), 'white': white, 'team1': team1, 'team2': team2}

    def game(self, game_id, ctx):
        if not GAME_ID.match(game_id):
            raise ApiError(400, 'Game UID must contain exactly 8 lowercase ASCII letters or digits')
        g = self.store.one("SELECT * FROM games WHERE id=? AND state='done'", (game_id,))
        replay = read_json(os.path.join(GAMES_DIR, f'{game_id}.json')) if g else None
        if g is None or replay is None:
            raise ApiError(404, 'Completed replay not found')
        teams = {t['id']: t for t in self.store.q('SELECT * FROM teams WHERE id IN (?, ?)', (g['white'], g['black']))}
        wt, bt = teams[g['white']], teams[g['black']]
        current = self.current_versions()
        white, black = self.names(g, teams)
        return {'whiteStaff': bool(wt['staff']), 'whiteExternal': bool(wt['external']),
                'blackStaff': bool(bt['staff']), 'blackExternal': bool(bt['external']),
                'createdAt': g['created_at'], 'rulesVersion': replay.get('rulesVersion', 'fow-v1'),
                'timeControl': replay['timeControl'], 'id': game_id, 'white': white, 'black': black,
                'result': g['result'], 'reason': g['reason'], 'frames': replay['frames'],
                'whitePlayerId': wt['id'], 'blackPlayerId': bt['id'],
                'whiteVersion': self.sub_version(g['white_sub']), 'blackVersion': self.sub_version(g['black_sub']),
                'whiteCurrentVersion': current.get(wt['id']), 'blackCurrentVersion': current.get(bt['id'])}

    def game_report(self, g, private, side=None, state='completed'):
        reports = [enrich(r) for r in private.get('studentReports') or [] if side is None or r.get('side') == side]
        warnings = [{'side': w.get('side'), 'code': w.get('code')} for w in private.get('warnings') or []
                    if side is None or w.get('side') == side]
        protocol = private.get('protocol')
        return {'game': g['id'], 'state': state, 'reports': reports, 'warnings': warnings,
                'message': 'Game protocol report.' if reports else
                'No protocol failure report was recorded for this game.',
                'replayAvailable': g['state'] == 'done',
                'protocol': ({'events': protocol.get('events') or [], 'truncated': bool(protocol.get('truncated'))}
                             if isinstance(protocol, dict) else None)}

    def diagnostics(self, game_id, ctx):
        if not GAME_ID.match(game_id):
            raise ApiError(400, 'Game UID must contain exactly 8 lowercase ASCII letters or digits')
        g = self.store.one("SELECT * FROM games WHERE id=? AND state='done'", (game_id,))
        private = read_json(os.path.join(GAMES_DIR, f'{game_id}.private.json')) if g else None
        if g is None or private is None:
            raise ApiError(404, 'Completed game not found')
        return self.game_report(g, private)

    # --- team endpoints ---------------------------------------------------------------------------------
    def team_for(self, ctx):
        team = self.store.team_by_token(ctx.token)
        if team is None:
            ctx.auth_rejected = bool(ctx.token)
            raise ApiError(401, 'Invalid team token.')
        ctx.team = team['id']
        now = time.time()
        for kind, key in (('ip', ctx.ip), ('browser', ctx.browser)):
            if key:
                self.store.run('INSERT INTO identities(kind, key, team, first_seen, last_seen, last_ip) '
                               'VALUES(?,?,?,?,?,?) ON CONFLICT(kind, key, team) DO UPDATE SET '
                               'last_seen=excluded.last_seen, last_ip=excluded.last_ip',
                               (kind, key, team['id'], now, now, ctx.ip))
        return team

    def game_logs(self, game_id, ctx):
        team = self.team_for(ctx)
        if not GAME_ID.match(game_id):
            raise ApiError(400, 'Game UID must contain exactly 8 lowercase ASCII letters or digits')
        g = self.store.one("SELECT * FROM games WHERE id=? AND state='done'", (game_id,))
        if g is None:
            raise ApiError(404, 'This log is unavailable.')
        if team['id'] not in (g['white'], g['black']):
            raise ApiError(403, 'This team did not play in this game.')
        side = 'white' if g['white'] == team['id'] else 'black'
        private = read_json(os.path.join(GAMES_DIR, f'{game_id}.private.json')) or {}
        stderr = (private.get('privateDiagnostics') or {}).get(side)
        if stderr and contains_token(stderr, self.store.q('SELECT token, token_sha256 FROM teams')):
            stderr = None                      # a team token in the output: withheld, as in the course arena
        warnings = [{'side': side, 'code': 'stderr_limit'} for w in private.get('warnings') or []
                    if w.get('side') == side and w.get('code') == 'stderr_limit']
        return {'available': stderr is not None, 'game': game_id, 'side': side,
                'stderr': redact_paths(stderr)[-131072:] if stderr else '', 'team': team['name'], 'warnings': warnings}

    def submission_json(self, s):
        rec = self.record(s['team'], s['id'])
        return {'artifactBytes': s['artifact_bytes'], 'artifactSha256': s['artifact_sha256'],
                'autoActivate': bool(s['auto_activate']), 'createdAt': s['created_at'],
                'expandedBytes': s['expanded_bytes'], 'id': s['id'], 'reviewedAt': s['reviewed_at'],
                'runtimeImage': self.image, 'sourceBytes': s['source_bytes'], 'sourceRoot': s['source_root'] or '',
                'sourceSha256': s['source_sha256'],
                'stats': {'draws': rec['draws'], 'games': rec['games'], 'losses': rec['losses'], 'wins': rec['wins']},
                'status': s['status'], 'statusMessage': s['status_message'], 'teamId': s['team'],
                'validationWarnings': json.loads(s['warnings']), 'version': s['version']}

    def submissions(self, ctx):
        team = self.team_for(ctx)
        rec = self.record(team['id'])
        active = self.store.active_submission(team['id'])
        return {'competitionEndsAt': self.ends_at(), 'limits': LIMITS,
                'submissions': [self.submission_json(s) for s in self.store.submissions(team['id'])],
                'submissionsOpen': self.scheduling_open(),
                'team': {'external': bool(team['external']), 'id': team['id'], 'name': team['name'],
                         'notes': json.loads(team['notes']), 'staff': bool(team['staff'])},
                'teamRating': {'games': rec['games'],
                               'rating': team['rating'] if (active or team['fixed_rating'] is not None) else None}}

    def own_submission(self, sub_id, ctx):
        team = self.team_for(ctx)
        s = self.store.submission(sub_id)
        if s is None or s['team'] != team['id']:
            raise ApiError(404, 'Unknown submission')
        return s

    def sub_json(self, sub_id):
        return {'submission': self.submission_json(self.store.submission(sub_id))}

    def upload(self, ctx, body, content_type, auto_activate):
        team = self.team_for(ctx)
        if not self.scheduling_open():
            raise ApiError(409, 'Submissions are closed.')
        data = parse_upload(body, content_type)
        try:
            sub_id, _ = self.league.upload(team['id'], data, auto_activate)
        except Exception as exc:   # league.UploadError: status, message, retry_after
            status = getattr(exc, 'status', None)
            if status is None:
                raise
            retry = getattr(exc, 'retry_after', None)
            raise ApiError(status, getattr(exc, 'message', str(exc)),
                           [('Retry-After', str(int(retry)))] if retry else [])
        self.store.set_submission(sub_id, uploaded_from=ctx.request_id)
        return self.sub_json(sub_id)

    def activate(self, sub_id, ctx):
        s = self.own_submission(sub_id, ctx)
        if not self.scheduling_open():
            raise ApiError(409, 'Submissions are closed.')
        fn = getattr(self.league, 'activate', None)
        ok = fn(s['id']) if fn else self.store.activate(s['id'])
        if not ok:
            raise ApiError(409, 'Only a validated version can be activated.')
        if not fn:
            self.league.changed()
        return self.sub_json(sub_id)

    def cancel(self, sub_id, ctx):
        s = self.own_submission(sub_id, ctx)
        if not self.league.cancel(s['id']):
            raise ApiError(409, 'Only a queued or building version can be cancelled.')
        return self.sub_json(sub_id)

    def sub_logs(self, sub_id, ctx):
        s = self.own_submission(sub_id, ctx)
        return {'logs': s['logs'], 'reports': [enrich(r) for r in json.loads(s['reports'])]}

    def failures(self, sub_id, q, ctx):
        s = self.own_submission(sub_id, ctx)
        before = uint_param(q, 'cursor', None, bits=63)
        found = []
        for g in self.store.q("SELECT * FROM games WHERE (white_sub=? OR black_sub=?) AND failed_side IS NOT NULL "
                              "AND state='done' AND done_seq < ? ORDER BY done_seq DESC",
                              (s['id'], s['id'], before if before is not None else 2 ** 63 - 1)):
            side = 'white' if g['white_sub'] == s['id'] else 'black'
            if g['failed_side'] == side:
                found.append(g)
                if len(found) > PAGE:
                    break
        items = []
        for g in found[:PAGE]:
            side = 'white' if g['white_sub'] == s['id'] else 'black'
            private = read_json(os.path.join(GAMES_DIR, f'{g["id"]}.private.json')) or {}
            items.append(self.game_report(g, private, side))
        return {'items': items, 'nextCursor': found[PAGE - 1]['done_seq'] if len(found) > PAGE else None}


FILE_FIELD = re.compile(r'(?im)^content-disposition:[^\r\n]*;\s*name="?file"?\s*(;|$)')


TOKEN_LIKE = re.compile(r'[A-Za-z0-9_-]{32,}')


def contains_token(text, teams):
    """True when `text` holds a team token: in plain text, or (for teams of older databases) by its hash."""
    if any(t['token'] and t['token'] in text for t in teams):
        return True
    hashes = {t['token_sha256'] for t in teams if not t['token'] and t['token_sha256']}
    if hashes:
        for match in TOKEN_LIKE.finditer(text):
            word = match.group(0)
            for start in range(0, len(word) - 31):         # a token is 32 characters long
                if sha256_text(word[start:start + 32]) in hashes:
                    return True
    return False


def parse_upload(body, content_type):
    """The 'file' field of a multipart/form-data upload, found by the boundary (the body is not copied)."""
    kind, _, params = content_type.partition(';')
    boundary = None
    for param in params.split(';'):
        key, _, value = param.strip().partition('=')
        if key.strip().lower() == 'boundary':
            boundary = value.strip().strip('"')
    if kind.strip().lower() != 'multipart/form-data' or not boundary:
        raise ApiError(400, 'Upload a ZIP archive as multipart/form-data.')
    delimiter = b'--' + boundary.encode('latin-1')
    position = body.find(delimiter)
    while position >= 0:
        start = position + len(delimiter)
        if body[start:start + 2] == b'--':
            break
        header_end = body.find(b'\r\n\r\n', start)
        following = body.find(b'\r\n' + delimiter, header_end + 4) if header_end >= 0 else -1
        if following < 0:
            break
        if FILE_FIELD.search(body[start:header_end].decode('latin-1')):
            data = body[header_end + 4:following]
            if data:
                return data
        position = following + 2
    raise ApiError(400, 'Choose a ZIP archive containing run.sh.')


# (template, regex) for the request log; {id} and {team} name path parameters
ROUTES = [(t, re.compile('^' + re.sub(r'\{(\w+)\}', r'(?P<\1>[^/]+)', t) + '$')) for t in (
    '/api/health', '/api/leaderboard', '/api/leaderboard/history', '/api/leaderboard/matchups',
    '/api/leaderboard/{team}/versions', '/api/games', '/api/games/{id}', '/api/games/{id}/diagnostics',
    '/api/games/{id}/logs', '/api/submissions', '/api/submissions/{id}/activate', '/api/submissions/{id}/cancel',
    '/api/submissions/{id}/logs', '/api/submissions/{id}/failures', '/api/admin/status',
    '/api/admin/status/submissions', '/api/admin/teams', '/api/admin/teams/{id}', '/api/admin/teams/{id}/visibility',
    '/api/admin/teams/{id}/rotate-token', '/api/admin/submissions/{id}/source', '/api/admin/games/matchups',
    '/api/admin/jobs', '/api/admin/jobs/{id}/logs', '/api/admin/security/{id}/acknowledge', '/api/admin/requests',
    '/api/admin/requests/latency')]
HEAVY = {'/api/games', '/api/games/{id}/diagnostics', '/api/leaderboard/history'}
# public reads whose answers stay the same until the arena changes (a game starts or ends, a version or team
# changes): they are kept and served again, so many browsers or a long archive cost one computation per change
CACHED = {'/api/leaderboard', '/api/leaderboard/history', '/api/leaderboard/matchups',
          '/api/leaderboard/{team}/versions', '/api/games', '/api/games/{id}', '/api/games/{id}/diagnostics'}


def invalidate_cache():
    with Handler.cache_lock:
        Handler.cache_version[0] += 1
        Handler.cache.clear()


def outside_changes(store):
    """Drop the cached answers when another process has committed to the database since the last check."""
    row = store.one('PRAGMA data_version')
    current = row[0] if row is not None else None
    if Handler.data_version[0] != current:
        if Handler.data_version[0] is not None:
            invalidate_cache()
        Handler.data_version[0] = current


def route_of(path):
    for template, rx in ROUTES:
        m = rx.match(path)
        if m:
            return template, m.groupdict()
    return '/api/{unknown}', {}


def param_list(pairs):
    out = []
    for name, value in pairs:
        redacted = 'token' in name.lower()
        text = '' if redacted else value
        out.append({'name': name, 'value': text[:200], 'redacted': redacted, 'truncated': len(text) > 200})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = 'FowHomeArena/0.1'
    protocol_version = 'HTTP/1.1'
    timeout = 120
    api: Api = None
    admin = None
    sockets = None
    limiter = None
    cache = {}                    # (path, query) -> answer of a cached public read
    cache_version = [0]
    cache_lock = threading.Lock()
    data_version = [None]         # SQLite's count of commits by other connections

    def log_message(self, fmt, *args):
        pass

    # --- plumbing ---------------------------------------------------------------------------------------
    def send_body(self, status, body, ctype, extra=(), head=False):
        self.sent = True
        self.send_response(status)
        if ctype:
            self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if not head and body:
            self.wfile.write(body)

    def api_headers(self, request_id, extra=()):
        origin = self.headers.get('Origin') if self.headers else None
        cors = [('Access-Control-Allow-Origin', origin)] if origin in ALLOWED_ORIGINS else []
        return [('X-Request-Id', request_id), *API_HEADERS, *cors, *extra]

    def client_ip(self):
        return self.client_address[0]

    def browser_id(self):
        value = self.headers.get('X-Fow-Browser-Id', '')
        return value if re.fullmatch(r'[a-f0-9]{32}', value) else None

    def bearer(self):
        auth = self.headers.get('Authorization', '')
        return auth[7:].strip() if auth.startswith('Bearer ') else None

    # --- API dispatch -------------------------------------------------------------------------------------
    def dispatch(self, method, url, ctx, body):
        path = url.path
        pairs = urllib.parse.parse_qsl(url.query, keep_blank_values=True)
        q = dict(pairs)
        ctx.params = pairs
        known, seen = QUERY_FIELDS.get(ctx.route, ()), set()
        for name, _ in pairs:
            if name in known:
                if name in seen:
                    raise TextError(400, f'Failed to deserialize query string: duplicate field `{name}`')
                seen.add(name)
        parts = [urllib.parse.unquote(p) for p in path.split('/')[2:]]
        api = self.api
        if parts[:1] == ['admin']:
            if self.admin is None:
                raise ApiError(404, 'Unknown API endpoint')
            lists = {}
            for name, value in pairs:
                lists.setdefault(name, []).append(value)
            status, payload, ctype, extra = self.admin.handle(method, parts[1:], lists, body, ctx.token, ctx.ip,
                                                              ctx.browser, ctx.request_id)
            return status, payload, ctype, extra
        get = method in ('GET', 'HEAD')
        if get and parts == ['health']:
            return api.health(q, ctx)
        if get and parts == ['leaderboard']:
            return api.leaderboard(q, ctx)
        if get and parts == ['leaderboard', 'history']:
            return api.history(q, ctx)
        if get and parts == ['leaderboard', 'matchups']:
            return api.matchups(q, ctx)
        if get and len(parts) == 3 and parts[0] == 'leaderboard' and parts[2] == 'versions':
            return api.versions(parts[1], q, ctx)
        if get and parts == ['games']:
            return api.games(q, ctx)
        if get and len(parts) == 2 and parts[0] == 'games':
            return api.game(parts[1], ctx)
        if get and len(parts) == 3 and parts[0] == 'games' and parts[2] == 'diagnostics':
            return api.diagnostics(parts[1], ctx)
        if get and len(parts) == 3 and parts[0] == 'games' and parts[2] == 'logs':
            return api.game_logs(parts[1], ctx)
        if get and parts == ['submissions']:
            return api.submissions(ctx)
        if get and len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'logs':
            return api.sub_logs(parts[1], ctx)
        if get and len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'failures':
            return api.failures(parts[1], q, ctx)
        if method == 'POST' and parts == ['submissions']:
            return api.upload(ctx, body, self.headers.get('Content-Type', ''),
                              bool_param(q, 'autoActivate', True))
        if method == 'POST' and len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'activate':
            return api.activate(parts[1], ctx)
        if method == 'POST' and len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'cancel':
            return api.cancel(parts[1], ctx)
        template, _ = route_of(path)
        if template != '/api/{unknown}':
            raise ApiError(405, 'Method not allowed')
        raise ApiError(404, 'Unknown API endpoint')

    def handle_api(self, method, length=0):
        started = time.perf_counter()
        db_wait_ms(reset=True)
        url = urllib.parse.urlsplit(self.path)
        request_id = new_request_id()
        ctx = Ctx(self.bearer(), self.client_ip(), self.browser_id(), request_id)
        template, path_params = route_of(url.path)
        ctx.route = template
        body = b''
        if length:
            refusal = None
            if length > LIMITS['maxZipBytes'] + 1024 * 1024:
                refusal = 413, 'Choose a nonempty .zip file no larger than 128 MiB.'
            elif template != '/api/submissions' and length > ADMIN_BODY:   # only uploads are large
                refusal = 413, 'Request body too large.'
            elif method == 'POST' and template == '/api/submissions' and self.api.store.team_by_token(ctx.token) is None:
                ctx.auth_rejected = bool(ctx.token)            # refused before the upload is read
                refusal = 401, 'Invalid team token.'
            if refusal is not None:
                self.close_connection = True                   # the body is not read
                return self.finish_api(method, url, ctx, started, path_params, refusal[0], 'application/json',
                                       compact({'error': refusal[1]}), [], False, False)
            body = self.read_body(length)
            if body is None:
                return
        limited = not url.path.startswith('/api/admin/')   # the budgets are for public and team requests
        verdict = self.limiter.admit(ctx.ip, template in HEAVY) if limited else None
        if verdict is not None:
            payload = {'error': 'Too many requests; retry shortly.' if verdict == 'rate'
                       else 'The arena is busy; retry shortly.'}
            return self.finish_api(method, url, ctx, started, path_params, 429 if verdict == 'rate' else 503,
                                   'application/json', compact(payload), [('Retry-After', '1')],
                                   verdict == 'rate', verdict == 'busy', body)
        ctx.params = urllib.parse.parse_qsl(url.query, keep_blank_values=True)   # for the request log
        key = (url.path, url.query) if method in ('GET', 'HEAD') and template in CACHED else None
        if key:
            outside_changes(self.api.store)            # another process (such as arena.py retire) wrote the database
        version = Handler.cache_version[0]
        try:
            hit = Handler.cache.get(key) if key else None
            if hit is not None:
                status, ctype, extra, data = hit
            else:
                result = self.dispatch('GET' if method == 'HEAD' else method, url, ctx, body)
                if isinstance(result, tuple):
                    status, payload, ctype, extra = result
                else:
                    status, payload, ctype, extra = 200, result, 'application/json', []
                data = payload if isinstance(payload, (bytes, bytearray)) else compact(payload)
                if key and status == 200:
                    with Handler.cache_lock:               # never store an answer computed before a change
                        if version == Handler.cache_version[0]:
                            if len(Handler.cache) > 1000:
                                Handler.cache.clear()
                            Handler.cache[key] = (status, ctype, extra, data)
        except ApiError as exc:
            status, ctype, extra = exc.status, 'application/json', exc.headers
            data = compact({'error': str(exc)})
        except TextError as exc:
            status, ctype, extra, data = exc.status, 'text/plain; charset=utf-8', [], str(exc).encode('utf-8')
        except Exception:
            traceback.print_exc()
            status, ctype, extra = 500, 'application/json', []
            data = b'{"error":"Internal server error."}'
        finally:
            if limited:
                self.limiter.release()
        self.finish_api(method, url, ctx, started, path_params, status, ctype, data, extra, False, False, body)

    def finish_api(self, method, url, ctx, started, path_params, status, ctype, data, extra, rate_limited, busy,
                   body=b''):
        handler_ms = (time.perf_counter() - started) * 1000
        self.send_body(status, data, ctype, self.api_headers(ctx.request_id, extra), head=(method == 'HEAD'))
        if url.path.startswith('/api/admin/') and method == 'GET' and status == 200:
            return   # like the course arena, successful dashboard polling is not logged
        log_started = time.perf_counter()
        try:
            note = ''
            fields = []
            if method == 'POST' and ctx.route == '/api/submissions':
                fields = [{'name': 'file', 'value': '', 'redacted': True, 'truncated': False}]
                note = f'ZIP upload of {len(body)} bytes (not stored here).'
            elif method == 'POST' and body and len(body) <= LOGGED_BODY:
                try:
                    obj = json.loads(body)
                    fields = param_list([(k, json.dumps(v, ensure_ascii=False)) for k, v in obj.items()]) \
                        if isinstance(obj, dict) else []
                except ValueError:
                    note = 'Unreadable JSON body.'
            if note == '' and len(body) > LOGGED_BODY and ctx.route != '/api/submissions':
                fields, note = [], f'Body of {len(body)} bytes (not shown).'
            pairs = ctx.params if isinstance(ctx.params, list) else []
            waited = db_wait_ms()                    # the handler's waits for the store
            self.api.store.run(
                'INSERT INTO requests(id, at, method, route, path, status, duration_ms, handler_ms, logging_ms, '
                'db_wait_ms, ip, ip_source, browser, team, kind, path_params, query, query_truncated, body, '
                'rate_limited, busy, auth_rejected) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (ctx.request_id, time.time(), method, ctx.route, url.path, status,
                 (time.perf_counter() - started) * 1000, handler_ms, 0.0, waited,
                 ctx.ip, 'peer', ctx.browser, ctx.team,
                 'admin' if url.path.startswith('/api/admin/') else 'team' if ctx.token else 'public',
                 json.dumps(param_list(sorted(path_params.items()))), json.dumps(param_list(pairs[:50])),
                 int(len(pairs) > 50), json.dumps({'fields': fields, 'note': note}), int(rate_limited), int(busy),
                 int(ctx.auth_rejected)))
            done = time.perf_counter()               # the log write itself is part of the logging time
            self.api.store.run('UPDATE requests SET logging_ms=?, duration_ms=? WHERE id=?',
                               ((done - log_started) * 1000, (done - started) * 1000, ctx.request_id))
        except Exception:
            traceback.print_exc()

    # --- HTTP methods -------------------------------------------------------------------------------------
    def do_GET(self):
        self.handle_any('GET')

    def do_HEAD(self):
        self.handle_any('HEAD')

    def do_POST(self):
        self.handle_any('POST')

    def do_OPTIONS(self):
        self.sent = False
        length = self.body_length()
        if length is None:
            return
        if length and (length > ADMIN_BODY or self.read_body(length) is None):
            self.close_connection = True
        path = urllib.parse.urlsplit(self.path).path
        api = path.startswith('/api/') or path == '/ws'
        allow = 'GET, HEAD, POST, OPTIONS' if api else 'GET, HEAD, OPTIONS'
        cors = [('Allow', allow), ('Access-Control-Allow-Methods', allow),
                ('Access-Control-Allow-Headers', 'authorization,content-type,x-fow-browser-id'),
                ('Access-Control-Max-Age', '600')]
        if api:
            self.send_body(200, b'', None, self.api_headers(new_request_id(), cors))
        else:
            self.send_body(204, b'', None, cors + [('Vary', API_HEADERS[2][1])])

    def do_PUT(self):
        self.handle_any('PUT')

    def do_DELETE(self):
        self.handle_any('DELETE')

    def do_PATCH(self):
        self.handle_any('PATCH')

    def body_length(self):
        """The request body's length, or None after answering a body this server does not take (chunked, an
        invalid length); the connection is then closed."""
        problem = None
        if self.headers.get('Transfer-Encoding'):
            problem = 411, 'Send the request body with a Content-Length.'
        values = {v.strip() for v in self.headers.get_all('Content-Length') or []}
        text = values.pop() if len(values) == 1 else ('0' if not values else '')
        if problem is None and not re.fullmatch(r'[0-9]{1,18}', text):
            problem = 400, 'Invalid Content-Length.'
        if problem is None:
            return int(text)
        self.close_connection = True
        self.send_body(problem[0], compact({'error': problem[1]}), 'application/json',
                       self.api_headers(new_request_id()))
        return None

    def read_body(self, length):
        """Read the request body (the handler's timeout applies); None if the client stopped sending."""
        try:
            body = self.rfile.read(length)
        except OSError:
            body = b''
        if len(body) < length:
            self.close_connection = True
            return None
        return body

    def handle_any(self, method):
        self.sent = False
        try:
            path = urllib.parse.urlsplit(self.path).path
            length = self.body_length()
            if length is None:
                return
            if path.startswith('/api/') and method == 'POST':
                return self.handle_api(method, length)
            if length:                                  # a body nobody reads: skip it, or close after answering
                if length > ADMIN_BODY:
                    self.close_connection = True
                elif self.read_body(length) is None:
                    return
            if path == '/ws':
                return self.websocket() if method == 'GET' else self.send_body(405, b'', None, [('Allow', 'GET')])
            if path.startswith('/api/'):
                return self.handle_api(method)
            if method not in ('GET', 'HEAD'):
                return self.send_body(405, b'', None, [('Allow', 'GET, HEAD, OPTIONS')])
            self.static(head=(method == 'HEAD'))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self.close_connection = True
            if not self.sent:   # never drop a request without an answer
                try:
                    self.send_body(500, b'{"error":"Internal server error."}', 'application/json',
                                   self.api_headers(new_request_id()))
                except OSError:
                    pass

    # --- static files -----------------------------------------------------------------------------------
    def static(self, head=False):
        """The web app at /fow/ (as on the course site, www.mit.edu/~6.7980/fow/), the course index stub at
        /index.html (the app's "MIT 6.7980 · Fall 2026" link goes to fow/../index.html), and / -> /fow/."""
        url = urllib.parse.urlsplit(self.path)
        path = url.path
        if path in ('/', APP.rstrip('/')):
            return self.send_body(302, b'', None, [('Location', APP), ('Cache-Control', 'no-store')], head)
        if path == '/index.html':
            return self.send_file(COURSE_PAGE, 'no-cache', head)
        if not path.startswith(APP):
            return self.send_body(404, b'Not Found', 'text/plain; charset=utf-8', [], head)
        if path in APP_ROUTES:
            query = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
            if 'api' not in query:
                # the web app connects to the arena named in ?api=; point it at this server
                origin = f'http://{self.headers.get("Host", "127.0.0.1")}'
                sep = '&' if url.query else ''
                target = f'{path}?{url.query}{sep}api={urllib.parse.quote(origin, safe="")}'
                return self.send_body(302, b'', None, [('Location', target), ('Cache-Control', 'no-store')], head)
            rel = 'index.html'
        else:
            rel = path[len(APP):]
            if rel.startswith('admin/'):
                rel = rel[len('admin/'):]
        try:
            full = os.path.realpath(os.path.join(WEB, urllib.parse.unquote(rel)))
        except ValueError:                               # for example an encoded NUL
            full = ''
        if not full.startswith(os.path.realpath(WEB) + os.sep) or not os.path.isfile(full):
            return self.send_body(404, b'Not Found', 'text/plain; charset=utf-8', [], head)
        cache = 'public, max-age=31536000, immutable' if rel.startswith('assets/') else 'no-cache'
        self.send_file(full, cache, head)

    def send_file(self, full, cache, head):
        """A static file with ETag/Last-Modified validators (304) and gzip for text files."""
        stat = os.stat(full)
        ext = os.path.splitext(full)[1]
        with open(full, 'rb') as f:
            body = f.read()
        etag = f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'
        headers = [('Last-Modified', self.date_time_string(int(stat.st_mtime))), ('Cache-Control', cache)]
        if ext in COMPRESSIBLE:
            headers.append(('Vary', 'Accept-Encoding'))
            if len(body) > 1024 and 'gzip' in self.headers.get('Accept-Encoding', ''):
                key = (full, stat.st_mtime_ns, stat.st_size)
                if key not in GZIP_CACHE:
                    GZIP_CACHE[key] = gzip.compress(body, compresslevel=9, mtime=0)
                body = GZIP_CACHE[key]
                etag = etag[:-1] + '-gzip"'
                headers.append(('Content-Encoding', 'gzip'))
        headers.insert(0, ('ETag', etag))
        if etag in [t.strip() for t in self.headers.get('If-None-Match', '').split(',')]:
            return self.send_body(304, b'', None, headers, True)
        self.send_body(200, body, MIME.get(ext, 'application/octet-stream'), headers, head)

    # --- live updates: a minimal WebSocket that only sends {"type":"invalidate"} --------------------------
    def websocket(self):
        key = self.headers.get('Sec-WebSocket-Key', '')
        if 'upgrade' not in self.headers.get('Connection', '').lower():
            return self.send_body(400, b"Connection header did not include 'upgrade'", 'text/plain; charset=utf-8',
                                  self.api_headers(new_request_id()))
        if self.headers.get('Upgrade', '').lower() != 'websocket':
            return self.send_body(400, b"`Upgrade` header did not include 'websocket'", 'text/plain; charset=utf-8',
                                  self.api_headers(new_request_id()))
        if self.headers.get('Sec-WebSocket-Version', '').strip() != '13':
            return self.send_body(400, b"`Sec-WebSocket-Version` header did not include '13'",
                                  'text/plain; charset=utf-8', self.api_headers(new_request_id()))
        if not key:
            return self.send_body(400, b"`Sec-WebSocket-Key` header missing", 'text/plain; charset=utf-8',
                                  self.api_headers(new_request_id()))
        if self.request_version != 'HTTP/1.1':
            return self.send_body(426, b"WebSocket request couldn't be upgraded since no upgrade state was present",
                                  'text/plain; charset=utf-8', self.api_headers(new_request_id()))
        accept = base64.b64encode(hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
        self.sent = True
        self.send_response(101)
        self.send_header('Upgrade', 'websocket')
        self.send_header('Connection', 'Upgrade')
        self.send_header('Sec-WebSocket-Accept', accept.decode())
        self.end_headers()
        self.close_connection = True
        event = threading.Event()
        Handler.sockets.add(event)
        last_ping = time.time()
        try:
            self.connection.settimeout(0.5)
            while True:
                if event.is_set():
                    event.clear()
                    self.ws_frame(0x1, b'{"type":"invalidate"}')
                if time.time() - last_ping > 25:
                    self.ws_frame(0x9, b'')
                    last_ping = time.time()
                try:
                    data = self.connection.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    break
                if (data[0] & 0x0F) == 0x8:   # a close frame: answer it, then close
                    self.ws_frame(0x8, b'')
                    break
        except OSError:
            pass
        finally:
            Handler.sockets.discard(event)

    def ws_frame(self, opcode, payload):
        header = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header += bytes([n])
        elif n < 65536:
            header += bytes([126]) + n.to_bytes(2, 'big')
        else:
            header += bytes([127]) + n.to_bytes(8, 'big')
        self.connection.sendall(header + payload)


def make_server(store, league, host='127.0.0.1', port=8790, rate_limits=True):
    Handler.api = Api(store, league)
    Handler.sockets = set()
    Handler.limiter = RateLimiter(enabled=rate_limits)
    try:
        from admin import Admin
        Handler.admin = Admin(store, league)
    except ImportError:
        Handler.admin = None

    Handler.cache = {}
    Handler.cache_version = [0]
    Handler.data_version = [None]

    def notify():
        invalidate_cache()                     # the arena changed: cached answers are out of date
        for event in list(Handler.sockets):
            event.set()
    league.listeners.append(notify)

    def housekeeping():          # the request log's retention also applies when nobody opens the dashboard
        while True:
            time.sleep(600)
            try:
                Handler.admin.housekeeping(time.time())
            except Exception:
                traceback.print_exc()
    if Handler.admin is not None:
        threading.Thread(target=housekeeping, daemon=True, name='request-log-housekeeping').start()

    host = host.strip('[]')
    family = socket.AF_INET6 if ':' in host else socket.AF_INET

    class Server(ThreadingHTTPServer):
        address_family = family
        daemon_threads = True

        def server_bind(self):
            if family == socket.AF_INET6 and host == '::':          # also IPv4, on one socket
                try:
                    self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                except OSError:
                    pass
            super().server_bind()
    return Server((host, port), Handler)
