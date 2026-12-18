"""Home arena web server: the course arena's web app plus the same JSON API, served from one origin.

The web app accepts a plain-HTTP arena only on its own origin and only on localhost, 127.0.0.1 or
[::1]; so the app, /api/... and the /ws live-update socket are all served here, on one port.
Binds to 127.0.0.1 by default. Bots are not sandboxed; see league.py.
"""
import base64
import email.parser
import email.policy
import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core import ARENA, GAMES_DIR, K, PROVISIONAL_GAMES, Store, now_ms, read_json

WEB = os.path.join(ARENA, 'web')
VERSION = '0.1.0-home'
LIMITS = {'maxEntries': 10000, 'maxExpandedBytes': 512 * 1024 * 1024, 'maxPending': 2, 'maxVersions': 100,
          'maxZipBytes': 128 * 1024 * 1024, 'minIntervalSeconds': 0}
GAME_ID = re.compile(r'^[a-z0-9]{8}$')
SORTS = ('white', 'black', 'result', 'plies', 'played')
OUTCOMES = ('all', 'white', 'black', 'draw', 'decisive', 'team-won', 'team-lost')
CURSOR = re.compile(r'^g1\.(white|black|result|plies|played)\.(asc|desc)\.([1-9][0-9]{0,18})\.([1-9][0-9]{0,18})'
                    r'\.([a-f0-9]{16})$')
MAX_HISTORY_POINTS = 600   # the web app rejects more than 602 points per team
PAGE = 50
MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml',
        '.ttf': 'font/ttf', '.zip': 'application/zip', '.json': 'application/json', '.txt': 'text/plain; charset=utf-8',
        '.py': 'text/plain; charset=utf-8', '.png': 'image/png', '.ico': 'image/x-icon'}
# Text the web app shows for each failure code of the course referee (title, what was expected, a hint).
FAILURE_TEXT = {
    'illegal_move': ('Illegal move', 'A legal move in the current position.',
                     'Check castling, en passant and promotions against referee.py.'),
    'malformed_move': ('Malformed move', 'One line such as "move e2e4".', 'Send exactly one move line per turn.'),
    'early_move': ('Move sent too early', 'A move only after the clock line.', 'Wait for the clock line before moving.'),
    'initialization_timeout': ('Startup timed out', '"ready" within 15 seconds.',
                               'Load models and compile before printing ready, but within the limit.'),
    'time_limit': ('Out of time', 'A move before the clock runs out.', 'Keep a safety margin on every move.'),
    'output_limit': ('Too much output', 'Only "ready" and "move ..." lines on stdout.', 'Write debug text to stderr.'),
    'invalid_output': ('Invalid output', 'Only "ready" and "move ..." lines on stdout.', 'Write debug text to stderr.'),
    'input_not_read': ('Input not read', 'The bot reads every line it is sent.', 'Read stdin continuously.'),
    'exited': ('Bot exited', 'The bot keeps running until the game ends.', 'Check the private stderr for a crash.'),
    'protocol_failure': ('Protocol failure', 'The course bot protocol.', 'Compare your bot with the starter kit.'),
}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def enrich(report):
    """A referee failure report plus the title, expected and hint texts that the web app shows."""
    title, expected, hint = FAILURE_TEXT.get(report.get('code'), (report.get('code') or 'Failure', '', ''))
    out = {'title': title, 'expected': expected, 'hint': hint}
    out.update(report)
    out.setdefault('transcript', [])
    out.setdefault('truncated', False)
    out.setdefault('received', None)
    out.setdefault('observation', None)
    out['clockSeconds'] = float(out.get('clockSeconds') or 0)
    return out


def parse_query_name(text):
    """A games-list search text: a case-insensitive name part and an optional trailing 'vN' version."""
    t = text.strip()
    m = re.search(r'(?:^|\s)[vV]([0-9]+)$', t)
    if not m:
        return t.lower(), None
    v = int(m.group(1))
    return t[:m.start()].strip().lower(), (v if v <= 4294967295 else 0)


def downsample(points, n):
    if len(points) <= n:
        return points
    idx = sorted({round(i * (len(points) - 1) / (n - 1)) for i in range(n)})
    return [points[i] for i in idx]


class Api:
    """The JSON API, read from the store. Field names and rules follow the course arena's web app."""

    def __init__(self, store: Store, league):
        self.store = store
        self.league = league

    # --- helpers ----------------------------------------------------------------------------------------
    def team_or_404(self, team_id):
        team = self.store.team(team_id)
        if team is None:
            raise ApiError(404, 'Unknown team.')
        return team

    @staticmethod
    def flags(team):
        return {'staff': bool(team['staff']), 'external': bool(team['external'])}

    def record(self, team_id, sub_id=None):
        """wins, draws, losses and games of a team (or of one of its submissions), rated games only."""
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
        return {'wins': w, 'draws': d, 'losses': l, 'games': w + d + l}

    def current_versions(self):
        return {r['team']: r['version'] for r in self.store.q("SELECT team, version FROM submissions "
                                                             "WHERE status='active'")}

    @staticmethod
    def sub_version(sub_id):
        return int(sub_id.rsplit('-v', 1)[1])

    def side_fields(self, g, teams, current):
        wt, bt = teams[g['white']], teams[g['black']]
        return {'whiteStaff': bool(wt['staff']), 'whiteExternal': bool(wt['external']),
                'blackStaff': bool(bt['staff']), 'blackExternal': bool(bt['external']),
                'whitePlayerId': wt['id'], 'blackPlayerId': bt['id'],
                'whiteVersion': self.sub_version(g['white_sub']), 'blackVersion': self.sub_version(g['black_sub']),
                'whiteCurrentVersion': current.get(wt['id']), 'blackCurrentVersion': current.get(bt['id'])}

    def game_row(self, g, teams, current):
        return {**self.side_fields(g, teams, current), 'id': g['id'], 'white': teams[g['white']]['name'],
                'black': teams[g['black']]['name'], 'result': g['result'], 'reason': g['reason'],
                'plies': g['plies'], 'createdAt': g['created_at'],
                'whiteSubmissionId': g['white_sub'], 'blackSubmissionId': g['black_sub']}

    def playing_row(self, g, teams, current):
        return {**self.side_fields(g, teams, current), 'status': 'playing', 'id': g['id'],
                'white': teams[g['white']]['name'], 'black': teams[g['black']]['name'],
                'createdAt': g['started_at'] or g['created_at'] or '1970-01-01T00:00:00Z',
                'result': None, 'reason': '', 'plies': None}

    # --- public endpoints -------------------------------------------------------------------------------
    def health(self, q):
        return {'mode': 'live', 'status': 'ok', 'version': VERSION}

    def leaderboard(self, q):
        current = {r['team']: r for r in self.store.q("SELECT * FROM submissions WHERE status='active'")}
        players = []
        for t in self.store.q('SELECT * FROM teams'):
            rec = self.record(t['id'])
            sub = current.get(t['id'])
            hist = [r['rating'] for r in self.store.q(
                'SELECT rating FROM points WHERE team=? ORDER BY seq DESC LIMIT 200', (t['id'],))][::-1]
            ranked = rec['games'] > 0 or t['fixed_rating'] is not None
            players.append({**self.flags(t), 'id': t['id'], 'name': t['name'], 'notes': json.loads(t['notes']),
                            'rating': t['rating'] if ranked else None,
                            'wins': rec['wins'], 'draws': rec['draws'], 'losses': rec['losses'],
                            'games': rec['games'],
                            'activeRecord': self.record(t['id'], sub['id']) if sub else None,
                            'history': hist,
                            'activeSubmissionId': sub['id'] if sub else None,
                            'activeVersion': sub['version'] if sub else None,
                            'provisional': bool(sub) and rec['games'] < PROVISIONAL_GAMES
                            and t['fixed_rating'] is None})
        players.sort(key=lambda p: -(p['rating'] if p['rating'] is not None else -1e9))
        return {'mode': 'live', 'ratingSystem': 'elo', 'ratingK': K, 'players': players,
                'competitionEndsAt': None, 'schedulingOpen': not self.league.paused.is_set()}

    def history(self, q):
        teams = []
        for t in self.store.q('SELECT * FROM teams'):
            pts = [{'at': r['at'], 'rating': r['rating']} for r in self.store.q(
                'SELECT at, rating FROM points WHERE team=? ORDER BY seq', (t['id'],))]
            teams.append({**self.flags(t), 'teamId': t['id'], 'points': downsample(pts, MAX_HISTORY_POINTS)})
        total = self.store.one("SELECT COUNT(*) AS n FROM games WHERE state='done'")['n']
        return {'computedAt': now_ms(), 'games': total, 'ratingK': K, 'teams': teams}

    def matchups(self, q):
        current = None
        if q.get('current') == 'true':
            current = {r['id'] for r in self.store.q("SELECT id FROM submissions WHERE status='active'")}
        cells = {}
        for g in self.store.q("SELECT white, black, white_sub, black_sub, result FROM games WHERE state='done'"):
            if current is not None and not (g['white_sub'] in current and g['black_sub'] in current):
                continue
            if g['white'] == g['black']:
                continue
            for row, col, as_white in ((g['white'], g['black'], True), (g['black'], g['white'], False)):
                c = cells.setdefault((row, col), {'row': row, 'column': col, 'wins': 0, 'losses': 0, 'draws': 0})
                if g['result'] == '1/2-1/2':
                    c['draws'] += 1
                elif (g['result'] == '1-0') == as_white:
                    c['wins'] += 1
                else:
                    c['losses'] += 1
        return list(cells.values())

    def versions(self, team_id, q):
        team = self.team_or_404(team_id)
        try:
            cursor = int(q['cursor']) if q.get('cursor') else None
        except ValueError:
            raise ApiError(400, 'Invalid cursor.')
        subs = [s for s in self.store.submissions(team_id) if s['status'] in ('active', 'validated', 'retired')]
        if cursor is not None:
            subs = [s for s in subs if s['version'] < cursor]
        page = subs[:PAGE]
        out = []
        for s in page:
            rec = self.record(team_id, s['id'])
            out.append({'version': s['version'], 'createdAt': s['created_at'], 'active': s['status'] == 'active',
                        'wins': rec['wins'], 'draws': rec['draws'], 'losses': rec['losses'], 'games': rec['games']})
        more = len(page) == PAGE and len(subs) > PAGE
        return {**self.flags(team), 'teamId': team_id, 'versions': out,
                'nextCursor': page[-1]['version'] if more else None}

    def games(self, q):
        sort, order = q.get('sort', 'played'), q.get('order', 'desc')
        colors, outcome = q.get('colors', 'fixed'), q.get('outcome', 'all')
        if sort not in SORTS or order not in ('asc', 'desc') or colors not in ('fixed', 'any') or outcome not in OUTCOMES:
            raise ApiError(400, 'Unknown sort, order, colors or outcome.')
        try:
            limit = max(1, min(PAGE, int(q.get('limit') or PAGE)))
        except ValueError:
            raise ApiError(400, 'Invalid limit.')
        white_q, black_q = (q.get('white') or '')[:80], (q.get('black') or '')[:80]
        player = q.get('player') or ''
        digest = hashlib.sha256(json.dumps([player, colors, outcome, white_q.strip(), black_q.strip(), sort, order])
                                .encode()).hexdigest()[:16]
        cursor = q.get('cursor')
        teams = {t['id']: t for t in self.store.q('SELECT * FROM teams')}
        current = self.current_versions()
        done = self.store.q("SELECT * FROM games WHERE state='done' ORDER BY done_seq")
        if cursor:
            m = CURSOR.match(cursor)
            if not m or m.group(1) != sort or m.group(2) != order or m.group(5) != digest:
                raise ApiError(400, 'This cursor does not match the search.')
            snapshot, after = int(m.group(3)), int(m.group(4))
        else:
            snapshot, after = (done[-1]['done_seq'] if done else 0), None
        a, b = parse_query_name(white_q), parse_query_name(black_q)

        def matches(g, side, query):
            name, version = query
            return name in teams[g[side]]['name'].lower() and (version is None or
                                                                self.sub_version(g[f'{side}_sub']) == version)

        rows = []
        team_outcome = outcome in ('team-won', 'team-lost')
        blank = not white_q.strip() and not black_q.strip()
        for g in done:
            if g['done_seq'] > snapshot or (player and player not in (g['white'], g['black'])):
                continue
            if team_outcome and (not white_q.strip() or colors != 'any'):
                continue
            fixed = matches(g, 'white', a) and matches(g, 'black', b)
            swapped = colors == 'any' and matches(g, 'black', a) and matches(g, 'white', b)
            if team_outcome:
                won = '1-0' if outcome == 'team-won' else '0-1'
                lost = '0-1' if won == '1-0' else '1-0'
                ok = (fixed and g['result'] == won) or (swapped and g['result'] == lost)
            elif blank and outcome == 'all':
                ok = True
            else:
                ok = (fixed or swapped) and (outcome == 'all' or (outcome == 'white' and g['result'] == '1-0') or
                                             (outcome == 'black' and g['result'] == '0-1') or
                                             (outcome == 'draw' and g['result'] == '1/2-1/2') or
                                             (outcome == 'decisive' and g['result'] in ('1-0', '0-1')))
            if ok:
                rows.append(g)

        def key(g):
            if sort in ('white', 'black'):
                k = (teams[g[sort]]['name'].lower(), self.sub_version(g[f'{sort}_sub']))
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
                raise ApiError(400, 'This cursor does not match the search.')
            start = pos + 1
        page = rows[start:start + limit]
        more = start + limit < len(rows) and page
        result = {'games': [self.game_row(g, teams, current) for g in page],
                  'playing': [self.playing_row(g, teams, current) for g in
                              self.store.q("SELECT * FROM games WHERE state='playing' ORDER BY seq LIMIT 256")],
                  'nextCursor': f'g1.{sort}.{order}.{snapshot}.{page[-1]["done_seq"]}.{digest}' if more else None,
                  'sort': sort, 'order': order,
                  'summary': None if cursor else self.summary(rows, white_q, black_q, a, b, matches)}
        return result

    def summary(self, rows, white_q, black_q, a, b, matches):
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

    def game(self, game_id):
        if not GAME_ID.match(game_id):
            raise ApiError(404, 'Unknown game.')
        g = self.store.one("SELECT * FROM games WHERE id=? AND state='done'", (game_id,))
        replay = read_json(os.path.join(GAMES_DIR, f'{game_id}.json'))
        if g is None or replay is None:
            raise ApiError(404, 'Unknown game.')
        teams = {t['id']: t for t in self.store.q('SELECT * FROM teams WHERE id IN (?, ?)', (g['white'], g['black']))}
        sides = self.side_fields(g, teams, self.current_versions())
        return {**{k: sides[k] for k in ('whiteStaff', 'whiteExternal', 'blackStaff', 'blackExternal')},
                'createdAt': g['created_at'], 'rulesVersion': replay.get('rulesVersion', 'fow-v1'),
                'timeControl': replay['timeControl'], 'id': game_id, 'white': teams[g['white']]['name'],
                'black': teams[g['black']]['name'], 'result': g['result'], 'reason': g['reason'],
                'frames': replay['frames'],
                **{k: sides[k] for k in ('whitePlayerId', 'blackPlayerId', 'whiteVersion', 'blackVersion',
                                         'whiteCurrentVersion', 'blackCurrentVersion')}}

    def game_report(self, g, private, side=None):
        reports = [enrich(r) for r in private.get('studentReports') or [] if side is None or r.get('side') == side]
        warnings = [w for w in private.get('warnings') or [] if side is None or w.get('side') == side]
        protocol = private.get('protocol')
        return {'game': g['id'], 'state': 'completed', 'reports': reports, 'warnings': warnings,
                'message': '' if reports else 'No protocol failure report was recorded for this game.',
                'replayAvailable': g['state'] == 'done',
                'protocol': protocol if isinstance(protocol, dict) else None}

    def diagnostics(self, game_id):
        g = self.store.one('SELECT * FROM games WHERE id=?', (game_id,)) if GAME_ID.match(game_id) else None
        private = read_json(os.path.join(GAMES_DIR, f'{game_id}.private.json')) if g else None
        if g is None or private is None:
            raise ApiError(404, 'This report is unavailable.')
        return self.game_report(g, private)

    # --- team endpoints ---------------------------------------------------------------------------------
    def team_for(self, token):
        team = self.store.team_by_token(token)
        if team is None:
            raise ApiError(401, 'Invalid team token.')
        return team

    def game_logs(self, game_id, token):
        team = self.team_for(token)
        g = self.store.one('SELECT * FROM games WHERE id=?', (game_id,)) if GAME_ID.match(game_id) else None
        if g is None:
            raise ApiError(404, 'This log is unavailable.')
        if team['id'] not in (g['white'], g['black']):
            raise ApiError(403, 'This team did not play in this game.')
        side = 'white' if g['white'] == team['id'] else 'black'
        private = read_json(os.path.join(GAMES_DIR, f'{game_id}.private.json')) or {}
        stderr = (private.get('privateDiagnostics') or {}).get(side)
        warnings = [{'side': side, 'code': 'stderr_limit'} for w in private.get('warnings') or []
                    if w.get('side') == side and w.get('code') == 'stderr_limit']
        return {'available': stderr is not None, 'game': game_id, 'side': side, 'stderr': (stderr or '')[-131072:],
                'team': team['name'], 'warnings': warnings}

    def submission_json(self, s):
        return {'artifactBytes': None, 'artifactSha256': None, 'autoActivate': bool(s['auto_activate']),
                'createdAt': s['created_at'], 'expandedBytes': None, 'id': s['id'], 'reviewedAt': s['activated_at'],
                'runtimeImage': 'local', 'sourceBytes': None, 'sourceRoot': '', 'sourceSha256': s['source_sha256'],
                'stats': self.record(s['team'], s['id']), 'status': s['status'],
                'statusMessage': s['status_message'], 'teamId': s['team'],
                'validationWarnings': json.loads(s['warnings']), 'version': s['version']}

    def submissions(self, token):
        team = self.team_for(token)
        rec = self.record(team['id'])
        return {'competitionEndsAt': None, 'limits': LIMITS,
                'submissions': [self.submission_json(s) for s in self.store.submissions(team['id'])],
                'submissionsOpen': not self.league.paused.is_set(),
                'team': {**self.flags(team), 'id': team['id'], 'name': team['name'], 'notes': json.loads(team['notes'])},
                'teamRating': {'games': rec['games'], 'rating': team['rating'] if rec['games'] else None}}

    def own_submission(self, sub_id, token):
        team = self.team_for(token)
        s = self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,))
        if s is None or s['team'] != team['id']:
            raise ApiError(404, 'Unknown version.')
        return s

    def sub_json(self, sub_id):
        return {'submission': self.submission_json(self.store.one('SELECT * FROM submissions WHERE id=?', (sub_id,)))}

    def upload(self, token, body, content_type, auto_activate):
        team = self.team_for(token)
        pending = self.store.one("SELECT COUNT(*) AS n FROM submissions WHERE team=? AND status IN ('queued', 'building')",
                                 (team['id'],))['n']
        if pending >= LIMITS['maxPending']:
            raise ApiError(429, 'Two builds are already waiting. Cancel one or wait for it to finish.')
        data = parse_upload(body, content_type)
        sub_id, _ = self.league.upload(team['id'], data, auto_activate)
        return self.sub_json(sub_id)

    def activate(self, sub_id, token):
        s = self.own_submission(sub_id, token)
        if not self.store.activate(s['id']):
            raise ApiError(409, 'Only a validated version can be activated.')
        self.league.changed()
        return self.sub_json(sub_id)

    def cancel(self, sub_id, token):
        s = self.own_submission(sub_id, token)
        if not self.league.cancel(s['id']):
            raise ApiError(409, 'Only a queued or building version can be cancelled.')
        return self.sub_json(sub_id)

    def sub_logs(self, sub_id, token):
        s = self.own_submission(sub_id, token)
        return {'logs': s['logs'], 'reports': [enrich(r) for r in json.loads(s['reports'])]}

    def failures(self, sub_id, token, cursor):
        s = self.own_submission(sub_id, token)
        try:
            start = int(cursor) if cursor else 0
        except ValueError:
            raise ApiError(400, 'Invalid cursor.')
        items = []
        for g in self.store.q("SELECT * FROM games WHERE (white_sub=? OR black_sub=?) AND failed_side IS NOT NULL "
                              "AND state IN ('done', 'void') ORDER BY done_seq DESC, seq DESC", (s['id'], s['id'])):
            side = 'white' if g['white_sub'] == s['id'] else 'black'
            if g['failed_side'] == side:
                private = read_json(os.path.join(GAMES_DIR, f'{g["id"]}.private.json')) or {}
                items.append(self.game_report(g, private, side))
        page = items[start:start + PAGE]
        return {'items': page, 'nextCursor': start + PAGE if start + PAGE < len(items) else None}


def parse_upload(body, content_type):
    """The 'file' field of a multipart/form-data upload."""
    if not content_type.startswith('multipart/form-data'):
        raise ApiError(400, 'Upload a ZIP archive as multipart/form-data.')
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b'Content-Type: ' + content_type.encode() + b'\r\n\r\n' + body)
    for part in msg.iter_parts():
        if part.get_param('name', header='content-disposition') == 'file':
            data = part.get_payload(decode=True)
            if data:
                return data
    raise ApiError(400, 'Choose a ZIP archive containing run.sh.')


class Handler(BaseHTTPRequestHandler):
    server_version = 'FowHomeArena/0.1'
    protocol_version = 'HTTP/1.1'
    api: Api = None
    sockets = None  # live-update WebSocket clients (one Event each)

    def log_message(self, fmt, *args):
        pass

    # --- plumbing ---------------------------------------------------------------------------------------
    def send_body(self, status, body, ctype, extra=()):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_body(status, json.dumps(data).encode(), 'application/json', [('Cache-Control', 'no-store')])

    def token(self):
        auth = self.headers.get('Authorization', '')
        return auth[7:].strip() if auth.startswith('Bearer ') else None

    def route(self, method):
        url = urllib.parse.urlsplit(self.path)
        if not url.path.startswith('/api/'):
            return None
        q = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
        parts = [urllib.parse.unquote(p) for p in url.path.split('/')[2:]]
        api = self.api
        if method == 'GET':
            if parts == ['health']:
                return api.health(q)
            if parts == ['leaderboard']:
                return api.leaderboard(q)
            if parts == ['leaderboard', 'history']:
                return api.history(q)
            if parts == ['leaderboard', 'matchups']:
                return api.matchups(q)
            if len(parts) == 3 and parts[0] == 'leaderboard' and parts[2] == 'versions':
                return api.versions(parts[1], q)
            if parts == ['games']:
                return api.games(q)
            if len(parts) == 2 and parts[0] == 'games':
                return api.game(parts[1])
            if len(parts) == 3 and parts[0] == 'games' and parts[2] == 'diagnostics':
                return api.diagnostics(parts[1])
            if len(parts) == 3 and parts[0] == 'games' and parts[2] == 'logs':
                return api.game_logs(parts[1], self.token())
            if parts == ['submissions']:
                return api.submissions(self.token())
            if len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'logs':
                return api.sub_logs(parts[1], self.token())
            if len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'failures':
                return api.failures(parts[1], self.token(), q.get('cursor'))
        if method == 'POST':
            if parts == ['submissions']:
                length = int(self.headers.get('Content-Length') or 0)
                if length > LIMITS['maxZipBytes'] + 1024 * 1024:
                    raise ApiError(413, 'Choose a nonempty .zip file no larger than 128 MiB.')
                body = self.rfile.read(length)
                return api.upload(self.token(), body, self.headers.get('Content-Type', ''),
                                  q.get('autoActivate', 'true') != 'false')
            if len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'activate':
                return api.activate(parts[1], self.token())
            if len(parts) == 3 and parts[0] == 'submissions' and parts[2] == 'cancel':
                return api.cancel(parts[1], self.token())
        raise ApiError(404, 'Not found.')

    def handle_api(self, method):
        try:
            data = self.route(method)
        except ApiError as exc:
            self.send_json(exc.status, {'error': str(exc)})
            return True
        except ValueError as exc:
            self.send_json(400, {'error': str(exc)})
            return True
        if data is None:
            return False
        self.send_json(200, data)
        return True

    def do_GET(self):
        if self.path.split('?')[0] == '/ws':
            return self.websocket()
        if self.handle_api('GET'):
            return
        self.static()

    def do_POST(self):
        if not self.handle_api('POST'):
            self.send_json(404, {'error': 'Not found.'})

    def static(self):
        url = urllib.parse.urlsplit(self.path)
        rel = url.path.lstrip('/')
        if rel.startswith('admin/') or rel == 'admin':
            rel = rel[len('admin/'):] if rel.startswith('admin/') else ''
        rel = rel or 'index.html'
        full = os.path.realpath(os.path.join(WEB, rel))
        if not full.startswith(os.path.realpath(WEB) + os.sep) or not os.path.isfile(full):
            if '.' in os.path.basename(rel):
                self.send_body(404, b'Not found', 'text/plain')
                return
            full = os.path.join(WEB, 'index.html')  # client-side routes
        if full.endswith('index.html'):
            query = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
            if 'api' not in query:
                # the web app connects to the arena named in ?api=; point it at this server
                origin = f'http://{self.headers.get("Host", "127.0.0.1")}'
                sep = '&' if url.query else ''
                target = f'{url.path}?{url.query}{sep}api={urllib.parse.quote(origin, safe="")}'
                self.send_body(302, b'', 'text/plain', [('Location', target)])
                return
        with open(full, 'rb') as f:
            body = f.read()
        ctype = MIME.get(os.path.splitext(full)[1], 'application/octet-stream')
        self.send_body(200, body, ctype, [('Cache-Control', 'no-cache')])

    # --- live updates: a minimal WebSocket that only sends {"type": "invalidate"} --------------------------
    def websocket(self):
        key = self.headers.get('Sec-WebSocket-Key', '')
        if self.headers.get('Upgrade', '').lower() != 'websocket' or not key:
            self.send_body(400, b'WebSocket only', 'text/plain')
            return
        accept = base64.b64encode(hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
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
                    self.ws_frame(0x1, json.dumps({'type': 'invalidate'}).encode())
                if time.time() - last_ping > 25:
                    self.ws_frame(0x9, b'')
                    last_ping = time.time()
                try:
                    data = self.connection.recv(4096)
                except socket.timeout:
                    continue
                if not data or (data[0] & 0x0F) == 0x8:   # closed, or a close frame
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


def make_server(store, league, host='127.0.0.1', port=8790):
    Handler.api = Api(store, league)
    Handler.sockets = set()

    def notify():
        for event in list(Handler.sockets):
            event.set()
    league.listeners.append(notify)
    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), Handler)
