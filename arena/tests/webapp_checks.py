"""The web app's own response checks, ported to Python from arena/web/assets/main-x6Rk-ZNa.js.

The app throws away a response that fails one of these checks, so every answer of the home arena must pass them.
Each function returns 'OK' or a short reason. Minified names in the bundle: we, Ee (replay), Jc (playing games),
ol (games page), Kc (games summary), Hf (matchups), Gf (team versions), D (Elo history, in the history chunk).
"""
import math
import re
from datetime import datetime


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def safe_int(v):
    """JavaScript Number.isSafeInteger (JSON numbers such as 3.0 are integers in JavaScript)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return is_int(v) and abs(v) <= 2 ** 53 - 1


def js_int(v):
    if isinstance(v, bool):
        return False
    return is_int(v) or (isinstance(v, float) and v.is_integer())


def parse_date(text):
    try:
        s = text.replace('Z', '+00:00')
        m = re.match(r'^(.*T\d\d:\d\d:\d\d)(\.\d+)?(.*)$', s)
        if m and m.group(2):
            s = m.group(1) + m.group(2)[:7] + m.group(3)
        datetime.fromisoformat(s)
        return True
    except (ValueError, AttributeError):
        return False


def we(e):
    """Player ids, badges and version numbers of a game row."""
    for side in ('white', 'black'):
        pid = e.get(f'{side}PlayerId')
        if not (pid is None or isinstance(pid, str)):
            return False
        for k in (f'{side}Staff', f'{side}External'):
            if k in e and not isinstance(e[k], bool):
                return False
        for k in (f'{side}Version', f'{side}CurrentVersion'):
            v = e.get(k)
            if not (v is None or (js_int(v) and 0 < v <= 4294967295)):
                return False
    return True


BOARD = re.compile(r'^[rnbqkpRNBQKP-]{64}$')
VIEW = re.compile(r'^[rnbqkpRNBQKP?-]{64}$')
UCI = re.compile(r'^[a-h][1-8][a-h][1-8][qrbn]?$')


def Ee(t):
    """A replay (GET /api/games/{id})."""
    if not isinstance(t, dict):
        return 'not an object'
    if not we(t):
        return 'player fields'
    if not all(isinstance(t.get(k), str) for k in ('id', 'white', 'black', 'reason')):
        return 'id/white/black/reason not strings'
    if t.get('result') not in ('1-0', '0-1', '1/2-1/2'):
        return 'result'
    frames = t.get('frames')
    if not isinstance(frames, list) or not frames or len(frames) > 10000:
        return 'frames'
    if 'createdAt' in t and not (isinstance(t['createdAt'], str) and parse_date(t['createdAt'])):
        return 'createdAt'
    if 'rulesVersion' in t and not isinstance(t['rulesVersion'], str):
        return 'rulesVersion'
    if 'timeControl' in t:
        tc = t['timeControl']
        if (not tc or not is_num(tc.get('baseSeconds')) or tc['baseSeconds'] <= 0 or
                not is_num(tc.get('incrementSeconds')) or tc['incrementSeconds'] < 0):
            return 'timeControl'
    for i, f in enumerate(frames):
        if not isinstance(f, dict) or f.get('ply') != i or isinstance(f.get('ply'), bool):
            return f'frame {i}: ply'
        board = f.get('board')
        if not isinstance(board, str) or not BOARD.match(board):
            return f'frame {i}: board'
        if not all(isinstance(f.get(k), str) and VIEW.match(f[k]) for k in ('white', 'black')):
            return f'frame {i}: view'
        clocks = f.get('clocks')
        if not isinstance(clocks, list) or len(clocks) != 2 or not all(is_num(x) and x >= 0 for x in clocks):
            return f'frame {i}: clocks'
        if i == 0:
            if f.get('move', 'MISSING') is not None:
                return 'frame 0: move must be null'
        elif not (isinstance(f.get('move'), str) and UCI.match(f['move'])):
            return f'frame {i}: move'
        if 'san' in f and not (f['san'] is None or isinstance(f['san'], str)):
            return f'frame {i}: san'
        for n, piece in enumerate(board):
            for r, view in enumerate((f['white'], f['black'])):
                if not (view[n] == '?' or view[n] == piece):
                    return f'frame {i}: view {r} square {n} contradicts the board'
                own = re.match(r'^[RNBQKP]$' if r == 0 else r'^[rnbqkp]$', piece)
                if own and view[n] != piece:
                    return f'frame {i}: view {r} hides its own piece on square {n}'
    return 'OK'


def Jc(t):
    """The 'playing' list of a games page."""
    if not isinstance(t, list) or len(t) > 256:
        return 'not a list of at most 256'
    for e in t:
        if not isinstance(e, dict) or e.get('status') != 'playing':
            return 'status'
        if not (isinstance(e.get('id'), str) and re.match(r'^[a-z0-9]{8}$', e['id'])):
            return 'id'
        if not all(isinstance(e.get(k), str) and e[k] for k in ('white', 'black', 'createdAt')):
            return 'strings'
        if not parse_date(e['createdAt']) or not we(e):
            return 'createdAt or player fields'
        if e.get('result', 'X') is not None or e.get('plies', 'X') is not None or e.get('reason') != '':
            return 'result/plies/reason'
    if len({e['id'] for e in t}) != len(t):
        return 'duplicate ids'
    return 'OK'


CURSOR = re.compile(r'^g1\.(white|black|result|plies|played)\.(asc|desc)\.([1-9][0-9]{0,18})\.([1-9][0-9]{0,18})'
                    r'\.([a-f0-9]{16})$')


def ol(page, previous_cursor, sort='played', order='desc', limit=50):
    """A games page (GET /api/games); previous_cursor is the cursor that was sent, or None."""
    o = CURSOR.match(page['nextCursor']) if isinstance(page.get('nextCursor'), str) else None
    s = None if previous_cursor is None else CURSOR.match(previous_cursor)
    cursor_ok = bool(o and o.group(1) == sort and o.group(2) == order and
                     int(o.group(4)) <= int(o.group(3)) <= 9223372036854775807 and
                     (not previous_cursor or (s and s.group(1) == o.group(1) and s.group(2) == o.group(2) and
                                              s.group(3) == o.group(3) and s.group(5) == o.group(5) and
                                              previous_cursor != page.get('nextCursor'))))
    if (not page or page.get('sort') != sort or page.get('order') != order or not isinstance(page.get('games'), list)
            or len(page['games']) > limit):
        return 'top level'
    for e in page['games']:
        if not isinstance(e, dict) or not we(e):
            return 'player fields'
        if not all(isinstance(e.get(k), str) for k in ('id', 'white', 'black', 'reason', 'createdAt')) or not e['id']:
            return 'strings'
        if e.get('result') not in ('1-0', '0-1', '1/2-1/2'):
            return 'result'
        if not js_int(e.get('plies')) or e['plies'] < 0:
            return 'plies'
    if page.get('nextCursor') is not None and (not cursor_ok or len(page['games']) == 0):
        return 'nextCursor'
    return 'OK'


def Kc(e):
    """The summary of a first games page."""
    if e is None:
        return 'OK'

    def nonneg(v):
        return safe_int(v) and v >= 0

    def record(v):
        return bool(v) and all(nonneg(v.get(k)) for k in ('wins', 'losses', 'draws'))

    def team(v):
        return v is None or (record(v) and nonneg(v.get('ambiguous')) and
                             v['wins'] + v['losses'] + v['draws'] + v['ambiguous'] == e['total'])
    if (not nonneg(e.get('total')) or not record(e.get('white')) or
            e['white']['wins'] + e['white']['losses'] + e['white']['draws'] != e['total'] or
            not team(e.get('team1')) or not team(e.get('team2'))):
        return 'summary'
    return 'OK'


def Hf(cells):
    """GET /api/leaderboard/matchups."""
    if not isinstance(cells, list):
        return 'not a list'
    seen = set()
    for c in cells:
        if (not c or not isinstance(c.get('row'), str) or not isinstance(c.get('column'), str) or not c['row'] or
                not c['column'] or c['row'] == c['column']):
            return 'row/column'
        if not all(safe_int(c.get(k)) and c[k] >= 0 for k in ('wins', 'losses', 'draws')):
            return 'counts'
        if (c['row'], c['column']) in seen:
            return 'duplicate cell'
        seen.add((c['row'], c['column']))
    return 'OK'


def Gf(page, team_id, cursor=None):
    """GET /api/leaderboard/{team}/versions."""
    if (not isinstance(page, dict) or page.get('teamId') != team_id or not isinstance(page.get('versions'), list) or
            len(page['versions']) > 50):
        return 'top level'
    below = math.inf if cursor is None else cursor
    for e in page['versions']:
        if not safe_int(e.get('version')) or e['version'] <= 0 or e['version'] >= below:
            return 'version order'
        if not isinstance(e.get('createdAt'), str) or not parse_date(e['createdAt']) or not isinstance(e.get('active'), bool):
            return 'createdAt/active'
        if (not all(safe_int(e.get(k)) and e[k] >= 0 for k in ('wins', 'draws', 'losses', 'games')) or
                e['games'] != e['wins'] + e['draws'] + e['losses']):
            return 'counts'
        below = e['version']
    if page.get('nextCursor') is not None and (len(page['versions']) != 50 or page['nextCursor'] != below):
        return 'nextCursor'
    return 'OK'


def D(e):
    """GET /api/leaderboard/history."""
    teams = e.get('teams') if isinstance(e, dict) else None
    if not isinstance(teams, list):
        return 'teams'
    seen = set()
    for x in teams:
        if (not x or not isinstance(x.get('teamId'), str) or x['teamId'] in seen or not isinstance(x.get('points'), list)
                or len(x['points']) > 602):
            return 'team'
        seen.add(x['teamId'])
        previous = -math.inf
        for p in x['points']:
            if not p or not safe_int(p.get('at')) or p['at'] < previous or not is_num(p.get('rating')):
                return 'point'
            previous = p['at']
    return 'OK'


def health(s):
    return 'OK' if isinstance(s, dict) and s.get('status') == 'ok' and s.get('mode') == 'live' else 'health'
