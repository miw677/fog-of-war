#!/usr/bin/env python3
"""Home arena: a local copy of the MIT 6.7980 Fog of War arena (its web app, API, rules, rating and bot sandbox).

    python3 arena/setup_runtime.py            install the course runtime once (Python 3.14.8, torch, g++, rustc, ...)
    python3 arena/arena.py setup              build the players listed in arena/players.json
    python3 arena/arena.py serve              start the league and the web app (http://127.0.0.1:8790/fow/)
          [--port 8790] [--workers N] [--speed-scale S] [--ends-at TIME] [--paused] [--no-rate-limits]
    python3 arena/arena.py token "My team"    create a team for your own uploads and print its token
    python3 arena/arena.py admin-token        print a new staff token for the dashboard (/fow/admin/)
    python3 arena/arena.py retire TEAM        retire a team's active version (it stops playing)
    python3 arena/arena.py status             print the leaderboard
    python3 arena/arena.py check              show what the bot sandbox can enforce on this computer

Bots run like in the course arena: 180+2 clocks, 4 GiB of memory, 64 processes, 2 physical cores per game, no
network, writes only inside a fresh workspace, the opponent paused off-turn. `check` lists any limit this computer
cannot enforce. Uploads run their build.sh inside the same sandbox; still, only run code you trust.
"""
import argparse
import datetime as dt
import os
import signal
import sys
import threading
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import DB_PATH, Store  # noqa: E402


NO_RUNTIME = ('The course runtime is not installed (games need its Python with python-chess). '
              'Install it first: python3 arena/setup_runtime.py')


def parse_time(text):
    """Unix seconds from '1797051599' or an ISO date and time such as '2026-12-18T23:59:59-05:00' (or ...Z)."""
    if text is None:
        return None
    if text.isdigit():
        return int(text)
    if text[-1:] in ('Z', 'z'):                  # Python before 3.11 does not read 'Z'
        text = text[:-1] + '+00:00'
    try:
        when = dt.datetime.fromisoformat(text)
    except ValueError:
        sys.exit(f'Not a time: {text!r}. Use Unix seconds or an ISO date and time such as 2026-12-11T23:59:59-05:00.')
    if when.tzinfo is None:
        when = when.astimezone()   # local time
    return int(when.timestamp())


def app_link(host, port, path=''):
    host = f'[{host}]' if ':' in host and not host.startswith('[') else host
    origin = f'http://{host}:{port}'
    return f'{origin}/fow/{path}?api={urllib.parse.quote(origin, safe="")}'


def make_league(store, args=None):
    from league import League
    if args is None:
        return League(store)
    return League(store, workers=args.workers, base=args.base, increment=args.increment,
                  speed_scale=args.speed_scale, ends_at=parse_time(args.ends_at))


def interrupt(*_):
    raise KeyboardInterrupt          # SIGTERM stops the arena like Ctrl+C


def cmd_setup(args):
    store = Store(DB_PATH)
    league = make_league(store)
    if not league.can_play:
        sys.exit(NO_RUNTIME)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        league.setup_players(validate=args.validate)
    except KeyboardInterrupt:
        print('Stopped. Unfinished builds run again at the next start.', flush=True)
    finally:
        league.sandbox.sweep()


def cmd_serve(args):
    store = Store(DB_PATH)
    league = make_league(store, args)
    if not league.can_play:
        sys.exit(NO_RUNTIME)
    from server import make_server
    httpd = make_server(store, league, args.host, args.port, rate_limits=not args.no_rate_limits)  # fails at once
    host = 'localhost' if args.host in ('0.0.0.0', '::', '[::]') else args.host
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    print(f'Home arena: {app_link(host, args.port)}', flush=True)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        league.setup_players()              # the first start builds every player (the web app is already up)
        if args.paused:
            league.paused.set()
        league.start()
        print(f'Time control {league.base:g}+{league.increment:g}, {league.workers} games at a time.', flush=True)
        print('Press Ctrl+C to stop. Unfinished games are played again at the next start.', flush=True)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    print('Stopping...', flush=True)
    httpd.shutdown()
    league.shutdown()


def cmd_token(args):
    store = Store(DB_PATH)
    team = store.team_by_name(args.name)
    if team is None:
        from admin import team_name_error   # the staff dashboard's rules for team names
        problem = team_name_error(store, args.name)
        if problem:
            sys.exit(problem)
    team_id = team['id'] if team else store.add_team(args.name)
    token = store.set_token(team_id)
    print(f'Team "{args.name}" ({team_id})')
    print(f'Token: {token}')
    print(f'Arena: {app_link("127.0.0.1", args.port, "")}')
    print('Open the Submit tab and sign in with the token. A new token replaces the old one.')


def cmd_admin_token(args):
    store = Store(DB_PATH)
    token = store.set_admin_token()
    print(f'Staff token: {token}')
    print(f'Dashboard: {app_link("127.0.0.1", args.port, "admin/")}')
    print('Sign in on the dashboard with this token. A new token replaces the old one.')


def cmd_retire(args):
    store = Store(DB_PATH)
    team = store.team(args.team) or store.team_by_name(args.team)
    if team is None:
        sys.exit(f'Unknown team: {args.team}')
    sub = store.active_submission(team['id'])
    if sub is None:
        sys.exit(f'{team["name"]} has no active version.')
    import league as league_module
    league_module._reported = True          # no sandbox report for this short command
    make_league(store).retire(sub['id'])
    print(f'Retired {team["name"]} v{sub["version"]}. Its queued games are voided; a game already running '
          f'finishes.')


def cmd_status(args):
    store = Store(DB_PATH)
    rows = store.q("SELECT t.name, t.rating, t.hidden, (SELECT COUNT(*) FROM games g WHERE g.state='done' AND "
                   "(g.white=t.id OR g.black=t.id)) AS games, (SELECT version FROM submissions s WHERE s.team=t.id "
                   "AND s.status='active') AS version FROM teams t ORDER BY t.rating DESC")
    for i, r in enumerate(rows, 1):
        version = f'v{r["version"]}' if r['version'] else '-'
        hidden = '  (hidden)' if r['hidden'] else ''
        print(f'{i:>3}  {r["rating"]:7.1f}  {r["games"]:>5} games  {version:>4}  {r["name"]}{hidden}')
    playing = store.one("SELECT COUNT(*) AS n FROM games WHERE state='playing'")['n']
    print(f'{playing} games in progress')


def cmd_check(args):
    import core
    import sandbox
    print(sandbox.fidelity_report(sandbox.Sandbox(runtime_dir=core.RUNTIME_DIR), sandbox.cpu_slots()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('setup', help='build the players listed in players.json')
    s.add_argument('--validate', action='store_true', help='test each bot against the baseline before it plays')
    s = sub.add_parser('serve', help='start the league and the web app')
    s.add_argument('--host', default='127.0.0.1')
    s.add_argument('--port', type=int, default=8790)
    s.add_argument('--workers', type=int, help='games at a time (default: one per 2 physical cores)')
    s.add_argument('--base', type=float, help='seconds per side (default 180)')
    s.add_argument('--increment', type=float, help='seconds added per move (default 2)')
    s.add_argument('--speed-scale', type=float,
                   help='divide the clock by this factor, e.g. 1.55 on a computer 1.55 times faster than the '
                        'course arena (180+2 becomes 116.1+1.29); validation games are scaled the same way')
    s.add_argument('--ends-at', help='close the competition at this time (Unix seconds or ISO date and time); '
                                     'after it no new games start and uploads are refused')
    s.add_argument('--paused', action='store_true', help='no new pairings or uploads; games already scheduled finish')
    s.add_argument('--no-rate-limits', action='store_true',
                   help="turn off the course arena's request limits (10/s per address, 2/s for game searches)")
    s = sub.add_parser('token', help='create a team (or a new token for it)')
    s.add_argument('name')
    s.add_argument('--port', type=int, default=8790, help='the port of `serve`, for the link')
    s = sub.add_parser('admin-token', help='a new staff token for the dashboard')
    s.add_argument('--port', type=int, default=8790, help='the port of `serve`, for the link')
    s = sub.add_parser('retire', help="retire a team's active version")
    s.add_argument('team', help='team id or name')
    sub.add_parser('status', help='print the leaderboard')
    sub.add_parser('check', help='show what the bot sandbox can enforce on this computer')
    args = parser.parse_args()
    {'setup': cmd_setup, 'serve': cmd_serve, 'token': cmd_token, 'admin-token': cmd_admin_token,
     'retire': cmd_retire, 'status': cmd_status, 'check': cmd_check}[args.cmd](args)


if __name__ == '__main__':
    main()
