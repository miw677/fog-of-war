#!/usr/bin/env python3
"""Home arena: a local copy of the MIT 6.7980 Fog of War arena (its web app, API, rules and rating).

    python3 arena/arena.py setup              build the players listed in arena/players.json
    python3 arena/arena.py serve              start the league and the web app (http://127.0.0.1:8790)
          [--port 8790] [--workers 2] [--base 180] [--increment 2] [--paused]
    python3 arena/arena.py token "My team"    create a team for your own uploads and print its token
    python3 arena/arena.py status             print the leaderboard

Use a Python that has chess==1.11.2, numpy and onnxruntime (the course runtime); bots start with it.
Bots run as normal processes on this computer (no sandbox): only run code you trust.
"""
import argparse
import os
import signal
import sys
import threading
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import DB_PATH, Store  # noqa: E402
from league import League  # noqa: E402


def cmd_setup(args):
    store = Store(DB_PATH)
    League(store).setup_players(validate=args.validate)


def cmd_serve(args):
    store = Store(DB_PATH)
    league = League(store, workers=args.workers, base=args.base, increment=args.increment)
    league.setup_players()
    if args.paused:
        league.paused.set()
    from server import make_server
    httpd = make_server(store, league, args.host, args.port)
    league.start()
    url = f'http://{args.host}:{args.port}/'
    print(f'Home arena: {url}  (time control {league.base:g}+{league.increment:g}, {league.workers} games at a time)')
    print('Press Ctrl+C to stop. Unfinished games are played again at the next start.')
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    print('Stopping...')
    httpd.shutdown()
    league.shutdown()


def cmd_token(args):
    store = Store(DB_PATH)
    team = store.team_by_name(args.name)
    team_id = team['id'] if team else store.add_team(args.name)
    token = store.set_token(team_id)
    origin = f'http://127.0.0.1:{args.port}'
    print(f'Team "{args.name}" ({team_id})')
    print(f'Token: {token}')
    print(f'Team link: {origin}/?api={urllib.parse.quote(origin, safe="")}#token={token}')
    print('Open the link (or sign in on the Submit page with the token). A new token replaces the old one.')


def cmd_status(args):
    store = Store(DB_PATH)
    rows = store.q("SELECT t.name, t.rating, (SELECT COUNT(*) FROM games g WHERE g.state='done' AND "
                   "(g.white=t.id OR g.black=t.id)) AS games, (SELECT version FROM submissions s WHERE s.team=t.id "
                   "AND s.status='active') AS version FROM teams t ORDER BY t.rating DESC")
    for i, r in enumerate(rows, 1):
        version = f'v{r["version"]}' if r['version'] else '-'
        print(f'{i:>3}  {r["rating"]:7.1f}  {r["games"]:>5} games  {version:>4}  {r["name"]}')
    playing = store.one("SELECT COUNT(*) AS n FROM games WHERE state='playing'")['n']
    print(f'{playing} games in progress')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('setup')
    s.add_argument('--validate', action='store_true', help='test each bot against the baseline before it plays')
    s = sub.add_parser('serve')
    s.add_argument('--host', default='127.0.0.1')
    s.add_argument('--port', type=int, default=8790)
    s.add_argument('--workers', type=int)
    s.add_argument('--base', type=float, help='seconds per side (default from players.json: 180)')
    s.add_argument('--increment', type=float, help='seconds added per move (default 2)')
    s.add_argument('--paused', action='store_true', help='serve the web app without starting new games')
    s = sub.add_parser('token')
    s.add_argument('name')
    s.add_argument('--port', type=int, default=8790, help='the port of `serve`, for the team link')
    sub.add_parser('status')
    args = parser.parse_args()
    {'setup': cmd_setup, 'serve': cmd_serve, 'token': cmd_token, 'status': cmd_status}[args.cmd](args)


if __name__ == '__main__':
    main()
