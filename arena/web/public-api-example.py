#!/usr/bin/env python3
"""Download one completed-game search snapshot, without a token or dependencies.

python3 public-api-example.py --team Uniform --outcome team-lost > games.json
Uses at most one request per second; pages sequentially and backs off on 429/503.
"""
import argparse
import json
import random
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://6s890.lids.mit.edu'


def get_json(url):
    for attempt in range(6):
        # Pace successful pages as well as retries. Do not run parallel downloads.
        time.sleep(1)
        try:
            request = Request(url, headers={'Accept': 'application/json',
                                           'User-Agent': 'FoW-student-example/1.0'})
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 503):
                raise  # Invalid/expired cursor? Restart the whole search, not this page.
            retry = error.headers.get('Retry-After', '1')
            try:
                wait = max(1, int(retry))
            except ValueError:
                wait = 1
            error.close()
        except (URLError, TimeoutError):
            wait = 1
        if attempt == 5:
            raise RuntimeError('API still unavailable; try again later.')
        time.sleep(max(wait, 2 ** attempt) + random.uniform(0, 1))
    raise AssertionError('unreachable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team', default='', help='Team name substring, optionally followed by vN')
    parser.add_argument('--opponent', default='')
    parser.add_argument('--outcome', choices=['white', 'black', 'draw', 'decisive',
                                            'team-won', 'team-lost'])
    args = parser.parse_args()
    if args.outcome and args.outcome.startswith('team-') and not args.team.strip():
        parser.error('Team outcomes require --team')
    query = {'sort': 'played', 'order': 'desc', 'limit': 100, 'colors': 'any'}
    if args.team:
        query['white'] = args.team
    if args.opponent:
        query['black'] = args.opponent
    if args.outcome:
        query['outcome'] = args.outcome
    games, summary = [], None
    while True:
        page = get_json(API + '/api/games?' + urlencode(query))
        if 'cursor' not in query:
            summary = page.get('summary')
        games.extend(page['games'])
        cursor = page['nextCursor']
        if cursor is None:
            break
        query['cursor'] = cursor  # All other filters stay unchanged.
    json.dump({'summary': summary, 'games': games}, sys.stdout, indent=2)
    print()


if __name__ == '__main__':
    main()
