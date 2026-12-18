# Home arena

A local copy of the MIT 6.7980 Fog of War arena. It uses the course arena's own web app, the same JSON API, the course referee (the same rules) and the same rating rules. Bots from this museum play rated games against each other, and you can upload a new bot from the web page, just like in the course arena.

## Start it

You need Python 3 with the course runtime's packages (`chess==1.11.2`, `numpy`, `onnxruntime`) and `g++`. Bots run with the same Python as the arena.

```sh
python3 arena/arena.py serve
```

Then open http://127.0.0.1:8790/ in a browser. The page connects to this local arena by itself. In the web app's connect dialog, do not press "Use default arena": that button connects to the course server.

The first start builds every enabled player once. The two Stockfish versions take about 2 minutes each. Press Ctrl+C to stop. Unfinished games are played again at the next start.

The web app accepts a plain-HTTP arena only at `localhost` or `127.0.0.1`. To watch the arena from another computer, forward the port over SSH: run `ssh -L 8790:127.0.0.1:8790 <arena computer>` there, then open http://127.0.0.1:8790/ on that computer.

Options of `serve`:
- `--workers 2`: games played at the same time. One game uses about 2 CPU cores.
- `--base 180 --increment 2`: the clock. The course arena used 180 s + 2 s per move. Use a faster clock, such as `--base 60 --increment 1`, for quick experiments. Results at another clock are not comparable with the course arena's.
- `--paused`: show the web app without starting new games.
- `--port 8790`, `--host 127.0.0.1`.

`python3 arena/arena.py status` prints the leaderboard in the terminal.

## Players

`players.json` lists the teams. By default, these 14 play:
- the course baseline (`baseline.py`, fixed at 1000 Elo);
- a champion imitation (a network trained to copy the course arena's #1 team from its public games);
- the 12 museum versions that played in the course arena.

Every other museum version is listed with `"enabled": false`. Set it to `true` and restart to add it. A team keeps its rating and games across restarts.

## Upload your own bot

```sh
python3 arena/arena.py token "My team"
```

This creates a team and prints its token and a team link. Open the link to sign in directly, or open Submit and enter the token. Then upload a ZIP with `run.sh` at its root, as for the course arena. The arena builds it (`build.sh`, 5-minute limit) and tests it against the baseline in both colours. Then it activates the version, unless you unchecked automatic activation. From then on, it plays rated games. The same limits apply: a ZIP of at most 128 MiB, 512 MiB expanded, 10,000 entries, no symlinks.

## Rules and ratings

- Every team starts at 1500 Elo. Each rated game moves a rating by at most K = 8. The baseline stays at 1000.
- Matchmaking picks the first team uniformly at random, then prefers opponents with a similar rating. Each pair plays both colours.
- Games use the course referee (`referee.py`): Fog of War rules, a win by capturing the king, draws by threefold repetition or the 50-move rule, and a 1000-ply limit.
- Test games of uploads are not rated.

## Differences from the course arena

- **No sandbox.** Bots run as normal processes on your computer, without the 2-core and 4 GiB limits. Run only code you trust. The server listens on 127.0.0.1 only.
- **Validation** checks crashes, illegal moves and protocol errors. A time loss gives a warning, as in the course arena. Memory limits are not checked.
- The opponent is not paused during your turn.
- The staff dashboard (`/admin/`) is not supported.

## Files

| Path | What it is |
|---|---|
| `arena.py` | Command line: `setup`, `serve`, `token`, `status` |
| `server.py` | Web server: the web app and the JSON API |
| `league.py` | Players, builds, validation, matchmaking and games |
| `core.py` | Storage (SQLite), Elo, helpers |
| `players.json` | The teams and the default clock |
| `referee.py` | The course referee, unchanged |
| `starter/baseline/` | The course baseline bot, from the starter kit |
| `players/champion_imitation/` | The champion imitation bot |
| `web/` | The course arena's web app, unchanged (the course staff allowed us to reuse it). It is served from the same origin as the API. It includes the starter kit ZIP, the API page with its schema and example, and the piece images (Cburnett, GPL-2.0-or-later; see `web/pieces/credits.txt`). The two font files are not included, so the page uses the browser's fonts. |
| `data/` | Created at the first start: database, replays, builds and uploads. It is not tracked by git. |
