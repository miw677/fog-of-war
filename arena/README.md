# Home arena

A local copy of the MIT 6.7980 Fog of War arena, as it was in December 2026. It has:

- the course arena's own web app, unchanged (the course staff allowed us to reuse it), including the staff dashboard;
- the same JSON API: the same fields in the same order, the same error texts, headers, paging and rate limits;
- the course referee (`referee.py`, unchanged), the same Elo rules and the same matchmaking;
- the same runtime for bots (Python 3.14.8, PyTorch, JAX, ONNX Runtime with its C++ SDK, g++ 12, Rust 1.85.1) and
  the same limits: 180+2 clocks, 4 GiB of memory, 64 processes, 2 physical cores per game, no network, a fresh
  workspace for every game, and the opponent paused during your turn;
- our bots from this museum as players, plus the course baseline and an imitation of the course's #1 team.

You can watch games, upload new bots from the web page (or with the API), read their build and test logs, and use the
staff dashboard, just like in the course arena.

## Start it on a new computer

You need Linux on x86_64, Python 3.8 or newer, gcc and g++ (version 12, as in the course, if you can; six of the
default players and the C++ and Rust starters need them), internet access for the first setup, about 8 GiB of RAM
per game played at a time plus 2 GiB (the default number of games at a time follows the CPU and the memory), and
about 4 GB of disk space (the runtime 2.3-2.5 GB, a package download cache in
~/.cache, the 0.4 GB clone, builds and replays).

```sh
git clone https://github.com/miw677/fog-of-war.git
cd fog-of-war
python3 arena/setup_runtime.py      # once: the course runtime, into arena/data/runtime (about 2.5 GB, 4-15 minutes)
python3 arena/arena.py check        # optional: what the bot sandbox can enforce on this computer
python3 arena/arena.py serve
```

Then open the link that `serve` prints, http://127.0.0.1:8790/fow/?api=http%3A%2F%2F127.0.0.1%3A8790 (opening
http://127.0.0.1:8790/ also works). The first start builds every enabled player once; the two Stockfish versions take
about 2 minutes each. Press Ctrl+C to stop. Unfinished games are played again at the next start. Everything the arena
stores goes to `arena/data/` (not tracked by git). Delete that folder to start over; `setup_runtime.py` reinstalls
the runtime.

The web app accepts a plain-HTTP arena only on its own address and only at `localhost`, `127.0.0.1` or `[::1]`. To
watch from another computer, forward the port over SSH: run `ssh -L 8790:127.0.0.1:8790 <arena computer>` there, then
open the same link on that computer.
In the web app's connect dialog, do not press "Use default arena": that button connects to the course server. Likewise,
the API page (`/fow/api.html`) and its Python example use the course server's address (`https://6s890.lids.mit.edu`):
for the home arena use `http://127.0.0.1:8790` instead (change the `API` line of the example).

Options of `serve`:
- `--workers N`: games at the same time. The default is one game per 2 physical cores, as in the course arena.
- `--speed-scale S`: divide the clock by S. This computer may be faster than the course arena's: then the same bot
  thinks deeper in the same time. With `--speed-scale 1.55`, 180+2 becomes 116.1+1.29. Validation games are scaled
  the same way. The default is no scaling.
- `--ends-at TIME`: close the competition at a time (Unix seconds, or an ISO date such as `2026-12-11T23:59:59-05:00`).
  The web app then shows a countdown; after the time no new pairings start (games already scheduled finish, as the
  web app says), uploads are refused and the app shows its final screen. The course arena closed at 1797051599
  (2026-12-11 23:59:59 in Boston).
- `--base 180 --increment 2`: another clock (results are then not comparable with the course arena's).
- `--paused`: no new pairings and no uploads (games already scheduled finish, as the web app says).
- `--no-rate-limits`: turn off the course arena's request limits (10 requests per second per address, 2 per second
  for game searches, Elo history and protocol reports).
- `--port 8790`, `--host 127.0.0.1` (also `::1`).

Other commands:
- `python3 arena/arena.py status` prints the leaderboard.
- `python3 arena/arena.py retire TEAM` retires a team's active version.
- `python3 arena/match.py --white DIR --black DIR --out game.json` plays one game between two built bots in the
  sandbox, without the arena (for example `arena/data/bots/<team id>/v1`).
- `python3 -m unittest discover -s arena/tests` runs the tests (about 2 minutes; they play real games in the
  sandbox).

## Players

`players.json` lists the teams. By default, these 14 play:
- the course baseline (`baseline.py`, fixed at 1000 Elo);
- a champion imitation (a network trained to copy the course arena's #1 team from its public games);
- the 12 museum versions that played in the course arena.

Every other museum version is listed with `"enabled": false`. Set it to `true` and restart to add it; set it back to
`false` (or remove it) and restart to take it out of play (it is hidden, and shown again when enabled again). A team
keeps its rating and games across restarts. A player whose build failed (for example before g++ was installed) is
built again at the next start.

## Upload your own bot

```sh
python3 arena/arena.py token "My team"
```

This creates a team and prints its token. Open the web app, choose **Submit a bot** and sign in with the token. Then
upload a ZIP with `run.sh` at its root, as for the course arena (the course starter kit is under **Rules**, and in
`web/starter/starter.zip`). The arena builds it (`build.sh`, offline, 5 minutes at most) in the sandbox and plays one
validation game against the baseline with each colour. Then it activates the version, unless you turned off automatic
activation. From then on, it plays rated games. The course limits apply: a ZIP of at most 128 MiB, 512 MiB expanded,
10,000 entries, no symlinks, at most 2 uploads waiting, at least 30 seconds between uploads and 100 versions per team.

## Staff dashboard

```sh
python3 arena/arena.py admin-token
```

This prints a staff token and the dashboard link (`/fow/admin/`). The dashboard shows the arena's status, teams
(create, edit, hide, new tokens), uploads (and their ZIPs), games per team pair, the job queue with logs, security
concerns, the request log and request timings, as in the course arena.

## Rules and ratings

- Every team starts at 1500 Elo. Each rated game moves a rating by at most K = 8. The baseline stays at 1000.
- Matchmaking picks the first team uniformly at random, then an opponent with weight exp(-(d/400)^2) + 0.05, where d
  is the rating difference (fitted on 3,670 games of the course arena). Each pair plays both colours.
- Games use the course referee: Fog of War rules, a win by capturing the king, draws by threefold repetition or the
  50-move rule, and a 1000-ply limit. Validation games are not rated.

## How bots run

Each bot runs in a sandbox like the course arena's:

| Course arena | Home arena |
|---|---|
| 4 GiB of memory per bot, no swap; an out-of-memory kill loses with "Memory limit exceeded" | the same, with a systemd user scope per bot (the kernel's OOM report decides) |
| 64 processes per bot | the same (systemd `TasksMax`) |
| 2 physical cores / 4 hardware threads per game, shared by both bots; other games use other cores | the same: each game is placed on 2 physical cores of this computer, and each bot gets at most that much CPU time (systemd `CPUQuota`) |
| the opponent is paused during your turn | the same (cgroup freezer) |
| no network | the same (a network namespace) |
| a bot cannot signal or see other processes' memory | the same (a PID namespace and Landlock) |
| writes only to the workspace and `/tmp`, fresh for every game; the rest is the runtime image | the same (Landlock; a fresh workspace in RAM, in `/run/user/<uid>`, where other bots cannot reach it); a bot reads only the system folders, the runtime and its workspace, never the arena's data, other bots or your files |
| a clean environment; OpenMP, OpenBLAS and MKL default to one thread | the same |
| 10 s to start the sandbox, 15 s from the first message to `ready` | the same (the referee's own hooks) |
| builds run in the same sandbox, offline, 5 minutes at most | the same |

`python3 arena/arena.py check` shows which of these this computer supports. A computer without systemd user sessions,
unprivileged user namespaces or Landlock still runs the arena, with the missing limits left out; `check` lists them.
Stopping the arena (Ctrl+C) stops every bot and deletes its files; if the arena is killed instead, the next start
cleans up what it left.

## Differences from the course arena

- The web app is served from this computer, at `/fow/` like on the course site; the API and the live-update socket
  share its address. `/index.html` is a small stand-in for the course's home page.
- `/tmp` and `/dev/shm` are this computer's own, shared by all bots, and not emptied after a game (the course arena
  gave every bot a private `/tmp` of 128 MiB in RAM). The workspace is still fresh for every game, and each bot's
  `TMPDIR` is a private folder in it. Without root, Linux does not let us give each bot its own `/tmp`. On many
  computers `/tmp` is on disk, so files a bot writes there do not count toward its memory.
- The course arena ran bots in gVisor; here they run on this computer's kernel. Programs that ask the system for the
  number of CPUs may see all of them (Python sees the 4 of its slot). A bot could move itself to other cores, but it
  still gets at most its slot's CPU time.
- **Not a security boundary.** Bots run as your user. The sandbox gives normal bots the course arena's limits, but a
  deliberately malicious bot could still talk to your user's own services (such as the session bus in
  `/run/user/<uid>`, and through it start programs outside the sandbox), see other processes' command lines in
  `/proc`, or change the permissions of your files.
  The course arena used gVisor against that; without root, Linux has no full replacement. Only run bots you trust.
- This computer's CPU speed differs from the course arena's; see `--speed-scale`.
- Some texts are our own wording, because the course arena's are not public: the messages for refused uploads and
  failed builds, "Retired by staff.", and the titles and hints of failure reports other than "Bot stopped
  responding".
- The course arena's private parts (its server, staff tools beyond the dashboard, server logs) are not in this copy.

## Files

| Path | What it is |
|---|---|
| `arena.py` | Command line: `serve`, `setup`, `token`, `admin-token`, `retire`, `status`, `check` |
| `setup_runtime.py` | Installs the course runtime into `data/runtime` |
| `server.py` | Web server: the web app, the JSON API and the live-update socket |
| `admin.py` | The staff dashboard's API |
| `league.py` | Players, uploads, builds, validation, matchmaking and games |
| `sandbox.py`, `match.py` | Running bots and builds in the sandbox; one game per process |
| `core.py` | Storage (SQLite), Elo, helpers |
| `players.json` | The teams and the default clock |
| `referee.py` | The course referee, unchanged |
| `starter/baseline/` | The course baseline bot, from the starter kit |
| `players/champion_imitation/` | The champion imitation bot |
| `web/` | The course arena's web app, unchanged, with the starter kit ZIP, the API page with its schema and example, the piece images (Cburnett, GPL-2.0-or-later; see `web/pieces/credits.txt`) and the Source Sans 3 fonts (SIL Open Font License; see `web/fonts/OFL.txt`) |
| `course/index.html` | A small stand-in for the course's home page |
| `tests/` | Tests of the API, the dashboard and the sandbox |
| `data/` | Created at the first start: runtime, database, replays, builds and uploads. Not tracked by git |
