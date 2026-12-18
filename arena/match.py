#!/usr/bin/env python3
"""Home arena: one game in the sandbox, played as the course arena plays it. league.py runs this in a subprocess.

    python3 arena/match.py --white DIR --black DIR [--base 180] [--increment 2] [--slot 0] [--memory 4G] --out FILE
    python3 arena/match.py --spec FILE          (the league's way: one JSON file with every setting)

DIR is a built bot (run.sh at its root). The course referee (referee.py, unchanged) plays the game through its
sandbox hooks: ready_files (sandbox setup within 10 s), 15 s for "ready" and turn_control_factory (a bot is frozen
outside its turn). Each bot runs in its own sandbox (sandbox.py) on the game's CPU slot; this process is pinned to
the same slot. The output is the referee's replay plus "publicReason" (the reason as the course arena shows it),
"oom" (kernel-confirmed OOM kills per side) and "sandbox" (the features in effect).

SIGINT or SIGTERM stops the game: the bots and their files are cleaned up and no output is written (exit code 130).
It runs with the course runtime's Python (it has python-chess); started with another Python, it restarts itself
with that one.
"""
import argparse
import json
import os
import secrets
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import chess  # noqa: E402,F401  (the referee needs python-chess, which the course runtime has)
except ImportError:
    import core  # noqa: E402
    import sandbox as _sandbox  # noqa: E402
    _python = _sandbox.load_runtime(core.RUNTIME_DIR)['python']
    if os.environ.get('FOW_MATCH_REEXEC') or os.path.abspath(_python) == os.path.abspath(sys.executable):
        sys.exit('python-chess is missing: install the course runtime with python3 arena/setup_runtime.py')
    os.environ['FOW_MATCH_REEXEC'] = '1'
    os.execv(_python, [_python, os.path.abspath(__file__), *sys.argv[1:]])
import referee  # noqa: E402  (the course referee, unchanged)
import sandbox  # noqa: E402
from sandbox import public_reason  # noqa: E402,F401  (kept here for callers of match.py)

MAX_PLIES = 1000             # the course arena: games that reach 1,000 plies end as rated draws


def play(spec):
    """Play one game described by `spec` (see main()) and return the replay with the arena's extra fields."""
    box = sandbox.Sandbox.from_spec(spec['sandbox'])
    sandbox.become_subreaper()          # orphans of the bots stay below this process (see kill_descendants)
    cpus = spec.get('cpus')
    if cpus and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, cpus)
    game_id = spec.get('game') or secrets.token_hex(4)
    run = box.run(spec.get('run') or game_id + secrets.token_hex(2), spec.get('worker', 'cli'), cpus)
    argv, ready = {}, {}
    replay = None
    try:
        for side in ('white', 'black'):
            argv[side], ready[side] = run.command(side, spec[side]['bundle'], ['bash', 'run.sh'])
        replay = referee.run_match(argv['white'], argv['black'], spec['base'], spec['increment'], game_id,
                                   spec['white'].get('name', 'White'), spec['black'].get('name', 'Black'),
                                   max_plies=spec.get('max_plies', MAX_PLIES),
                                   ready_files=[ready['white'], ready['black']],
                                   startup_timeout=sandbox.SETUP_SECONDS,
                                   initialization_timeout=sandbox.INIT_SECONDS,
                                   turn_control_factory=run.control)
    finally:
        oom = run.finish()
        sandbox.kill_descendants()      # without systemd, processes that left the bot's process group
    failed = replay.get('failedSide')
    confirmed = bool(failed and oom.get(failed))
    if confirmed:
        for report in replay.get('studentReports') or []:
            if report.get('side') == failed:
                report['code'] = 'memory_limit'
    replay['publicReason'] = public_reason(replay['reason'], confirmed)
    replay['oom'] = {side: bool(oom.get(side)) for side in ('white', 'black')}
    replay['sandbox'] = box.summary()
    return replay


def _stop(signum, frame):
    # one interrupt is enough: ignore further ones so that the cleanup can finish
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', help='JSON: game, run, worker, white/black {bundle, name}, base, increment, '
                                   'max_plies, cpus, sandbox (Sandbox.spec()), output')
    ap.add_argument('--white', help='built bot folder')
    ap.add_argument('--black', help='built bot folder')
    ap.add_argument('--white-name', default='White')
    ap.add_argument('--black-name', default='Black')
    ap.add_argument('--base', type=float, default=180)
    ap.add_argument('--increment', type=float, default=2)
    ap.add_argument('--slot', type=int, default=0, help='CPU slot (0 = the first 2 physical cores)')
    ap.add_argument('--memory', default=sandbox.MEMORY_MAX, help='memory limit per bot (default 4G)')
    ap.add_argument('--out', help='replay file')
    args = ap.parse_args()
    if args.spec:
        with open(args.spec) as f:
            spec = json.load(f)
    else:
        if not (args.white and args.black and args.out):
            ap.error('give --spec, or --white, --black and --out')
        import core
        sandbox.sweep_dead_cli(core.RUNTIME_DIR)        # what killed command-line games left behind
        box = sandbox.Sandbox(runtime_dir=core.RUNTIME_DIR, instance=f'cli{os.getpid()}', memory=args.memory)
        slots = sandbox.cpu_slots()
        print(sandbox.fidelity_report(box, slots, 1), file=sys.stderr)
        spec = {'white': {'bundle': os.path.abspath(args.white), 'name': args.white_name},
                'black': {'bundle': os.path.abspath(args.black), 'name': args.black_name},
                'base': args.base, 'increment': args.increment, 'cpus': slots[args.slot % len(slots)],
                'sandbox': box.spec(), 'output': os.path.abspath(args.out)}
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    started = time.monotonic()
    try:
        replay = play(spec)
    except KeyboardInterrupt:
        return 130
    finally:
        if not args.spec:                         # nothing else runs under the command line's slices
            sandbox.Sandbox.from_spec(spec['sandbox']).release('cli')
    out = spec['output']
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + '.part', 'w') as f:
        json.dump(replay, f)
    os.replace(out + '.part', out)
    if not args.spec:
        print(f'{replay["result"]} {replay["publicReason"]} ({replay["reason"]}); {len(replay["frames"]) - 1} plies; '
              f'failed side {replay.get("failedSide")}; OOM {replay["oom"]}; {time.monotonic() - started:.1f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
