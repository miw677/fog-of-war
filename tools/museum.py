#!/usr/bin/env python3
"""The bot museum: every version of Justin's Fog of War chess bot, one folder per version.

Each folder versions/justin_vNN is copied from the development repo (bots/safe_vNN at a
committed state). If the version was packed for the arena, its run.sh is replaced by the
packed one, which carries the arena settings; every other file must then match the ZIP byte
for byte. Chinese comments, docstrings and messages are translated line by line with a table
kept outside this repo (the repo is English only); a translated Python file must keep the same
syntax tree once strings are masked. museum.json keeps one record per version, and README.md's
timeline table is rebuilt from it.

A version whose folder was never committed can be copied from its working folder (--dir; build
products such as __pycache__, *.pyc, *.so and *.o are left out). Files that exist only in the
arena ZIP, such as a large engine network, can be included with --zip-extra.

Usage (run from the museum repo):
  python3 tools/museum.py add --dev ~/FogOfWar --num 36 --date 2026-11-29T05:40:00-05:00 \\
      --idea "v35 + ..." --test "..." --verdict "..." [--arena "..."] \\
      [--zip ~/FogOfWar/bots/safe_v36.zip [--zip-extra]] [--src bots/safe_v36] [--dir] \\
      [--commit <dev commit>] [--patch logs/x.patch --src bots/<parent>]
      [--trailer TEXT] [--no-commit]
  python3 tools/museum.py set --num 35 [--idea ...] [--test ...] [--verdict ...] [--arena ...]
                                            change a record and rebuild the README timeline
  python3 tools/museum.py render            rebuild the README timeline from museum.json
  python3 tools/museum.py check --dev ~/FogOfWar
                                            every folder still matches its source (and ZIP)
"""
import argparse
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'museum.json')
README = os.path.join(ROOT, 'README.md')
START, END = '<!-- TIMELINE START -->', '<!-- TIMELINE END -->'
# Chinese characters and full-width punctuation: nothing in this repo may contain them (English only)
CJK = re.compile('[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]')
DEFAULT_TABLE = os.path.expanduser('~/FogOfWar/github/translations/zh_en_lines.json')


def load_table(path):
    """The line table {original line: English line} (kept outside this repo)."""
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def translate(files, table):
    """Replace every line that has Chinese text by its English line; return (files, missing lines)."""
    out, missing = {}, []
    for rel, data in files.items():
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            out[rel] = data
            continue
        if not CJK.search(text):
            out[rel] = data
            continue
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if CJK.search(line):
                if line in table:
                    lines[i] = table[line]
                else:
                    missing.append(line)
        out[rel] = '\n'.join(lines).encode('utf-8')
    return out, missing


def _masked(tree):
    class Mask(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                return ast.copy_location(ast.Constant(value='<str>'), node)
            return node
    return ast.dump(Mask().visit(tree))


def _strings(tree):
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def py_equivalent(old, new):
    """None if the two Python sources differ only in comments and in strings that had Chinese text."""
    try:
        if _masked(ast.parse(old)) != _masked(ast.parse(new)):
            return 'the code differs'
    except SyntaxError as exc:
        return f'syntax error: {exc}'
    a, b = _strings(ast.parse(old)), _strings(ast.parse(new))
    if len(a) != len(b):
        return 'a different number of strings'
    for x, y in zip(a, b):
        if x != y and not CJK.search(x):
            return f'a string without Chinese text changed: {x[:60]!r}'
    return None


def translate_checked(files, table, what):
    """translate(), then stop if anything is left untranslated or a Python file's code changed."""
    out, missing = translate(files, table)
    if missing:
        path = os.path.join(os.path.dirname(DEFAULT_TABLE), 'missing.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(sorted(set(missing)), f, ensure_ascii=False, indent=1)
        raise SystemExit(f'STOP: {what}: {len(set(missing))} Chinese lines have no translation; listed in {path}')
    for rel in out:
        if out[rel] != files[rel] and rel.endswith('.py'):
            problem = py_equivalent(files[rel].decode('utf-8'), out[rel].decode('utf-8'))
            if problem:
                raise SystemExit(f'STOP: {what}/{rel}: the translation changed more than text: {problem}')
        try:
            if CJK.search(out[rel].decode('utf-8')):
                raise SystemExit(f'STOP: {what}/{rel} still has Chinese text')
        except UnicodeDecodeError:
            pass
    return out


def name_of(num):
    return f'justin_v{num:02d}'


def git(dev, *args, binary=False):
    # read-only use of the development repository: --no-optional-locks keeps even `git status` from
    # rewriting its index
    out = subprocess.run(['git', '--no-optional-locks', '-C', dev, *args], capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load():
    if not os.path.exists(DATA):
        return {'versions': []}
    with open(DATA, encoding='utf-8') as f:
        return json.load(f)


def save(data):
    data['versions'].sort(key=lambda v: v['num'])
    with open(DATA, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def source_files(dev, commit, src):
    """{relative path: bytes} of the folder src at commit (tracked files only)."""
    raw = git(dev, 'archive', '--format=tar', f'{commit}:{src}', binary=True)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                files[member.name] = tar.extractfile(member).read()
            elif not member.isdir():
                raise SystemExit(f'STOP: {src}/{member.name} is not a plain file')
    return files


BUILD_PRODUCTS = ('.pyc', '.so', '.o')


def folder_files(path):
    """{relative path: bytes} of a working folder on disk, without build products."""
    files = {}
    for base, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            if n.endswith(BUILD_PRODUCTS):
                continue
            full = os.path.join(base, n)
            if os.path.islink(full) or not os.path.isfile(full):
                raise SystemExit(f'STOP: {full} is not a plain file')
            with open(full, 'rb') as f:
                files[os.path.relpath(full, path)] = f.read()
    return files


def zip_files(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        prefixes = {n.split('/')[0] for n in names}
        strip = ''
        if all('/' in n for n in names) and len(prefixes) == 1:  # one enclosing folder
            strip = prefixes.pop() + '/'
        return {n[len(strip):]: z.read(n) for n in names}


def apply_zip(files, zpath, extra=False):
    """Check that the ZIP equals the source apart from run.sh; return the files with its run.sh.
    With extra, files that exist only in the ZIP are added too (else they stop the copy)."""
    packed = zip_files(zpath)
    only = sorted(n for n in packed if n not in files)
    problems = [] if extra else [f'only in the ZIP: {n}' for n in only]
    problems += [f'differs: {n}' for n in packed if n in files and n != 'run.sh' and packed[n] != files[n]]
    if 'run.sh' not in packed:
        problems.append('the ZIP has no run.sh')
    if problems:
        raise SystemExit('STOP: the ZIP does not match the source folder:\n  ' + '\n  '.join(problems))
    out = dict(files)
    out['run.sh'] = packed['run.sh']
    for n in only:
        out[n] = packed[n]
    return out


def apply_patch(files, patch_path, strip):
    """The files after applying a saved unified diff (used for a version whose folder was deleted)."""
    with tempfile.TemporaryDirectory() as tmp:
        write_folder(tmp, files)
        subprocess.run(['patch', f'-p{strip}', '--no-backup-if-mismatch', '--forward', '-s', '-i',
                        os.path.abspath(patch_path)], cwd=tmp, check=True)
        out = {}
        for base, _, names in os.walk(tmp):
            for n in names:
                path = os.path.join(base, n)
                with open(path, 'rb') as f:
                    out[os.path.relpath(path, tmp)] = f.read()
        return out


def write_folder(dest, files):
    for rel, data in sorted(files.items()):
        path = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)
        if rel.endswith('.sh'):
            os.chmod(path, 0o755)


def cell(text):
    return (text or '').replace('|', '\\|').replace('\n', ' ')


def render():
    data = load()
    rows = ['| Version | Date | Idea | Local test | Verdict / arena |', '|---|---|---|---|---|']
    for v in data['versions']:
        verdict = v.get('verdict', '')
        if v.get('arena'):
            verdict = f"{verdict}; arena: {v['arena']}" if verdict else f"arena: {v['arena']}"
        rows.append(f"| [{v['name']}](versions/{v['name']}) | {v['date'][:10]} | {cell(v.get('idea'))} | "
                    f"{cell(v.get('test'))} | {cell(verdict)} |")
    table = '\n'.join(rows)
    with open(README, encoding='utf-8') as f:
        text = f.read()
    if START not in text or END not in text:
        raise SystemExit(f'STOP: README.md needs the markers {START} and {END}')
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    with open(README, 'w', encoding='utf-8') as f:
        f.write(f'{head}{START}\n{table}\n{END}{tail}')


def add(args):
    dev = os.path.expanduser(args.dev)
    src = args.src or f'bots/safe_v{args.num}'
    name = name_of(args.num)
    dest = os.path.join(ROOT, 'versions', name)
    if os.path.exists(dest):
        raise SystemExit(f'STOP: {dest} exists')
    if args.dir:
        if git(dev, 'ls-files', '--', src).strip():
            raise SystemExit(f'STOP: {src} has committed files; copy it from a commit instead of --dir')
        commit = None
        files = folder_files(os.path.join(dev, src))
    else:
        if git(dev, 'status', '--porcelain', '--', src).strip():
            raise SystemExit(f'STOP: {src} has uncommitted changes in {dev}; commit the version there first')
        commit = git(dev, 'rev-parse', args.commit).strip()
        files = source_files(dev, commit, src)
    record = {'num': args.num, 'name': name, 'source': src, 'source_commit': commit,
              'date': args.date, 'idea': args.idea, 'test': args.test, 'verdict': args.verdict,
              'arena': args.arena or ''}
    if args.dir:
        record['source_kind'] = 'working folder (never committed)'
    if args.patch:
        ppath = os.path.join(dev, args.patch)
        with open(ppath, 'rb') as f:
            record['patch'], record['patch_strip'], record['patch_sha256'] = args.patch, args.patch_strip, sha256(f.read())
        files = apply_patch(files, ppath, args.patch_strip)
    if args.zip:
        zpath = os.path.expanduser(args.zip)
        with open(zpath, 'rb') as f:
            record['zip_sha256'] = sha256(f.read())
        before = set(files)
        files = apply_zip(files, zpath, extra=args.zip_extra)
        if args.zip_extra:
            record['zip_only'] = sorted(set(files) - before)
    table = load_table(args.translations)
    translated = translate_checked(files, table, name)
    record['translated'] = sorted(rel for rel in files if translated[rel] != files[rel])
    files = translated
    write_folder(dest, files)
    data = load()
    data['versions'] = [v for v in data['versions'] if v['num'] != args.num] + [record]
    save(data)
    render()
    where = 'its working folder' if args.dir else commit[:10]
    print(f'added {name}: {len(files)} files from {src} at {where}'
          + (f", run.sh from the ZIP (sha256 {record['zip_sha256'][:12]})" if args.zip else '')
          + (f", ZIP-only files {record['zip_only']}" if record.get('zip_only') else ''))
    if args.no_commit:
        return
    subprocess.run(['git', '-C', ROOT, 'add', '--', os.path.join('versions', name), 'museum.json', 'README.md'],
                   check=True)
    if args.dir:
        source_line = (f'Source: {src}, a working folder that was never committed in the development repository '
                       f'(build products left out).')
    else:
        source_line = f'Source: {src} at development commit {commit[:10]}.'
    lines = [f'{name}: {args.idea}', '', source_line]
    if args.patch:
        lines.append(f"Rebuilt by applying {args.patch} (sha256 {record['patch_sha256'][:16]}...), because the "
                     f"version's own folder was deleted during development.")
    if args.zip:
        lines.append(f"run.sh from the arena ZIP (sha256 {record['zip_sha256'][:16]}...).")
    if record.get('zip_only'):
        lines.append(f"Files that exist only in the ZIP, added from it: {', '.join(record['zip_only'])}.")
    if record['translated']:
        lines.append(f"Comments and docstrings translated from Chinese to English in {len(record['translated'])} "
                     f"files (code unchanged: same syntax tree with strings masked).")
    if args.test:
        lines.append(f'Local test: {args.test}')
    if args.verdict:
        lines.append(f'Verdict: {args.verdict}')
    if args.arena:
        lines.append(f'Arena: {args.arena}')
    env = dict(os.environ)
    if args.date:
        env['GIT_AUTHOR_DATE'] = env['GIT_COMMITTER_DATE'] = args.date
    cmd = ['git', '-C', ROOT, 'commit', '-q', '-F', '-']
    for trailer in args.trailer or []:
        cmd += ['--trailer', trailer]
    subprocess.run(cmd, input='\n'.join(lines) + '\n', text=True, env=env, check=True)


def check(args):
    dev = os.path.expanduser(args.dev)
    table = load_table(args.translations)
    bad = 0
    for path in ['README.md', 'museum.json'] + [os.path.join('tools', n) for n in os.listdir(os.path.join(ROOT, 'tools'))]:
        full = os.path.join(ROOT, path)
        if os.path.isfile(full):
            with open(full, encoding='utf-8') as f:
                if CJK.search(f.read()):
                    print(f'{path} has Chinese text')
                    bad += 1
    for v in load()['versions']:
        dest = os.path.join(ROOT, 'versions', v['name'])
        if v.get('source_kind'):
            folder = os.path.join(dev, v['source'])
            if not os.path.isdir(folder):
                print(f"{v['name']}: {folder} not found; skipped")
                continue
            want = folder_files(folder)
        else:
            want = source_files(dev, v['source_commit'], v['source'])
        if v.get('patch'):
            ppath = os.path.join(dev, v['patch'])
            if not os.path.exists(ppath):
                print(f"{v['name']}: {ppath} not found; skipped")
                continue
            with open(ppath, 'rb') as f:
                if sha256(f.read()) != v['patch_sha256']:
                    print(f"{v['name']}: {ppath} changed since it was added")
                    bad += 1
            want = apply_patch(want, ppath, v['patch_strip'])
        if v.get('zip_sha256'):
            zpath = os.path.join(dev, v['source'] + '.zip')
            if os.path.exists(zpath):
                with open(zpath, 'rb') as f:
                    if sha256(f.read()) != v['zip_sha256']:
                        print(f"{v['name']}: {zpath} changed since it was added")
                        bad += 1
                want = apply_zip(want, zpath, extra=bool(v.get('zip_only')))
            else:
                print(f"{v['name']}: {zpath} not found; checking the copied run.sh is skipped")
                with open(os.path.join(dest, 'run.sh'), 'rb') as f:
                    want['run.sh'] = f.read()
        want = translate_checked(want, table, v['name'])
        have = {}
        for base, _, names in os.walk(dest):
            for n in names:
                path = os.path.join(base, n)
                with open(path, 'rb') as f:
                    have[os.path.relpath(path, dest)] = f.read()
        if have != want:
            extra = sorted(set(have) - set(want))
            missing = sorted(set(want) - set(have))
            changed = sorted(n for n in set(have) & set(want) if have[n] != want[n])
            print(f"{v['name']}: extra {extra[:5]} missing {missing[:5]} changed {changed[:5]}")
            bad += 1
    print('CHECK:', 'PASS' if not bad else f'FAIL ({bad} versions)')
    sys.exit(1 if bad else 0)


def set_record(args):
    data = load()
    hits = [v for v in data['versions'] if v['num'] == args.num]
    if not hits:
        raise SystemExit(f'STOP: no version {args.num} in museum.json')
    for field in ('idea', 'test', 'verdict', 'arena'):
        value = getattr(args, field)
        if value is not None:
            if CJK.search(value):
                raise SystemExit(f'STOP: {field} has Chinese text')
            hits[0][field] = value
    save(data)
    render()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('add')
    a.add_argument('--dev', required=True)
    a.add_argument('--num', type=int, required=True)
    a.add_argument('--src')
    a.add_argument('--zip')
    a.add_argument('--zip-extra', action='store_true', help='also copy files that exist only in the ZIP')
    a.add_argument('--dir', action='store_true', help='copy a never-committed working folder (no build products)')
    a.add_argument('--commit', default='HEAD', help='development commit to copy from (default HEAD)')
    a.add_argument('--patch', help='saved diff (path inside the dev repo) to apply on top of --src')
    a.add_argument('--patch-strip', type=int, default=2, help='patch -p level (default 2: bots/<folder>/...)')
    a.add_argument('--date', required=True, help='ISO time, e.g. 2026-11-29T05:40:00-05:00')
    a.add_argument('--idea', required=True)
    a.add_argument('--test', default='')
    a.add_argument('--verdict', default='')
    a.add_argument('--arena', default='')
    a.add_argument('--trailer', action='append')
    a.add_argument('--translations', default=DEFAULT_TABLE, help='line table zh -> en (kept outside the repo)')
    a.add_argument('--no-commit', action='store_true')
    s = sub.add_parser('set')
    s.add_argument('--num', type=int, required=True)
    for field in ('idea', 'test', 'verdict', 'arena'):
        s.add_argument(f'--{field}')
    sub.add_parser('render')
    c = sub.add_parser('check')
    c.add_argument('--dev', required=True)
    c.add_argument('--translations', default=DEFAULT_TABLE)
    args = parser.parse_args()
    if args.cmd == 'add':
        add(args)
    elif args.cmd == 'set':
        set_record(args)
    elif args.cmd == 'render':
        render()
    else:
        check(args)


if __name__ == '__main__':
    main()
