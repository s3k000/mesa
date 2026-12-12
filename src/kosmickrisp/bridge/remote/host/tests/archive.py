#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Usage: python3 archive.py  (macOS, Metal 4, Xcode, no guest required)."""

from contextlib import contextmanager
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HOST = HERE.parent
MESA = HOST.parents[4]
CAP = 32  # KOSM_PIPELINE_GENERATIONS


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compile_helper(binary):
    includes = [HOST, HOST.parents[1], HOST.parents[2], MESA / 'include', MESA / 'src']
    subprocess.run([
        'xcrun', 'clang', '-std=gnu11', '-O1', '-fobjc-arc', '-Wall',
        '-Wno-unguarded-availability-new', *['-I' + str(d) for d in includes],
        HOST / 'kosm_host_pipeline.m', HERE / 'archive.m',
        '-framework', 'Foundation', '-framework', 'Metal', '-o', binary,
    ], check=True, timeout=60)


@contextmanager
def reader(command, env, tag):
    with subprocess.Popen([*command, tag, '--reader'], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        try:
            readable, _, _ = select.select([child.stdout], [], [], 20)
            require(readable and child.stdout.readline() == b'ready\n', 'reader failed to open store')
            yield child
        finally:
            if child.poll() is None:
                child.kill()


def exercise(tmp):
    command = [tmp / 'archive', tmp / 'test.mtl4archive']
    compile_helper(command[0])
    env = {k: v for k, v in os.environ.items() if not k.startswith('GUESTHOUSE_KOSM_')}
    store = tmp / 'test'
    work = tmp / '.test.work'

    def run(tag, expected):
        result = subprocess.run([*command, tag], env=env, stdout=subprocess.PIPE, timeout=20)
        if result.returncode == 77:
            print('SKIP: Metal 4 unavailable')
            sys.exit(77)
        result.check_returncode()
        require(result.stdout.strip() == expected, f'{tag}: unexpected hits and inserts {result.stdout!r}')

    run('seed0', b'0 1')
    run('render', b'0 1')
    with reader(command, env, 'render') as child:
        # Simulate another helper replacing the entire public store.
        store.rename(tmp / 'moved')
        output, _ = child.communicate(b'g', timeout=20)
        require(child.returncode == 0 and output.strip() == b'2 0',
                f'render after rename: status {child.returncode}, counts {output!r}')
    print('PASS: compute and render hits survive a store rename')

    for i in range(CAP):
        run(f'seed{i}', b'0 1')
    before = set(store.glob('*/*.mtl4archive'))
    require(len(before) == CAP, 'failed to fill the store')
    with reader(command, env, 'fresh') as child:
        pins = {f.name: f for f in work.glob('*/*.mtl4archive')}
        require(all(p.name in pins and pins[p.name].samefile(p) for p in before),
                'reader did not retain all generations')
        run('evictor', b'0 1')
        gone = before - set(store.glob('*/*.mtl4archive'))
        require(len(gone) == 1, 'expected exactly one eviction')
        require(pins[gone.pop().name].exists(), 'reader lost an evicted generation')
        output, _ = child.communicate(b'g', timeout=20)
        require(child.returncode == 0 and output.strip() == b'1 1',
                f'reader exited {child.returncode}, hits and inserts {output!r}')
    require(not list(work.iterdir()), 'private files left behind on close')
    print('PASS: new pipeline after concurrent eviction')

    with reader(command, env, 'fresh') as child:
        child.kill()
        child.wait(timeout=5)
    require(list(work.glob('*/*.mtl4archive')), 'expected stale links after reader death')
    run('fresh', b'1 0')
    require(not list(work.iterdir()), 'stale links survived the next open')
    require(len(list(store.glob('*/*.mtl4archive'))) == CAP, 'unexpected generation count')
    print('PASS: killed reader reclaimed, new pipeline reopened from disk')


if __name__ == '__main__':
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    if sys.platform != 'darwin':
        print('SKIP: requires macOS and Metal 4')
        sys.exit(77)
    with tempfile.TemporaryDirectory(prefix='kosm-archive-') as name:
        exercise(Path(name))
