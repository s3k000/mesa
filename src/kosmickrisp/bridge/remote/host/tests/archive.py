#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Usage: python3 archive.py  (macOS, Metal 4, Xcode, no guest required)."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HOST = HERE.parent
MESA = HOST.parents[4]
CAP = 128
DEFAULT_CAP = 1024  # KOSM_PIPELINE_GENERATIONS
LARGE = 512 << 10  # KOSM_PIPELINE_LARGE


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


def copies(source, count, size, start):
    """Generations of `size` bytes: `source` with other bytes behind it. The first is the most recently used."""
    data = source.read_bytes()
    made = []
    for i in range(count):
        padded = data + b'\0' * (size - len(data) - 8) + (start + i).to_bytes(8, 'big')
        f = source.with_name(hashlib.sha256(padded).hexdigest()[:32] + source.suffix)
        f.write_bytes(padded)
        os.utime(f, (start - i, start - i))
        made.append(f)
    return made


def exercise(tmp):
    command = [tmp / 'archive', tmp / 'test.mtl4archive']
    compile_helper(command[0])
    env = {k: v for k, v in os.environ.items() if not k.startswith('GUESTHOUSE_KOSM_')}
    store = tmp / 'test'
    work = tmp / '.test.work'

    def files():
        return set(store.glob('*/*.mtl4archive'))

    def run(hits, inserts, *tags, **overrides):
        result = subprocess.run([*command, *tags], env={**env, **overrides},
                                stdout=subprocess.PIPE, timeout=20)
        if result.returncode == 77:
            print('SKIP: Metal 4 unavailable')
            sys.exit(77)
        result.check_returncode()
        expected = (hits, inserts, sum(f.stat().st_size for f in files()))
        counts = tuple(map(int, result.stdout.split()))
        require(counts == expected, f'{tags[0]}: hits, inserts, bytes {counts}, expected {expected}')

    run(0, 1, 'seed0')
    run(0, 1, 'render')
    with reader(command, env, 'render') as child:
        # Simulate another helper replacing the entire public store.
        store.rename(tmp / 'moved')
        output, _ = child.communicate(b'g', timeout=20)
        require(child.returncode == 0 and output.startswith(b'2 0 '),
                f'render after rename: status {child.returncode}, counts {output!r}')
    print('PASS: compute and render hits survive a store rename')

    env['GUESTHOUSE_KOSM_ARCHIVE_FILES'] = str(CAP)
    run(0, 1, 'seed0')
    seed, = files()
    tags = [f'seed{i}' for i in range(1, CAP)]
    run(1, len(tags), *tags, tags[-1])
    before = files()
    require(len(before) == CAP, 'failed to fill the store')
    print('PASS: idle bursts retained and last generation hit in the same process')

    # Force seed0 beyond index 63. Its hit must save it from eviction.
    victim = next(iter(before - {seed}))
    os.utime(seed, (1, 1))
    os.utime(victim, (2, 2))
    with reader(command, env, 'fresh') as child:
        pins = {f.name: f for f in work.glob('*/*.mtl4archive')}
        require(all(p.name in pins and pins[p.name].samefile(p) for p in before),
                'reader did not retain all generations')
        run(0, 1, 'evictor')
        require(before - files() == {victim}, 'expected just the least recently used generation to go')
        require(pins[victim.name].exists(), 'reader lost an evicted generation')
        output, _ = child.communicate(b'g', timeout=20)
        require(child.returncode == 0 and output.startswith(b'1 1 '),
                f'reader exited {child.returncode}, hits and inserts {output!r}')
    require(not list(work.iterdir()), 'private files left behind on close')
    print('PASS: new pipeline after concurrent eviction')

    with reader(command, env, 'fresh') as child:
        child.kill()
        child.wait(timeout=5)
    require(list(work.glob('*/*.mtl4archive')), 'expected stale links after reader death')
    run(1, 0, 'fresh')
    require(not list(work.iterdir()), 'stale links survived the next open')
    require(len(files()) == CAP, 'unexpected generation count')
    print('PASS: killed reader reclaimed, new pipeline reopened from disk')

    run(0, 1, 'invalid', GUESTHOUSE_KOSM_ARCHIVE_FILES='3junk',
        GUESTHOUSE_KOSM_ARCHIVE_MB=str(1 << 44))  # overflows uint64_t in bytes
    require(len(files()) == CAP + 1, 'invalid limits did not use the defaults')
    run(1, 0, 'invalid', GUESTHOUSE_KOSM_ARCHIVE_FILES='-1',
        GUESTHOUSE_KOSM_ARCHIVE_MB='0')
    require(len(files()) == CAP + 1, 'negative/zero-MB limits did not use the defaults')

    # The Metal archive size varies across devices. Exceed both the default
    # file limit and a 1 MiB test budget before lowering the byte limit.
    env['GUESTHOUSE_KOSM_ARCHIVE_FILES'] = '0'
    budget = 1 << 20
    run(0, 1, 'extra')
    require(len(files()) == CAP + 2, 'zero file limit still evicted a generation')
    while sum(f.stat().st_size for f in files()) <= budget:
        start = len(files())
        run(0, 32, *(f'extra{i}' for i in range(start, start + 32)))
        require(len(files()) == start + 32, 'failed to grow store past the byte budget')
    before = sorted(files())
    for i, f in enumerate(reversed(before), 1):
        os.utime(f, (i, i))  # distinct mtimes, newest first in before
    sizes = [f.stat().st_size for f in before]
    run(0, 1, 'budget', GUESTHOUSE_KOSM_ARCHIVE_MB='1')
    after = files()
    added = after - set(before)
    kept = len(after) - 1
    size = sum(f.stat().st_size for f in after)
    require(len(added) == 1 and 0 < kept < len(before) and after - added == set(before[:kept]),
            'byte trim did not keep the new generation and the most recent old ones')
    require(size <= budget < size + sizes[kept], 'byte trim kept too many or too few generations')
    print('PASS: byte budget alone governs eviction with the file limit disabled')

    run(1, 0, 'budget', GUESTHOUSE_KOSM_ARCHIVE_FILES='3')
    require(len(files()) == 3, 'configured file limit ignored at open')
    # Even when startup opens a full store at cap_files, a newly flushed
    # generation in the same process must attach and hit for subsequent builds.
    run(1, 1, 'limited', 'limited', GUESTHOUSE_KOSM_ARCHIVE_FILES='3')
    require(len(files()) == 3, 'configured file limit ignored after save')
    print('PASS: custom file limit enforced on open and save (steady-state hit)')

    # Over the file limit the small generations go first, however old the
    # large ones are, until they are a quarter of it.
    del env['GUESTHOUSE_KOSM_ARCHIVE_FILES']
    for f in files():
        f.unlink()
    run(0, 1, 'base')
    base, = files()
    now = int(base.stat().st_mtime)
    small = copies(base, 10, LARGE - 1, now - 100)
    large = copies(base, 6, LARGE, now - 1000)
    run(1, 0, 'base', GUESTHOUSE_KOSM_ARCHIVE_FILES='12')
    require(files() == {base, *small[:5], *large}, 'the oldest small generations did not go first')
    run(0, 1, 'next', GUESTHOUSE_KOSM_ARCHIVE_FILES='8')
    after = files()
    require(len(after) == 8 and {base, *large} < after and small[0] not in after,
            'the small generations, the new one among them, are not a quarter of the limit')
    # Over the byte limit it is the large ones: the small ones make no room.
    run(2, 0, 'base', 'next', GUESTHOUSE_KOSM_ARCHIVE_MB='2')
    require(files() == after - set(large[3:]), 'the oldest large generations did not go first')

    def refill(smalls, larges):
        for f in files() - {base}:
            f.unlink()
        return copies(base, smalls, LARGE - 1, now - 5000), copies(base, larges, LARGE, now - 10)

    # But where small ones have more than a quarter of the bytes, the oldest goes.
    small, large = refill(9, 1)
    run(1, 0, 'base', GUESTHOUSE_KOSM_ARCHIVE_FILES='0', GUESTHOUSE_KOSM_ARCHIVE_MB='4')
    require(files() == {base, *small[:6], *large}, 'a new large generation went before old small ones')
    # Over both limits: what goes for the files may be enough for the bytes.
    small, large = refill(8, 2)
    run(1, 0, 'base', GUESTHOUSE_KOSM_ARCHIVE_FILES='5', GUESTHOUSE_KOSM_ARCHIVE_MB='4')
    require(files() == {base, *small[:2], *large}, 'large generations went though small ones made room')
    print('PASS: small generations go first for the file limit, large ones for the byte limit')

    for f in files() - {base}:
        f.unlink()
    copies(base, DEFAULT_CAP + 5, base.stat().st_size + 8, now - 100)
    run(1, 0, 'base')
    require(len(files()) == DEFAULT_CAP, 'the default file limit is another')
    print('PASS: default file limit')


if __name__ == '__main__':
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    if sys.platform != 'darwin':
        print('SKIP: requires macOS and Metal 4')
        sys.exit(77)
    with tempfile.TemporaryDirectory(prefix='kosm-archive-') as name:
        exercise(Path(name))
