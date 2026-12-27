#!/usr/bin/env python3
"""Copyright 2026 Guesthouse contributors
SPDX-License-Identifier: MIT

run.py DRIVER HOST GLSLANG VULKAN_HEADERS WORK [REFERENCE_DRIVER]

The kernels the driver makes of ray tracing pipelines, run on this CPU: the driver writes them, llvm-dis prints them, tocpu.py makes them functions
for the CPU. No work is given to a GPU. Each shape, on the stack and as programs get it, has to end by itself, report no bound, and print the same
whatever unwritten memory holds; with REFERENCE_DRIVER also the same as that one. A launch that never ends has to reach its bound and say so. And
a pipeline has to have the same bytes in whatever order its shaders come. It says nothing about what Metal's compiler or a GPU make of a kernel."""
import os, random, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
drv, host, glslang, vkh, work = map(os.path.abspath, sys.argv[1:6]); ref = os.path.abspath(sys.argv[6]) if len(sys.argv) > 6 else None
here = os.path.dirname(os.path.abspath(__file__)); L = os.environ.get('LLVM', '/opt/homebrew/opt/llvm/bin/'); os.makedirs(work, exist_ok=True)
bound = 1 << int(re.search(r'define KK_RT_MAX_STEPS \(1u << (\d+)\)', open(here + '/../../vulkan/kk_rt_pipeline.h').read())[1])
WALLS = '0,3,1,0,1,0,0/2,6,2,0,1,1,0/1,8,3,0,1,0,1'; SOFT = '0,3,1,0,0,0,0/2,6,2,0,0,1,0/1,8,3,0,0,0,1/0,5,4,0,0,1,1'; BOX = '0,3,1,1,1,0,0/2,6,2,1,0,1,0/5,8,3,0,1,0,0'
AHEAD = '0,8,1,0,1,0,0'  # one wall in front of every pixel
SHAPES = {  # name: depth, stages, scene, table record that is empty, launch
 'raygen only': (1, 'only.rgen', '-', ''), 'miss': (1, 'plain.rgen sky.rmiss', '-', ''), 'two misses': (1, 'two.rgen sky.rmiss sky2.rmiss', WALLS, ''),
 'closest hit': (1, 'plain.rgen sky.rmiss hit.rchit', WALLS, ''), 'any hit': (1, 'plain.rgen sky.rmiss hit.rchit +skip.rahit hit2.rchit +skip.rahit', SOFT, ''),
 'any hit stops': (1, 'plain.rgen sky.rmiss hit.rchit +stop.rahit hit2.rchit +skip.rahit', SOFT, ''), 'callable': (1, 'call.rgen leaf.rcall nest.rcall', '-', ''),
 'recursion': (3, 'plain.rgen sky.rmiss more.rchit more.rchit', WALLS, ''), 'recursion too deep': (2, 'plain.rgen sky.rmiss more.rchit more.rchit', WALLS, ''),
 'several hit groups': (3, 'two.rgen sky.rmiss sky2.rmiss hit.rchit more.rchit +skip.rahit', SOFT, ''), 'equal shaders': (1, 'plain.rgen sky.rmiss same1.rchit:1 same2.rchit:2', WALLS, ''),
 'intersection': (1, 'plain.rgen sky.rmiss hit.rchit +box.rint hit2.rchit +box.rint +skip.rahit', BOX, ''), 'many traces': (1, 'loop.rgen sky.rmiss hit.rchit hit2.rchit', WALLS, ''),
 'empty miss record': (1, 'plain.rgen sky.rmiss hit.rchit hit2.rchit', WALLS, 'm'), 'empty hit records': (1, 'plain.rgen sky.rmiss hit.rchit +skip.rahit hit2.rchit', SOFT, 'h'),
 'empty raygen record': (1, 'plain.rgen sky.rmiss', '-', 'r'), 'loops in loops': (1, 'loops.rgen sky.rmiss hit.rchit', WALLS, ''), 'inner loops that could be long': (1, 'least.rgen', '-', '', (1, 1)), 'rays that end a short loop at once': (1, 'first.rgen sky.rmiss hit.rchit +short.rint', '0,8,1,1,1,0,0', '', (1, 1)), 'rays that end a long loop at once': (1, 'first.rgen sky.rmiss hit.rchit +long.rint', '0,8,1,1,1,0,0', '', (1, 1)),
 'callables that call none': (1, 'call.rgen leaf.rcall leaf.rcall', '-', ''),
 # legal launches that take long
 '31 levels': (31, 'plain.rgen sky.rmiss deep.rchit', 'deep:40', ''), '8000 any hits a ray': (1, 'plain.rgen sky.rmiss hit.rchit +count.rahit', 'many:8000', ''),
 '300000 traces a pixel': (1, 'long.rgen sky.rmiss hit.rchit', WALLS, '', (1, 1)), '12 levels of two rays': (12, 'plain.rgen sky.rmiss fork.rchit', 'deep:40', '', (2, 1))}
FORMS = {'stack': {'KK_KOSM_RT_INLINE': '0'}, 'default': {}}  # and as a kernel for the one ray generation shader:
if b'KK_KOSM_RT_SPLIT' in open(drv, 'rb').read(): FORMS.update({'split stack': {'KK_KOSM_RT_INLINE': '0', 'KK_KOSM_RT_SPLIT': '2'}, 'split inlined': {'KK_KOSM_RT_INLINE': '2', 'KK_KOSM_RT_SPLIT': '2'}})
run = lambda a, **k: subprocess.run(a, capture_output=True, text=True, **k)
def must(r):
    if r.returncode: raise RuntimeError(' '.join(map(str, r.args))[:200] + '\n' + (r.stdout + r.stderr)[-900:])
    return r
def kernel(o, depth, stages, driver, form):
    os.makedirs(o, exist_ok=True)
    for f in os.listdir(o):
        if f.endswith('.metallib'): os.unlink(f'{o}/{f}')
    env = dict(os.environ, KOSM_HOST=host, KK_DRIVER=driver, GUESTHOUSE_KOSM_ARCHIVE='', KK_KOSM_RT_DUMP=o, KK_KOSM_RT_STATS='1', MallocScribble='1', MallocPreScribble='1', **FORMS[form])
    t = must(run([work + '/shape', str(depth)] + [re.sub(r'(\.r\w+)', r'\1.spv', s) for s in stages], env=env, cwd=work))
    if 'device destroyed' not in t.stdout: raise RuntimeError('the device was not destroyed')
    return open(o + '/rt-001.metallib', 'rb').read(), t.stdout + t.stderr
def build(shape, form, driver, name):
    depth, stages = SHAPES[shape][:2] if shape in SHAPES else (1, shape); o = f'{work}/{shape}-{form}-{name}'.replace(' ', '_')
    d, t = kernel(o, depth, stages.split(), driver, form); open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):])
    must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
    open(o + '/handles', 'w').write(t + 'stack %d depth %d\n' % (max(int(x) for x in re.findall(r'stack (\d+)', t)) + 64, depth))
    must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', o + '/cpu.ll', here + '/cpu.c', '-o', o + '/run', '-isysroot', sdk])); return o, 'inlined, ' in re.search(r'pipeline of .*', t)[0]
def launch(o, scene, empty, size, **env):
    e = dict(os.environ, STEPS=str(bound), **env)
    if empty: e['EMPTY'] = empty
    try: r = run([o + '/run', o + '/handles', str(size[0]), str(size[1]), scene], env=e, timeout=50)
    except subprocess.TimeoutExpired: return 'TIME LIMIT', 1
    m = re.search(r'ENDLESS|BAD \w+|AddressSanitizer: [\w-]+|runtime error: .*', r.stdout + r.stderr)
    return (m[0] if r.returncode and m else 'code %d' % r.returncode if r.returncode else r.stdout), r.returncode
def one(shape):
    out = []; bad = 0; _, _, scene, empty = SHAPES[shape][:4]; size = SHAPES[shape][4] if len(SHAPES[shape]) > 4 else (8, 4); words = 0; how = []
    try:
        for form in FORMS:
            o, inl = build(shape, form, drv, 'new'); how.append('inlined' if inl else 'stack'); want = launch(build(shape, form, ref, 'ref')[0] if ref else o, scene, empty, size, DIRT='1')
            for dirt in '12':
                got = launch(o, scene, empty, size, DIRT=dirt)
                if got != want or got[1] or 'report 0' not in got[0]: bad += 1; out.append(f'  {form}, memory {dirt}: ' + (got[0] if got[1] else 'cut off' if 'report 1' in got[0] else 'other output'))
            words += len(re.findall(r'\d+:[0-9a-f]{8}', want[0]))
    except Exception as e: bad += 1; out.append('  ' + str(e)[-700:])
    return bad, f'{"FAIL" if bad else "PASS"} {shape}: {" and ".join(how)}, {words} words' + ''.join('\n' + x for x in out)
def endless(form, what, stages, wall='0,8,1,0,1,0,0'):
    """A program that never ends: every thread is cut off at the bound and says so, and no shader goes on behind it."""
    try:
        o, inl = build(stages, form, drv, 'new')
        if inl != (form in ('default', 'split inlined')): raise RuntimeError('not the form that was asked for')
        r = run([o + '/run', o + '/handles', '8', '4', wall, '1000000'], env=dict(os.environ, STEPS='4096'), timeout=50); t = r.stdout
        ok = r.returncode == 0 and 'report 1' in t and len(re.findall(r'\b(?:[12]?\d|3[01]):00000005', t)) == 32 and '00000006' not in t and not re.search(r'\b2\d\d\d:', t) and len(re.findall(r'\b30\d\d:', t)) == ('first.' in stages) # what must not run, and one that runs first
        t0 = time.time(); r = run([o + '/run', o + '/handles', '1', '1', wall, '1000000000'], env=dict(os.environ, STEPS=str(bound)), timeout=50); full = r.returncode == 0 and 'report 1' in r.stdout
        return not (ok and full), f'{"PASS" if ok and full else "FAIL"} {what} that never ends, {form}: cut off at 4096 steps {ok}, at the real bound of {bound} {full} ({time.time() - t0:.1f} s on the CPU)'
    except Exception as e: return 1, f'FAIL {what} that never ends, {form}: ' + str(e)[-400:]
SOFTLY, FARTHER, BOXES, SOFT_BOX = '0,8,1,0,0,0,0', '0,8,3,0,0,0,0/0,8,2,0,0,0,0/0,8,1,0,0,0,0', '0,8,3,1,1,0,0/0,8,1,1,1,0,0', '0,8,1,1,0,0,0'
ENDLESS = [('stack', 'a loop of traces', 'endless.rgen sky.rmiss hit.rchit')] + [(form, *x) for form in FORMS if b'KK_KOSM_RT_SPLIT' in open(drv, 'rb').read() for x in (
 ('a loop of traces', 'endless.rgen sky.rmiss hit.rchit'), ('a loop without a trace', 'spin.rgen sky.rmiss hit.rchit'), ('a loop of 2^32 - 1 rounds', 'vast.rgen'), ('a loop of 2^31 - 1 rounds', 'vast31.rgen'), # the most that Mesa counts
  ('a loop in a hit shader', 'once.rgen sky.rmiss spin.rchit'),
 ('a loop in a callable shader', 'ring.rgen spin.rcall'), ('a loop in an any-hit shader', 'once.rgen sky.rmiss hit.rchit +spin.rahit', SOFTLY), ('a loop before a hit shader', 'once.rgen sky.rmiss mark.rchit +spin.rahit', SOFTLY),
 ('a loop at the first of three walls', 'once.rgen sky.rmiss mark.rchit +first.rahit', FARTHER), ('a loop at the first of two boxes', 'once.rgen mark.rmiss mark.rchit +first.rint', BOXES),
 ('a loop below an intersection shader', 'once.rgen sky.rmiss mark.rchit +mark.rint +spin.rahit', SOFT_BOX)) if (form, x[0]) != ('stack', 'a loop of traces')]
def dynamic():
    """A program that says how much stack its launch needs, less than its largest shader could: the launch is recorded, and no kernel takes more for a worker."""
    try:
        out = []; ok = True; huge = 'plain.rgen shadow.rgen sky.rmiss huge.rchit'.split()
        for sp in ('0', '2'):
            _, t = make(f'{work}/dynamic{sp}', 31, huge, drv, sp, '0', STACK='1024'); good = 'recorded 0' in t; ok &= good; out.append(f'split {sp}: {"recorded" if good else "refused"}')
        libs, t = make(work + '/dynamic', 2, 'wide.rgen plain.rgen sky.rmiss hit.rchit more.rchit'.split(), drv, '2'); k = [compile_run(f'{work}/dynamic-{i}', d, t, 2) for i, d in enumerate(libs)]
        for i, o in enumerate(k):
            r = run([o + '/run', o + '/handles', '8', '8', WALLS], env=dict(os.environ, STEPS=str(bound), RG=str(min(i, 1)), GROUPS='1', STRIDE='336', DIRT='1'), timeout=50); good = r.returncode == 0; ok &= good
            out.append(f'kernel {i} in 336 bytes a worker: ' + ('inside' if good else (r.stdout + r.stderr)[-200:]))
        return not ok, f'{"PASS" if ok else "FAIL"} a stack size by the program: ' + ', '.join(out)
    except Exception as e: return 1, 'FAIL a stack size by the program: ' + str(e)[-500:]
def order(driver, name):
    st = 'plain.rgen sky.rmiss sky2.rmiss hit.rchit +skip.rahit hit2.rchit more.rchit +stop.rahit leaf.rcall nest.rcall'.split(); units = []
    for s in st:
        if s[0] == '+': units[-1].append(s)
        else: units.append([s])
    n = {}; R = random.Random(1); forms = []
    for form, u0 in (('stack', units), ('default', units[:5])):
        seen = set()
        for k in range(6):
            u = u0[:]; R.shuffle(u) if k else None; seen.add(kernel(f'{work}/order-{name}', 3 if form == 'stack' else 1, sum(u, []), driver, form)[0])
        forms.append(len(seen))
    return forms
SPLITS = {  # one kernel for each ray generation shader (KK_KOSM_RT_SPLIT): depth, ray generation shaders, the rest, scene
 'hits': (3, 'plain two shadow opaque only', 'sky.rmiss sky2.rmiss hit.rchit +skip.rahit more.rchit +stop.rahit', SOFT), 'boxes': (1, 'shadow plain opaque', 'sky.rmiss hit.rchit +box.rint hit2.rchit +box.rint +skip.rahit', BOX),
 'callables': (1, 'call plain only', 'sky.rmiss hit.rchit leaf.rcall nest.rcall', WALLS), 'one shader twice': (2, 'plain plain loop', 'sky.rmiss hit.rchit hit2.rchit more.rchit', WALLS)}
def compile_run(o, d, t, depth):
    os.makedirs(o, exist_ok=True); open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):])
    must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
    open(o + '/handles', 'w').write(t + 'stack %d depth %d\n' % (max(int(x) for x in re.findall(r'stack (\d+)', t)) + 64, depth))
    must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', o + '/cpu.ll', here + '/cpu.c', '-o', o + '/run', '-isysroot', sdk])); return o
def make(o, depth, stages, driver, split, inline='0', **more):
    os.makedirs(o, exist_ok=True)
    for f in os.listdir(o):
        if f.endswith('.metallib'): os.unlink(f'{o}/{f}')
    env = dict(os.environ, KOSM_HOST=host, KK_DRIVER=driver, GUESTHOUSE_KOSM_ARCHIVE='', KK_KOSM_RT_DUMP=o, KK_KOSM_RT_STATS='1', KK_KOSM_RT_INLINE=inline, KK_KOSM_RT_SPLIT=split, MallocScribble='1', MallocPreScribble='1', RECORD='1', **more)
    t = must(run([work + '/shape', str(depth)] + [re.sub(r'(\.r\w+)', r'\1.spv', s) for s in stages], env=env, cwd=work))
    if 'device destroyed' not in t.stdout: raise RuntimeError('the device was not destroyed')
    return [open(f'{o}/{f}', 'rb').read() for f in sorted(os.listdir(o)) if f.startswith('rt-')], t.stdout + t.stderr
def split(name, inline='0'):
    out = []; bad = 0; depth, rg, rest, scene = SPLITS[name]; rgens = rg.split(); base = f'{work}/split-{name}-{inline}'.replace(' ', '_')
    try:
        stages = [r + '.rgen' for r in rgens] + rest.split(); libs, t = make(base, depth, stages, drv, '2', inline); kinds = list(dict.fromkeys(rgens))
        if len(libs) != len(kinds) + 1: raise RuntimeError(f'{len(libs)} kernels for {len(kinds)} shaders')
        r, rt = make(base + '-ref', depth, stages, ref or drv, '0'); r = compile_run(base + '-ref', r[0], rt, depth); parts = [compile_run(f'{base}-{i}', d, t, depth) for i, d in enumerate(libs)]
        n = [int(x) for x in re.findall(r'pipeline of (\d+) stages', t)]
        for i, g in enumerate(rgens):
            want = launch(r, scene, '', (8, 4), RG=str(i), DIRT='1')
            for k, o in enumerate(parts):
                if k != len(kinds) and kinds[k] != g: continue # never launched: see step()
                for dirt in '12':
                    got = launch(o, scene, '', (8, 4), RG=str(i), DIRT=dirt)
                    if got != want: bad += 1; out.append(f'  kernel {k} on {g}: {got[0][:200]!r}')
            got = launch(parts[kinds.index(g)], scene, 'r', (8, 4), RG=str(i))
            if got[1] or re.search(r'\d+:[0-9a-f]{8}', got[0]): bad += 1; out.append(f'  {g}, empty record: {got[0][:200]!r}')
        what = ', '.join(f'{g} {x}' for g, x in zip(kinds + ['all'], n)) + f'; {len(re.findall("inlined, ", t))} of {len(libs)} inlined'
        if (inline == '2') != ('inlined, ' in t): bad += 1; out.append('  not the form that was asked for')
    except Exception as e: bad += 1; what = str(e)[-600:]
    return bad, f'{"FAIL" if bad else "PASS"} split, {name}: shaders in each kernel: {what}' + ''.join('\n' + x for x in out[:6])
def workers():
    """The memory for one threadgroup by the stack of the whole pipeline: the kernel of one shader runs more there, each on a stack of its own, and an
    inlined one a thread for each pixel, with the same results as the kernel of all. So have both with the threads of that one, for they may stand in
    its place."""
    try:
        depth, rgens, rest, scene = 2, 'plain wide shadow'.split(), 'sky.rmiss hit.rchit more.rchit', WALLS; stages = [g + '.rgen' for g in rgens] + rest.split(); out = []; ok = True; most = 0
        def runs(inline):
            libs, t = make(f'{work}/workers{inline}', depth, stages, drv, '2', inline); k = [compile_run(f'{work}/workers{inline}-{i}', d, t, depth) for i, d in enumerate(libs)]; need = [int(x) for x in re.findall(r'stack (\d+)', t)]; res = []
            for i in range(3):
                room = 64 * (max(need) + 64) // (need[i] + 64) // 64
                res.append((need[i], room, *[run([o + '/run', o + '/handles', '24', '20', scene], env=dict(os.environ, STEPS=str(bound), RG=str(i), GROUPS=str(n), DIRT='1'), timeout=50) for o, n in ((k[i], 8 if inline == '2' else room), (k[-1], 1), (k[i], 1))]))
            return res
        for g, st, inl in zip(rgens, runs('0'), runs('2')):
            n = int(re.search(r'(\d+) threads with|$', st[2].stderr)[1] or -1); most = max(most, st[1]); good = all(x.returncode == 0 and x.stdout == st[3].stdout for x in (*st[2:], *inl[2:])) and n == 64 * st[1]
            ok &= good; out.append(f'{g} {n} on {st[0]} bytes each' + ('' if good else ' ' + ' / '.join((x.stdout + x.stderr)[-150:] for x in (*st[2:], *inl[2:]))))
        ok &= most > 1
        return not ok, f'{"PASS" if ok else "FAIL"} workers in the memory for 64 by the whole pipeline: ' + ', '.join(out)
    except Exception as e: return 1, 'FAIL workers: ' + str(e)[-500:]
def grow():
    try:
        a = 'plain.rgen shadow.rgen opaque.rgen only.rgen sky.rmiss hit.rchit +skip.rahit'.split(); o = work + '/grow'; one_, _ = make(o, 1, a, drv, '2')
        chit, _ = make(o, 1, a + ['--'] + a + ['hit2.rchit'], drv, '2'); same, _ = make(o, 1, a + ['--'] + a, drv, '2'); any_, _ = make(o, 1, a + ['--'] + a + ['hit2.rchit', '+stop.rahit'], drv, '2')
        b = [x.replace('+', '!') for x in a]; lone, _ = make(o, 1, b, drv, '2'); used, _ = make(o, 1, b + ['--'] + a, drv, '2') # the any-hit shader is in the pipeline before a group uses it
        n = (len(one_), len(chit) - len(one_), len(same) - len(one_), len(any_) - len(one_), len(used) - len(lone)); ok = n == (5, 3, 0, 4, 3)
        return not ok, f'{"PASS" if ok else "FAIL"} a grown pipeline: {n[0]} kernels at first; made anew for one more closest-hit shader {n[1]}, for nothing new {n[2]}, for one with an any-hit shader {n[3]}, for a shader that a group uses only now {n[4]} (the whole one is among them)'
    except Exception as e: return 1, 'FAIL a grown pipeline: ' + str(e)[-500:]
def switches():
    """The switches for statistics must not change a kernel: the host's store of compiled ones goes by their bytes."""
    try:
        o = work + '/switches'; os.makedirs(o, exist_ok=True); st = 'plain.rgen two.rgen sky.rmiss sky2.rmiss hit.rchit +skip.rahit more.rchit'.split(); n = 0; same = True; differ = True
        def kernels(**env):
            for f in os.listdir(o):
                if f.endswith('.metallib'): os.unlink(f'{o}/{f}')
            clean = {k: v for k, v in os.environ.items() if not k.startswith('KK_KOSM_')}
            must(run([work + '/shape', '2'] + [re.sub(r'(\.r\w+)', r'\1.spv', s) for s in st], env=clean | dict(KOSM_HOST=host, KK_DRIVER=drv, GUESTHOUSE_KOSM_ARCHIVE='', KK_KOSM_RT_DUMP=o, RECORD='1', **env), cwd=work))
            return {f: open(f'{o}/{f}', 'rb').read() for f in sorted(os.listdir(o)) if f.endswith('.metallib')}
        for form in {}, {'KK_KOSM_RT_INLINE': '0'}, {'KK_KOSM_RT_INLINE': '0', 'KK_KOSM_RT_SPLIT': '2'}:
            a = kernels(**form); n += len(a); s = {'KK_KOSM_RT_STATS': '1'}; p = {'KK_KOSM_PASS_PROFILE': '1'}
            for env in s, p, s | p: same &= bool(a) and kernels(**form, **env) == a
            differ &= kernels(**form, **s, KK_KOSM_RT_STATS_GPU='1') != a # the comparison sees a change
        ok = same and differ
        return not ok, f'{"PASS" if ok else "FAIL"} KK_KOSM_RT_STATS and KK_KOSM_PASS_PROFILE leave {n} kernels as they are: {same}, KK_KOSM_RT_STATS_GPU changes them: {differ}'
    except Exception as e: return 1, 'FAIL the switches for statistics: ' + str(e)[-500:]
def exchange():
    """A comparing exchange on a texture that Metal compares as a whole texel, or by the channel that is there, and that fails now and then for no reason: done once,
    with the right old value; not done where another value is there; and never tried for ever."""
    out = []; bad = 0
    try:
        for f, z in ('swap2', 0), ('swap2i', 0), ('swaparray', 2), ('swap3', 2):
            o, _ = build(f + '.rgen', 'default', drv, 'new'); at = 8 + 32 * z; start = [507 + i for i in range(128)]; w = start[at:at + 8]
            for how, env in ('whole texel', {}), ('one channel', {'TEXEL': '1'}):
                r = run([o + '/run', o + '/handles', '8', '1', '-'], env=dict(os.environ, STEPS=str(bound), EXCHANGE=str(z), **env), timeout=50); t = r.stdout
                got = {int(a): int(b, 16) for a, b in re.findall(r'(\d+):([0-9a-f]{8})', t)}; want = w + [60 + i for i in range(8)] * 2 + [1] * 8; texels = [int(x) for x in re.search(r'texels(.*)', t)[1].split()] if 'texels' in t else []
                ok = r.returncode == 0 and [got.get(i, 0) for i in range(32)] == want and texels == start[:at] + [70 + i for i in range(8)] + start[at + 8:]; bad += not ok; out.append(f'{f} by the {how} {"right" if ok else "WRONG, texels " + str(texels[at:at + 8]) + (r.stdout + r.stderr)[-200:] * (not texels)}')
        r = run([o + '/run', o + '/handles', '8', '1', '-'], env=dict(os.environ, STEPS=str(bound), EXCHANGE='2', NEVER='1'), timeout=50); m = re.search(r'most (\d+)', r.stdout); ok = r.returncode == 0 and m and int(m[1]) < 4000; bad += not ok; out.append(f'one that never succeeds is given up {"in time" if ok else "TOO LATE"}')
    except Exception as e: bad += 1; out.append(str(e)[-600:])
    return bad, f'{"FAIL" if bad else "PASS"} exchanges on textures: ' + ', '.join(out)
def step():
    try:
        o = work + '/step'; os.makedirs(o, exist_ok=True)
        for f in os.listdir(o):
            if f.startswith('step-'): os.unlink(f'{o}/{f}')
        make(o, 1, 'plain.rgen two.rgen sky.rmiss sky2.rmiss hit.rchit'.split(), drv, '2'); f = [f for f in os.listdir(o) if f.startswith('step-')]
        if len(f) != 1: raise RuntimeError(f'{len(f)} steps, not one')
        d = open(f'{o}/{f[0]}', 'rb').read(); open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):]); must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
        must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', o + '/cpu.ll', here + '/step.c', '-o', o + '/run', '-isysroot', sdk])); r = run([o + '/run'], timeout=50); ok = r.returncode == 0 and 'OK' in r.stdout
        return not ok, f'{"PASS" if ok else "FAIL"} the step that chooses the kernel, 300000 launches: ' + (r.stdout.split(chr(10))[0] if ok else (r.stdout + r.stderr)[-600:])
    except Exception as e: return 1, 'FAIL the step that chooses the kernel: ' + str(e)[-500:]
for f in sorted(os.listdir(here)):
    if f.split('.')[-1] in ('rgen', 'rmiss', 'rchit', 'rahit', 'rint', 'rcall'): must(run([glslang, '-V', '--target-env', 'vulkan1.3', f'{here}/{f}', '-o', f'{work}/{f}.spv']))
must(run(['cc', '-std=c11', '-O1', '-w', '-I' + vkh, '-I' + here + '/..', here + '/shape.c', '-o', work + '/shape'])); sdk = must(run(['xcrun', '--show-sdk-path'])).stdout.strip()
with ThreadPoolExecutor(4) as pool:
    e = [pool.submit(endless, *x) for x in ENDLESS]; a = pool.submit(order, drv, 'new'); b = pool.submit(order, ref, 'ref') if ref else None; res = list(pool.map(one, SHAPES)); res += [x.result() for x in e]; a = a.result()
    if b'KK_KOSM_RT_SPLIT' in open(drv, 'rb').read(): res += list(pool.map(split, SPLITS)) + list(pool.map(lambda x: split(x, '2'), SPLITS)) + [workers(), dynamic(), exchange(), grow(), step(), switches()]
    res.append((a != [1, 1], f'{"PASS" if a == [1, 1] else "FAIL"} the same bytes in six orders of the shaders: {a[0]} different kernels on the stack, {a[1]} by default' + (f' (reference: {b.result()})' if b else '')))
for _, t in res: print(t)
n = sum(1 for x, _ in res if x); print(f'{len(res) - n} of {len(res)} pass'); sys.exit(n != 0)
