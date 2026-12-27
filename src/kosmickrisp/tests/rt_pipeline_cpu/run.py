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
SHAPES = {  # name: depth, stages, scene, table record that is empty, launch
 'raygen only': (1, 'only.rgen', '-', ''), 'miss': (1, 'plain.rgen sky.rmiss', '-', ''), 'two misses': (1, 'two.rgen sky.rmiss sky2.rmiss', WALLS, ''),
 'closest hit': (1, 'plain.rgen sky.rmiss hit.rchit', WALLS, ''), 'any hit': (1, 'plain.rgen sky.rmiss hit.rchit +skip.rahit hit2.rchit +skip.rahit', SOFT, ''),
 'any hit stops': (1, 'plain.rgen sky.rmiss hit.rchit +stop.rahit hit2.rchit +skip.rahit', SOFT, ''), 'callable': (1, 'call.rgen leaf.rcall nest.rcall', '-', ''),
 'recursion': (3, 'plain.rgen sky.rmiss more.rchit more.rchit', WALLS, ''), 'recursion too deep': (2, 'plain.rgen sky.rmiss more.rchit more.rchit', WALLS, ''),
 'several hit groups': (3, 'two.rgen sky.rmiss sky2.rmiss hit.rchit more.rchit +skip.rahit', SOFT, ''), 'equal shaders': (1, 'plain.rgen sky.rmiss same1.rchit:1 same2.rchit:2', WALLS, ''),
 'intersection': (1, 'plain.rgen sky.rmiss hit.rchit +box.rint hit2.rchit +box.rint +skip.rahit', BOX, ''), 'many traces': (1, 'loop.rgen sky.rmiss hit.rchit hit2.rchit', WALLS, ''),
 'empty miss record': (1, 'plain.rgen sky.rmiss hit.rchit hit2.rchit', WALLS, 'm'), 'empty hit records': (1, 'plain.rgen sky.rmiss hit.rchit +skip.rahit hit2.rchit', SOFT, 'h'),
 'empty raygen record': (1, 'plain.rgen sky.rmiss', '-', 'r'),
 # legal launches that take long
 '31 levels': (31, 'plain.rgen sky.rmiss deep.rchit', 'deep:40', ''), '8000 any hits a ray': (1, 'plain.rgen sky.rmiss hit.rchit +count.rahit', 'many:8000', ''),
 '300000 traces a pixel': (1, 'long.rgen sky.rmiss hit.rchit', WALLS, '', (1, 1)), '12 levels of two rays': (12, 'plain.rgen sky.rmiss fork.rchit', 'deep:40', '', (2, 1))}
FORMS = {'stack': {'KK_KOSM_RT_INLINE': '0'}, 'default': {}}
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
    depth, stages = SHAPES[shape][:2] if shape != 'endless' else (1, 'endless.rgen sky.rmiss hit.rchit'); o = f'{work}/{shape}-{form}-{name}'.replace(' ', '_')
    d, t = kernel(o, depth, stages.split(), driver, form); open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):])
    must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
    open(o + '/handles', 'w').write(t + 'stack %d depth %d\n' % (int(re.search(r'stack (\d+)', t)[1]) + 64, depth))
    must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', o + '/cpu.ll', here + '/cpu.c', '-o', o + '/run', '-isysroot', sdk])); return o, 'inlined, ' in t
def launch(o, scene, empty, size, **env):
    e = {**os.environ, 'STEPS': str(bound), **env}
    if empty: e['EMPTY'] = empty
    try: r = run([o + '/run', o + '/handles', str(size[0]), str(size[1]), scene], env=e, timeout=50)
    except subprocess.TimeoutExpired: return 'TIME LIMIT', 1
    m = re.search(r'ENDLESS|BAD:? \w+|AddressSanitizer: [\w-]+|runtime error: .*', r.stdout + r.stderr)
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
def endless():
    try:
        o, _ = build('endless', 'stack', drv, 'new')
        r = run([o + '/run', o + '/handles', '8', '4', WALLS, '1000000'], env=dict(os.environ, STEPS='4096'), timeout=50); t = r.stdout
        ok = r.returncode == 0 and 'report 1' in t and len(re.findall(r'\d+:00000005', t)) == 32 and '00000006' not in t
        t0 = time.time(); r = run([o + '/run', o + '/handles', '1', '1', '-', '1000000000'], env=dict(os.environ, STEPS=str(bound)), timeout=50); full = r.returncode == 0 and 'report 1' in r.stdout
        return not (ok and full), f'{"PASS" if ok and full else "FAIL"} a launch that never ends: cut off at 4096 steps {ok}, at the real bound of {bound} {full} ({time.time() - t0:.1f} s on the CPU)'
    except Exception as e: return 1, 'FAIL a launch that never ends: ' + str(e)[-400:]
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
PARTED = {  # launches in parts: as above, and the rounds that there have to be at least
 'hits': (3, 'plain two shadow opaque only', 'sky.rmiss sky2.rmiss hit.rchit +skip.rahit hit2.rchit more.rchit +stop.rahit', SOFT, 2), 'boxes': (1, 'plain opaque', 'sky.rmiss hit.rchit +box.rint hit2.rchit +box.rint +skip.rahit', BOX, 1),
 'recursion': (3, 'plain', 'sky.rmiss more.rchit fork.rchit', WALLS, 4), '31 levels': (31, 'plain', 'sky.rmiss deep.rchit', 'deep:40', 30), 'callables': (1, 'call plain', 'sky.rmiss hit.rchit leaf.rcall nest.rcall', WALLS, 1),
 'many traces': (1, 'loop', 'sky.rmiss hit.rchit hit2.rchit', WALLS, 3)}
def compile_run(o, d, t, depth):
    os.makedirs(o, exist_ok=True); open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):])
    must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
    open(o + '/handles', 'w').write(t + 'stack %d depth %d\n' % (max(int(x) for x in re.findall(r'stack (\d+)', t)) + 64, depth))
    must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', o + '/cpu.ll', here + '/cpu.c', '-o', o + '/run', '-isysroot', sdk])); return o
def make(o, depth, stages, driver, split, **more):
    os.makedirs(o, exist_ok=True)
    for f in os.listdir(o):
        if f.endswith('.metallib'): os.unlink(f'{o}/{f}')
    env = dict(os.environ, KOSM_HOST=host, KK_DRIVER=driver, GUESTHOUSE_KOSM_ARCHIVE='', KK_KOSM_RT_DUMP=o, KK_KOSM_RT_STATS='1', KK_KOSM_RT_INLINE='0', KK_KOSM_RT_SPLIT=split, MallocScribble='1', MallocPreScribble='1', RECORD='1', **more)
    t = must(run([work + '/shape', str(depth)] + [re.sub(r'(\.r\w+)', r'\1.spv', s) for s in stages], env=env, cwd=work))
    if 'device destroyed' not in t.stdout: raise RuntimeError('the device was not destroyed')
    return [open(f'{o}/{f}', 'rb').read() for f in sorted(os.listdir(o)) if f.startswith('rt-')], t.stdout + t.stderr
def split(name):
    out = []; bad = 0; depth, rg, rest, scene = SPLITS[name]; rgens = rg.split(); base = f'{work}/split-{name}'.replace(' ', '_')
    try:
        stages = [r + '.rgen' for r in rgens] + rest.split(); libs, t = make(base, depth, stages, drv, '2'); kinds = list(dict.fromkeys(rgens))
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
        what = ', '.join(f'{g} {x}' for g, x in zip(kinds + ['all'], n))
    except Exception as e: bad += 1; what = str(e)[-600:]
    return bad, f'{"FAIL" if bad else "PASS"} split, {name}: shaders in each kernel: {what}' + ''.join('\n' + x for x in out[:6])
def in_parts(name):
    """A launch in parts (KK_KOSM_RT_PARTS): the head and the kernels of closest-hit shaders take turns, and it has to do what the kernel of all does."""
    out = []; bad = 0; depth, rg, rest, scene, step = PARTED[name]; rgens = rg.split(); base = f'{work}/parts-{name}'.replace(' ', '_'); turns = 0; what = ''; cut_off = False
    try:
        stages = [r + '.rgen' for r in rgens] + rest.split(); libs, t = make(base, depth, stages, drv, '2', KK_KOSM_RT_PARTS='2'); kinds = list(dict.fromkeys(rgens))
        r, rt = make(base + '-ref', depth, stages, ref or drv, '0'); r = compile_run(base + '-ref', r[0], rt, depth); order_ = re.findall(r'ray tracing (pipeline|head|hit kernel) of (\d+) stages, depth', t); hits = [i for i, x in enumerate(order_) if x[0] == 'hit kernel']; heads = [i for i, x in enumerate(order_) if x[0] == 'head']
        if len(heads) != len(kinds) or not hits or len(hits) > 4 or len(order_) != len(libs): raise RuntimeError(f'{order_}')
        def cpu(i, fn):
            o = f'{base}/{i}'; os.makedirs(o, exist_ok=True); d = libs[i]; open(o + '/k.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):]); must(run([L + 'llvm-dis', o + '/k.bc', '-o', o + '/k.ll'])); must(run([sys.executable, '-I', here + '/tocpu.py', o + '/k.ll', o + '/cpu.ll']))
            must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', '-Wno-override-module', '-c', o + '/cpu.ll', '-o', o + '/all.o', '-isysroot', sdk])); keep = {'_main_entrypoint'}
            u = {x.split()[-1] for x in must(run([L + 'llvm-nm', '-g', '--defined-only', o + '/all.o'])).stdout.splitlines() if ' ' in x} - keep; a = [f'--localize-symbol={x}' for x in u]
            must(run([L + 'llvm-objcopy', *a, f'--redefine-sym=_main_entrypoint=_{fn}', o + '/all.o', o + '/k.o'])); return o + '/k.o'
        whole = compile_run(base + '-whole', libs[max(i for i, x in enumerate(order_) if x[0] == 'pipeline')], t, depth); H = [cpu(i, f'hits_{n}') for n, i in enumerate(hits)]; spare = base + '/spare.c'; open(spare, 'w').write(''.join(f'void hits_{n}(void) {{ __builtin_trap(); }}\n' for n in range(len(hits), 4)))
        for g, i in zip(kinds, heads):
            o = f'{base}/run-{g}'; os.makedirs(o, exist_ok=True); open(o + '/handles', 'w').write(t + 'stack %d depth %d\n' % (max(int(x) for x in re.findall(r'stack (\d+)', rt)) + 64, depth))
            must(run([L + 'clang', '-O1', '-w', '-fsanitize=address,undefined', f'-DPARTS={len(hits)}', cpu(i, 'main_entrypoint'), *H, spare, here + '/cpu.c', '-o', o + '/run', '-isysroot', sdk])); k = rgens.index(g)
            for size in (8, 4), (32, 9): # the second gives each thread several places
                want = launch(r, scene, '', size, RG=str(k), DIRT='1')
                for env in {'DIRT': '1'}, {'DIRT': '2', 'BACK': '1'}:
                    got = launch(o, scene, '', size, RG=str(k), **env)
                    if got != want or got[1]: bad += 1; out.append(f'  {g} {size}: {got[0][:160]!r}, not {want[0][:160]!r}')
                turns = max(turns, int(re.search(r'(\d+) rounds', run([o + '/run', o + '/handles', str(size[0]), str(size[1]), scene], env=dict(os.environ, STEPS=str(bound), RG=str(k)), timeout=50).stderr)[1]))
            for e in 'mh': # a shader that nobody has returns at once, and a launch without an end reaches the same bound at the same place
                want = launch(r, scene, '', (8, 4), RG=str(k), FOREIGN=e); got = launch(o, scene, '', (8, 4), RG=str(k), FOREIGN=e)
                if got != want or got[1]: bad += 1; out.append(f'  {g}, foreign {e}: {got[0][:160]!r}, not {want[0][:160]!r}')
            want, got = ((re.findall(r'\d+:[0-9a-f]{8}|p\d+,\d+:\S+|report \d', x[0]), x[1]) for x in (launch(q_, scene, '', (8, 4), RG=str(k), **{'STEPS': '3'}) for q_ in (whole, o)))
            cut_off |= 'report 1' in got[0]
            if got != want: bad += 1; out.append(f'  {g}, bound of 3 steps: {got}'[:300] + f' not {want}'[:200])
            for e in 'rmh': # empty tables: the same as the kernel of all
                want = launch(r, scene, e, (8, 4), RG=str(k)); got = launch(o, scene, e, (8, 4), RG=str(k)); 
                if got != want: bad += 1; out.append(f'  {g}, empty {e}: {got[0][:160]!r}, not {want[0][:160]!r}')
        what = f'{len(kinds)} heads, {len(hits)} hit kernels, up to {turns} rounds'
        if step > 1 and not cut_off: bad += 1; out.append('  nothing reached the bound of 3 steps')
        if turns < step: bad += 1; out.append(f'  only {turns} rounds')
    except Exception as e: bad += 1; what = str(e)[-700:]
    return bad, f'{"FAIL" if bad else "PASS"} in parts, {name}: {what}' + ''.join('\n' + x for x in out[:6])
def values():
    """What the kernel of all reads of the root, some part has to read, too. Here only a closest-hit shader has its structure from a descriptor, and the head asks for that one's instances."""
    try:
        o = work + '/values'; libs, t = make(o, 2, 'address.rgen sky.rmiss more.rchit'.split(), drv, '2', KK_KOSM_RT_PARTS='2'); kind = re.findall(r'ray tracing (pipeline|head|hit kernel) of', t); read = {}
        for i, (k, d) in enumerate(zip(kind, libs)):
            open(f'{o}/{i}.bc', 'wb').write(d[d.index(b'\xde\xc0\x17\x0b'):]); must(run([L + 'llvm-dis', f'{o}/{i}.bc', '-o', f'{o}/{i}.ll'])); root = {int(x) for x in re.findall(r'add i64 %\d+, (\d+)$', open(f'{o}/{i}.ll').read(), flags=re.M)}; read.setdefault('all' if k == 'pipeline' else 'parts', []).append({x for x in root if 900 < x < 4096})
        gone = read['all'][-1] - set().union(*read['parts']); ok = not gone and len(read['all'][-1]) > 1
        return not ok, f'{"PASS" if ok else "FAIL"} in parts, values of the root: {len(read["all"][-1])}, that no part reads: {sorted(gone)}'
    except Exception as e: return 1, 'FAIL in parts, values of the root: ' + str(e)[-500:]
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
if os.environ.get('ONLY') == 'parts':
    with ThreadPoolExecutor(4) as pool: res = list(pool.map(in_parts, PARTED)) + [values()]
    print('\n'.join(t for _, t in res)); sys.exit(any(x for x, _ in res))
with ThreadPoolExecutor(4) as pool:
    e = pool.submit(endless); a = pool.submit(order, drv, 'new'); b = pool.submit(order, ref, 'ref') if ref else None; res = list(pool.map(one, SHAPES)); res.append(e.result()); a = a.result()
    if b'KK_KOSM_RT_SPLIT' in open(drv, 'rb').read(): res += list(pool.map(split, SPLITS)) + list(pool.map(in_parts, PARTED)) + [values(), grow(), step(), switches()]
    res.append((a != [1, 1], f'{"PASS" if a == [1, 1] else "FAIL"} the same bytes in six orders of the shaders: {a[0]} different kernels on the stack, {a[1]} by default' + (f' (reference: {b.result()})' if b else '')))
for _, t in res: print(t)
n = sum(1 for x, _ in res if x); print(f'{len(res) - n} of {len(res)} pass'); sys.exit(n != 0)
