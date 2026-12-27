#!/usr/bin/env python3
# Copyright 2026 Guesthouse contributors
# SPDX-License-Identifier: MIT
"""frame_time.py FILE [FROM TO] [--rows N]: what the GPU's time in a frame goes to.

FILE is what KK_KOSM_PASS_FILE named, of a run with KK_KOSM_GPU_TIME=1, or =N to
have it on and off every N seconds, which also shows what the measuring costs.
FROM and TO are seconds since the file's first line. Without them the table is of
everything, menus too, and a list of the frame time every 10 s helps to choose.
A frame is a render pass onto the window's image. Reads only."""
import argparse, collections, re, sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('file'); p.add_argument('start', nargs='?', type=float); p.add_argument('end', nargs='?', type=float)
p.add_argument('--rows', type=int, default=40)
o = p.parse_args()

def fields(line):
    return {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)(?=\s|$)', line)}

first, windows, passes, now = None, [], [], {}
for line in open(o.file, errors='replace'):
    if line.startswith('kosm-gpu-row-v1 ') and ' name=' in line:
        head, name = line.rstrip('\n').split(' name=', 1)
        v = fields(head)
        if v.get('q') in now:
            now[v['q']][1].append((name, v))
    elif line.startswith(('kosm-gpu-v1 ', 'kosm-pass-v1 ')):
        v = fields(line)
        if 'ms' not in v:
            continue  # a line cut off when the program was ended
        first = v['ms'] if first is None else first
        v['t'] = (v['ms'] - first) / 1e3
        if line.startswith('kosm-gpu'):
            now[v['q']] = (v, [])
            windows.append(now[v['q']])
        else:
            passes.append(v)
if not windows:
    sys.exit('no time stamps in this file: was KK_KOSM_GPU_TIME set, and does the helper have time stamps?')

if o.start is None:
    slots = collections.OrderedDict()
    for v, _ in windows:
        slots.setdefault(int(v['t'] // 10), collections.Counter()).update(frames=v['frames'], us=v['all_us'])
    print('from s  frames  GPU ms a frame')
    for k, c in slots.items():
        print('%6d %7d %9s' % (k * 10, c['frames'], '%.1f' % (c['us'] / c['frames'] / 1e3) if c['frames'] else '-'))
    print()

inside = [w for w in windows if (o.start is None or w[0]['t'] >= o.start) and (o.end is None or w[0]['t'] <= o.end)]
sums, rows = collections.Counter(), collections.defaultdict(collections.Counter)
for v, r in inside:
    sums.update({k: v.get(k, 0) for k in ('frames', 'all_us', 'idle_us', 'answer_us', 'stamps', 'missing', 'again', 'buffers', 'left_out')})
    for name, x in r:
        rows[name].update({k: x[k] for k in ('us', 'fragment_us', 'times', 'draws')})
if not sums['frames']:
    sys.exit('no frame in this window: nothing was drawn into a window')
f = sums['frames']
rows['(nothing to do: between submissions)'].update(us=sums['idle_us'])
rows['(nothing to do: a cut before a launch of rays)'].update(us=sums['answer_us'])
known = sum(c['us'] for c in rows.values())
print('%d frames, %.2f ms a frame on the GPU\'s clock' % (f, sums['all_us'] / f / 1e3))
print('\n%9s %6s %8s %8s  %s' % ('ms/frame', 'share', 'times', 'draws', 'step'))
order = sorted(rows.items(), key=lambda r: -r[1]['us'])
line = '%9.3f %5.1f%% %8.1f %8.1f  %s'
show = lambda name, c: print(line % (c['us'] / f / 1e3, 100 * c['us'] / max(sums['all_us'], 1), c['times'] / f, c['draws'] / f, name))
for name, c in order[:o.rows]:
    show(name, c)
if order[o.rows:]:
    rest = collections.Counter()
    for _, c in order[o.rows:]:
        rest.update(c)
    show('(%d more)' % len(order[o.rows:]), rest)
print(line % (known / f / 1e3, 100 * known / max(sums['all_us'], 1), 0, 0, 'all rows'))

kinds = collections.defaultdict(collections.Counter)
for name, c in rows.items():
    kinds[re.match(r'\(nothing|rays|pass|dispatch|builds|compute|other|', name).group() or name].update(c)
label = {'(nothing': 'nothing to do', 'rays': 'launches of rays', 'pass': 'render passes', 'dispatch': "the program's dispatches",
         'builds': 'builds of acceleration structures', 'compute': 'compute for the draws of a pass (geometry shaders and the like)',
         'other': 'copies, and the driver\'s compute elsewhere'}
print('\nby kind')
for k, c in sorted(kinds.items(), key=lambda r: -r[1]['us']):
    show(label.get(k, k), c)
passes_us = sum(c['us'] for n, c in rows.items() if n.startswith('pass')); fragment = sum(c['fragment_us'] for n, c in rows.items() if n.startswith('pass'))
print('\nchecks: render passes by their second reading (fragment stage) %.2f ms, by the first %.2f; %d stamps, %d without a time of their own (never submitted, or done during earlier work), %d recordings read too late'
      % (fragment / f / 1e3, passes_us / f / 1e3, sums['stamps'], sums['missing'], sums['again']))

if sums['left_out']:
    print('NOT ALL IS MEASURED: %d of %d command buffers (%.1f%%) had no room for time stamps, or may run twice at a time. Their time is missing above.'
          % (sums['left_out'], sums['buffers'], 100 * sums['left_out'] / max(sums['buffers'], 1)))

# On against off, second by second, from the driver's own counts of frames.
sides, before = {0: [0, 0.0], 1: [0, 0.0]}, {}
for v in passes:
    t, q = v['t'], v['q']
    if q in before and v['buffers'] and v['swap'] and (o.start is None or before[q] >= o.start) and (o.end is None or t <= o.end):
        share = v.get('gpu_buffers', 0) / v['buffers']
        if share > .8 or share < .2:
            side = sides[1 if share > .5 else 0]
            side[0] += v['swap']; side[1] += t - before[q]
    before[q] = t
if all(s[0] for s in sides.values()):
    on, off = (1e3 * sides[k][1] / sides[k][0] for k in (1, 0))
    print('what measuring costs: %.1f ms a frame with it, %.1f without, %+.1f' % (on, off, on - off))
else:
    print('what measuring costs: not in this run; KK_KOSM_GPU_TIME=4 turns it on and off every 4 s')
