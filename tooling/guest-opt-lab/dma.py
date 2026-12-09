import sys, collections, re
d = sys.argv[1]; b = sys.argv[2]
def fn(name):
    name = re.sub(r'::<.*', '', name); name = re.sub(r'^<(.*)>$', r'\1', name); name = re.sub(r'<(.*?)>', r'\1', name)
    return name
def read(path):
    m = {}
    for l in open(path):
        stack, _, n = l.rstrip('\n').rpartition(' '); m[stack] = int(n)
    return m
cyc = read(f'{d}/prof_{b}.cycles.folded'); dma = read(f'{d}/prof_{b}.dma.folded')
agg = collections.Counter(); tot = 0
for stack, n in dma.items():
    rows = n - cyc.get(stack, 0)
    if rows <= 0: continue
    parts = []; depth = 0; cur = ''
    for ch in stack:
        if ch == '<': depth += 1
        elif ch == '>': depth -= 1
        if ch == ';' and depth == 0: parts.append(cur); cur = ''
        else: cur += ch
    parts.append(cur)
    names = [fn(p) for p in parts]
    # innermost frames that are not the copy routines themselves
    core = [n_ for n_ in names if n_ not in ('memcpy', 'memmove', 'memset', '_start', 'main')]
    key = ' <- '.join(reversed(core[-2:]))
    agg[key] += rows; tot += rows
print(b, 'COPY rows', tot)
for k, v in agg.most_common(28): print('%9d %5.1f%%  %s' % (v, 100.0 * v / tot, k[:230]))
