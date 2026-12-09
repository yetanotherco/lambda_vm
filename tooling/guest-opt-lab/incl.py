import sys, collections, re
f = sys.argv[1]; depth = int(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 50
def fn(name):
    name = re.sub(r'::<.*', '', name); name = re.sub(r'^<(.*)>$', r'\1', name); name = re.sub(r'<(.*?)>', r'\1', name)
    name = re.sub(r' as [\w:]+', '', name)
    return name
agg = collections.Counter(); tot = 0
for l in open(f):
    stack, _, n = l.rstrip('\n').rpartition(' '); n = int(n); tot += n
    # split on ';' not inside <>
    parts = []; d = 0; cur = ''
    for ch in stack:
        if ch == '<': d += 1
        elif ch == '>': d -= 1
        if ch == ';' and d == 0: parts.append(cur); cur = ''
        else: cur += ch
    parts.append(cur)
    agg[' ; '.join(fn(p) for p in parts[:depth])] += n
print('total', tot)
for k, v in agg.most_common(top): print('%10d %5.2f%%  %s' % (v, 100.0 * v / tot, k[:260]))
