import sys, collections, re
f = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else 'inner'
agg = collections.Counter(); tot = 0
for l in open(f):
    pc, n, chain = l.rstrip('\n').split('\t')
    n = int(n); tot += n
    frames = chain.split('|')
    def fn(fr): 
        name = fr.split('@')[0]
        name = re.sub(r'::<.*', '', name)   # strip generics
        name = re.sub(r'<(.*?)>', r'\1', name)
        return name
    if mode == 'inner': key = fn(frames[0])
    elif mode == 'outer': key = fn(frames[-1])
    elif mode == 'file': key = frames[0].split('@')[1].rsplit(':', 1)[0]
    agg[key] += n
print('total', tot)
for k, v in agg.most_common(int(sys.argv[3]) if len(sys.argv) > 3 else 60):
    print('%10d %5.2f%%  %s' % (v, 100.0 * v / tot, k[:150]))
