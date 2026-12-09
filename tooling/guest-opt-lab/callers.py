import sys, collections, re
sys.path.insert(0, sys.path[0])
from prof import load
d = sys.argv[1]; b = sys.argv[2]; pat = sys.argv[3]; depth = int(sys.argv[4]) if len(sys.argv) > 4 else 3
rows = load(f'{d}/sym_{b}.tsv', f'{d}/nm.txt')
agg = collections.Counter(); outer = collections.Counter(); tot = 0; all_ = 0
for pc, n, frames, real in rows:
    all_ += n
    names = [f[0] for f in frames]
    idx = [i for i, nm in enumerate(names) if re.search(pat, nm)]
    if not idx: continue
    i = idx[0]; tot += n
    agg[' <- '.join(names[i + 1:i + 1 + depth])] += n
    outer[real] += n
print('total for', pat, tot, '= %.2f%% of' % (100.0 * tot / all_), all_)
for k, v in agg.most_common(30): print('%9d %5.1f%%  %s' % (v, 100.0 * v / tot, k[:200]))
print('--- by real (outermost) function')
for k, v in outer.most_common(45): print('%9d %5.1f%%  %s' % (v, 100.0 * v / tot, k[:160]))
