import sys, collections, re
sys.path.insert(0, sys.path[0])
from prof import load
d = sys.argv[1]; blocks = sys.argv[2].split(','); queries = sys.argv[3:]
# query: "label=fileSubstr:funcRegex" ; matches any frame in the inline chain, or the real function
for b in blocks:
    rows = load(f'{d}/sym_{b}.tsv', f'{d}/nm.txt')
    tot = sum(r[1] for r in rows)
    out = []
    for q in queries:
        label, _, spec = q.partition('=')
        fsub, _, freg = spec.partition(':')
        rg = re.compile(freg)
        s = 0
        for pc, n, frames, real in rows:
            if any((fsub in f[1]) and rg.search(f[0]) for f in frames): s += n
        out.append('%s %.3f M (%.2f%%)' % (label, s / 1e6, 100.0 * s / tot))
    print(b, '%.1f M |' % (tot / 1e6), ' | '.join(out))
