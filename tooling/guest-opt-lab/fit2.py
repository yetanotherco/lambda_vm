import re, sys, collections
import statistics as st
def inv(M):
    n = len(M); A = [list(map(float, r)) + [1.0 if i == j else 0.0 for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c])); A[c], A[piv] = A[piv], A[c]
        d = A[c][c]; A[c] = [x / d for x in A[c]]
        for r in range(n):
            if r != c:
                f = A[r][c]; A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [r[n:] for r in A]
def ols(X, y):
    k = len(X[0]); n = len(y)
    XtX = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    Xty = [sum(X[i][a] * y[i] for i in range(n)) for a in range(k)]
    I = inv(XtX); beta = [sum(I[a][b] * Xty[b] for b in range(k)) for a in range(k)]
    res = [y[i] - sum(X[i][a] * beta[a] for a in range(k)) for i in range(n)]
    sd = (sum(r * r for r in res) / (n - k)) ** .5
    se = [sd * I[a][a] ** .5 for a in range(k)]
    return beta, se, sd
def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5
d = sys.argv[1]
def times(paths):
    m = {}
    for p in paths:
        for l in open(p):
            g = re.search(r'BLOCK (\d+): proving_time (\d+) ms \(cli wall (\d+) ms\) . cycles (\d+)', l)
            if g: m[int(g[1])] = (int(g[2]) / 1000, int(g[4]) / 1e6)
    return m
pair = times([f'{d}/logs/kra-aligned6.txt', f'{d}/logs/kra-aligned7.txt', f'{d}/logs/kra-older.txt'])
one = times([f'{d}/logs/n23-blocks.txt'])
perms = {}
for name in ('dryrun', 'recent', 'live5'):
    code = collections.defaultdict(set)
    for l in open(f'{d}/out/census/{name}.tsv'):
        b, cid, ln = l.split(); code[int(b)].add((cid, int(ln)))
    for l in open(f'{d}/out/census/{name}.tsv.nodes'):
        b, n, p = l.split(); b = int(b)
        cp = sum(ln // 136 + 1 for _, ln in code[b] if ln)
        perms[b] = (int(p), cp)
for label, tm in (('pair (Korea)', pair), ('one machine (n23)', one)):
    rows = [(tm[b][0], tm[b][1], perms[b][0] / 1e3, perms[b][1] / 1e3) for b in perms if b in tm]
    if len(rows) < 10: print(label, 'only', len(rows), 'blocks'); continue
    y = [r[0] for r in rows]; cyc = [r[1] for r in rows]; nodep = [r[2] for r in rows]; codep = [r[3] for r in rows]
    wit = [a + b for a, b in zip(nodep, codep)]
    print('%s: %d blocks; median t %.2f s, cycles %.1f M, witness perms %.1f k (nodes %.1f k, codes %.1f k); corr(cycles, perms) %.2f' % (
        label, len(rows), st.median(y), st.median(cyc), st.median(wit), st.median(nodep), st.median(codep), corr(cyc, wit)))
    for nm, X in (('cycles only', [[1, c] for c in cyc]), ('cycles + witness perms', [[1, c, w] for c, w in zip(cyc, wit)]),
                  ('cycles + node perms + code perms', [[1, c, a, b] for c, a, b in zip(cyc, nodep, codep)])):
        beta, se, sd = ols(X, y)
        print('   %-34s' % nm, ' '.join('%.4f(+-%.4f)' % (b, e) for b, e in zip(beta, se)), ' resid sd %.3f' % sd)
