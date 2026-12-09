import sys, collections, statistics as st
d = sys.argv[1]
def load(name):
    blocks = collections.defaultdict(list)
    for l in open(f'{d}/{name}.tsv'):
        b, cid, ln = l.split(); blocks[int(b)].append((cid, int(ln)))
    return blocks
def perms(ln): return ln // 136 + 1
train = load('recent'); test = load('dryrun'); live = load('live5')
print('train blocks', len(train), min(train), max(train), '| test blocks', len(test), min(test), max(test), '| live', sorted(live))
size = {}; freq = collections.Counter(); tot = collections.Counter()
for b, codes in train.items():
    seen = set()
    for cid, ln in codes:
        if cid in seen or ln == 0: continue
        seen.add(cid); size[cid] = ln; freq[cid] += 1; tot[cid] += perms(ln)
allp = [sum(perms(l) for c, l in set(cs) if l) for cs in train.values()]
allb = [sum(l for c, l in set(cs)) for cs in train.values()]
print('train: distinct codes %d, total bytes %.1f MB; per block: codes median %d, code bytes median %.2f MB, code perms median %d' % (
    len(size), sum(size.values()) / 1e6, st.median(len(set(cs)) for cs in train.values()), st.median(allb) / 1e6, st.median(allp)))
# rank by perms saved per dictionary byte? Rank by total perms (benefit); report by size budget
ranked = sorted(tot, key=lambda c: -tot[c])
def cover(blocks, dic):
    fr = []
    for b, cs in blocks.items():
        cs = set(c for c in cs if c[1])
        t = sum(perms(l) for c, l in cs); h = sum(perms(l) for c, l in cs if c in dic)
        if t: fr.append((h / t, h, t))
    fr.sort()
    return fr
print('| dictionary (top codes by train perms) | size | train coverage median | held-out (113 later blocks) median / p10 / p90 | perms saved per held-out block, median | live 5 blocks |')
print('|---|---:|---:|---:|---:|---|')
for budget in (0.25e6, 0.5e6, 1e6, 2e6, 4e6, 8e6, 16e6, 1e12):
    dic = set(); used = 0
    for c in ranked:
        if used + size[c] > budget: continue
        dic.add(c); used += size[c]
    tr = cover(train, dic); te = cover(test, dic); lv = cover(live, dic)
    q = lambda fr, p: fr[min(len(fr) - 1, int(len(fr) * p))][0]
    print('| %d codes | %.2f MB | %.0f%% | %.0f%% / %.0f%% / %.0f%% | %d of %d | %s |' % (
        len(dic), used / 1e6, 100 * q(tr, .5), 100 * q(te, .5), 100 * q(te, .1), 100 * q(te, .9),
        st.median(h for _, h, _ in te), st.median(t for _, _, t in te),
        ' '.join('%.0f%%' % (100 * f) for f, _, _ in sorted(lv))))
# how concentrated: frequency of codes
fr = sorted(freq.values(), reverse=True)
print('codes seen in >=50%% of train blocks: %d; >=10%%: %d; >=2 blocks: %d; once: %d' % (
    sum(1 for f in fr if f >= 150), sum(1 for f in fr if f >= 30), sum(1 for f in fr if f >= 2), sum(1 for f in fr if f == 1)))
