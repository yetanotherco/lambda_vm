# E-TAIL probe: exact transcriptions of StackedLayout::build / stack_height
# (crypto/multilinear/src/stacking.rs:80, crypto/stark/src/multilinear_table.rs:704-735)
# and argue_plan_packed (batched.rs:198) over the census lane's real tail groups.
import re, sys, collections
LOG = sys.argv[1]
CAP = 27  # census header: stack 27
BIN_LOG = 26; TREE_LOG = 22  # BATCHED = batched(26), GkrPack::PRODUCTION = Chunks{22}
blocks = collections.OrderedDict(); cur = None
for line in open(LOG):
    m = re.match(r"CENSUS FILE .*/(\d+)-input_(\d+)\.proof", line)
    if m: cur = m.group(1)+"-"+m.group(2); blocks[cur] = collections.OrderedDict(); continue
    m = re.match(r"CENSUS T (\d+) (\d+) (\S+) (\d+) (\d+)", line)
    if m and cur:
        g, idx, name, w, n = int(m[1]), int(m[2]), m[3], int(m[4]), int(m[5])
        blocks[cur].setdefault(g, []).append((name.split('[')[0], name, w, n))
def stack_height(shapes):
    cells = sum(w << n for w, n in shapes)
    want = (cells - 1).bit_length() if cells > 1 else 0
    return max(min(want, CAP), max(n for w, n in shapes))
def layout(shapes):
    ns = stack_height(shapes); cap = 1 << ns; poly = 0; cur = 0; out = []
    for w, n in shapes:
        first = None
        for _ in range(w):
            size = 1 << n; al = -(-cur // size) * size
            if al + size > cap: poly += 1; cur = size; pl = (poly, 0)
            else: cur = al + size; pl = (poly, al)
            if first is None: first = pl
        out.append(first)
    return ns, poly + 1, out
def chunking(n, m):
    import math
    whole_slot = max(0, (m - 1).bit_length()); best = (whole_slot, 1)
    cost = lambda c: (c[1] << (n + c[0])) + (c[1] - 1) * (1 << TREE_LOG)
    if m >= 2:
        for s in range(whole_slot - 1, -1, -1):
            c = (s, -(-m // (1 << s)))
            if cost(c) < cost(best): best = c
        cv = (best[1] - 1).bit_length() if best[1] > 1 else 0
        if best[0] + cv != whole_slot: best = (whole_slot, 1)
    return best
def bins(tables, inter):
    cap = 1 << BIN_LOG
    units = []
    for t, (k, nm, w, n) in enumerate(tables):
        s, c = chunking(n, inter(k, w)); units.append(c << (n + s))
    order = sorted(range(len(tables)), key=lambda t: (-units[t], t)); bs = []
    for t in order:
        c = units[t]
        if c >= cap: bs.append([[t], c, False]); continue
        for b in bs:
            if b[2] and b[1] + c <= cap: b[0].append(t); b[1] += c; break
        else: bs.append([[t], c, True])
    return [sorted(b[0]) for b in bs]
# MODEL for interactions (not in the census log): m = max(2, width//4). Sensitivity: m = max(2, width//8).
INTER = {'w4': lambda k, w: max(2, w // 4), 'w8': lambda k, w: max(2, w // 8)}
FULL = {'KECCAK_RND', 'LOCAL_BYTES'}
def is_tail(tabs): return len({k for k, *_ in tabs} - FULL) >= 4
want = [b for b in blocks if b.split('-')[1] in ('25475471', '25481021', '26427147')][:3]
rec = collections.defaultdict(list)  # (kind,n) -> contexts
for b in want:
    for g, tabs in blocks[b].items():
        if not is_tail(tabs): continue
        shapes = [(w, n) for _, _, w, n in tabs]
        ns, npolys, pls = layout(shapes)
        bb = {mk: bins(tabs, f) for mk, f in INTER.items()}
        # C-phase factor values: one ext (24 B) a factor; MODEL factors = width. G-phase: 48 B a tree.
        off_c = 0; off_g = 0
        for t, (k, nm, w, n) in enumerate(tabs):
            mates = {mk: tuple(sorted((tabs[u][0], tabs[u][3]) for u in next(x for x in bb[mk] if t in x) if u != t)) for mk in bb}
            binidx = {mk: next(i for i, x in enumerate(bb[mk]) if t in x) for mk in bb}
            rec[(k, n)].append(dict(block=b, group=g, pos=t, ntab=len(tabs), nstack=ns, npolys=npolys,
                place=pls[t], cphase=off_c % 64, mates=mates, binidx=binidx))
            off_c += 24 * w
        print(f"{b} g{g}: {len(tabs)} tables, n_stack {ns}, polys {npolys}, bins(w4) {len(bb['w4'])} sizes {[len(x) for x in bb['w4']]}, C-segment {off_c} B")
# Context comparison: every (kind, n) table that sits in tail groups in >= 2 contexts.
tot = 0; diff = collections.Counter()
for key, ctx in rec.items():
    if len(ctx) < 2: continue
    a = ctx[0]
    for c in ctx[1:]:
        tot += 1
        for f in ('pos', 'nstack', 'npolys', 'place', 'cphase'):
            if a[f] != c[f]: diff[f] += 1
        for mk in INTER:
            if a['mates'][mk] != c['mates'][mk]: diff['binmates_'+mk] += 1
print(f"\nPAIRS same (kind,n) in two tail contexts: {tot}")
for f, v in sorted(diff.items()): print(f"  differs in {f}: {v}/{tot} ({100*v/tot:.0f}%)")
# Same group, one table prepended (a different table before it): take the first tail group of the first block.
b = want[0]; g, tabs = next((g, t) for g, t in blocks[b].items() if is_tail(t))
extra = ('MUL', 'MUL[x]', 26, 14)
for name, tt in (('as is', tabs), ('MUL 2^14 prepended', [extra] + tabs)):
    shapes = [(w, n) for _, _, w, n in tt]; ns, np_, pls = layout(shapes); bb = bins(tt, INTER['w4'])
    sh = 1 if tt is not tabs else 0
    print(f"\n{name}: n_stack {ns} polys {np_}")
    off = 0
    for t, (k, nm, w, n) in enumerate(tt):
        bi = next(i for i, x in enumerate(bb) if t in x)
        print(f"  {nm:16s} 2^{n:<2d} w{w:<5d} place {pls[t]} bin {bi} binsize {len(bb[bi])} C-phase {off%64}")
        off += 24 * w
