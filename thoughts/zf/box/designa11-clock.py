import re, sys
# designa11-clock.py coord.log [worker.log]: per block, the coordinator's terms after its base end (driver clock)
# and the worker's leaf-0 clock. Times in s; "+x" = after the coordinator's base end.
def fl(x): return float(x)
def parse(path):
    blocks = []; cur = {}
    for line in open(path, errors='replace'):
        m = re.search(r'R2 PAIR TIMES \(driver clock, from assembly\): planned ([0-9.]+) emitted ([0-9.]+) \(walk ([0-9.]+) compile ([0-9.]+)\) base end ([0-9.]+) level 1 built ([0-9.]+)', line)
        if m: cur.update(planned=fl(m[1]), emitted=fl(m[2]), base=fl(m[5]), built=fl(m[6])); continue
        m = re.search(r'R2 PAIR TIMES level (\d+): execute ([0-9.]+)-([0-9.]+) fill ([0-9.]+) prove ([0-9.]+) end ([0-9.]+)', line)
        if m: cur.setdefault('lv', {})[int(m[1])] = tuple(map(fl, m.groups()[1:])); continue
        m = re.search(r'CLUSTER STAGE C (\S+) attempt-start', line)
        if m: cur['dig'] = m[1]; continue
        m = re.search(r'A7 CUTS counted in ([0-9.]+) s', line)
        if m: cur['cuts'] = fl(m[1]); continue
        m = re.search(r'A10 TIMES leaf 1: walk ([0-9.]+) s compile ([0-9.]+) s validate ([0-9.]+) s', line)
        if m: cur['walk'], cur['compile'], cur['validate'] = map(fl, m.groups()); continue
        m = re.search(r'A7 LEAF 1 emitted \d+ instrs in ([0-9.]+) s \(setup ([0-9.]+) s\)', line)
        if m: cur['emit1'], cur['setup1'] = map(fl, m.groups()); continue
        m = re.search(r'A7 L1CACHE hit', line)
        if m: cur['l1hit'] = 1; continue
        m = re.search(r'A7 PAIR leaf 1 proved at ([0-9.]+); leaf 0 \((\d+) B\) in at ([0-9.]+)', line)
        if m: cur['l1p'], cur['l0in'] = fl(m[1]), fl(m[3]); continue
        m = re.search(r'A7 PAIR join cache (hit|miss) (.*?) setup ([0-9.]+) s arenas\+commit ([0-9.]+) s', line)
        if m: cur['join'] = m[1]; cur['jstream'] = 'stream' in m[2]; cur['jsetup'] = fl(m[3]); cur['jcommit'] = fl(m[4]); continue
        m = re.search(r'A11 JOIN (.*)', line)
        if m: cur.setdefault('a11', []).append(m[1].strip()[:160]); continue
        m = re.search(r'^BLOCK SERIES (\d+)/\d+: \S+input_(\d+)\.bin · levels ([0-9.]+)s.*· (pair|alone)', line)
        if m:
            cur.update(n=int(m[1]), blk=m[2], total=fl(m[3]), mode=m[4]); blocks.append(cur); cur = {}
    return blocks
def worker(path):
    out = {}; cur = {}; last = None
    for line in open(path, errors='replace'):
        m = re.search(r'CLUSTER STAGE W0 (\S+) level1-share-done', line)
        if m and last is not None: out[m[1]] = last; last = None; continue
        m = re.search(r'A10 LAZYCUT leaf 0 emitted \d+ instrs in ([0-9.]+) s', line)
        if m: cur['lazy'] = fl(m[1]); continue
        m = re.search(r'A7 WORKER leaf 0: program ([0-9.]+) prepared ([0-9.]+) \| first words ([0-9.]+) landed ([0-9.]+) executed ([0-9.]+) filled ([0-9.]+) \| committed ([0-9.]+) proved ([0-9.]+) sent ([0-9.]+)', line)
        if m:
            cur.update(zip(['program', 'prepared', 'first', 'landed', 'executed', 'filled', 'committed', 'proved', 'sent'], map(fl, m.groups())))
            last = cur; cur = {}
    return out
B = parse(sys.argv[1]); W = worker(sys.argv[2]) if len(sys.argv) > 2 else {}
for b in B:
    s = f"{b['n']:>2} {b['blk']} {b['mode'][:4]} levels {b['total']:6.2f}"
    if 'base' in b:
        d = b['base']; lv = b.get('lv', {})
        l1 = lv.get(1)
        s += (f" | base {d:5.2f} emitted {b['emitted']-d:+.2f} (planned {b['planned']-d:+.2f}; cuts {b.get('cuts', 0):.2f} walk {b.get('walk', 0):.2f}"
              f" compile {b.get('compile', 0):.2f} validate {b.get('validate', 0):.2f} setup {b.get('setup1', 0):.2f}{' L1HIT' if b.get('l1hit') else ''})")
        if l1: s += f" | L1 exec {l1[0]-d:+.2f}..{l1[1]-d:+.2f} prove {l1[3]:.2f} proved {l1[4]-d:+.2f}"
        if 'l0in' in b: s += f" | leaf0 in {b['l0in']-d:+.2f}"
        if 'join' in b: s += f" | join {b['join']}{' streamed' if b['jstream'] else ''} setup {b['jsetup']:.2f} commit {b['jcommit']:.2f}"
        for k in sorted(lv):
            if k >= 2: s += f" | L{k} x{lv[k][2]:.2f} p{lv[k][3]:.2f} end {lv[k][4]-d:+.2f}"
        if b.get('dig') in W:
            w = W[b['dig']]
            s += (f" || W lazy {w.get('lazy', 0):.2f} program {w['program']:.2f} prepared {w['prepared']:.2f} filled {w['filled']:.2f}"
                  f" committed {w['committed']:.2f} proved {w['proved']:.2f} (commit->proved {w['proved']-w['committed']:.2f})")
        for a in b.get('a11', []): s += f" || {a}"
    print(s)
