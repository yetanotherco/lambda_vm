# Launch histogram by grid size for the GKR/zerocheck round kernels, with gap to the next kernel on the same stream.
import sqlite3, sys, collections, bisect
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
names = dict(c.execute("select id, value from StringIds"))
inv = {v: k for k, v in names.items()}
allk = c.execute("select start, end, streamId, shortName, gridX, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
bystream = collections.defaultdict(list)
for s, e, st, sn, gx, bx in allk:
    bystream[st].append((s, e, sn, gx, bx))
starts = {st: [r[0] for r in v] for st, v in bystream.items()}
kn = [k for k in names.values() if ('gkr' in k.lower() or 'zc_round' in k.lower()) and k in inv]
cnt = collections.Counter(r[3] for r in allk)
print("kernels matching gkr/zc_round:")
for k in sorted(kn, key=lambda k: -cnt[inv[k]]):
    if cnt[inv[k]]:
        tot = sum(r[1]-r[0] for r in allk if r[3]==inv[k])
        print(f"  {k:50s} n {cnt[inv[k]]:>7} tot {tot/1e9:.3f}s")
targets = sys.argv[2:] or ["gkr2_round_slot", "gkr_round_gruen_slot", "zc_round_gruen"]
for k in targets:
    if k not in inv: print(k, "absent"); continue
    kid = inv[k]
    g = collections.defaultdict(lambda: [0, 0, 0])  # n, ktime, gap
    for st, v in bystream.items():
        for i, (s, e, sn, gx, bx) in enumerate(v):
            if sn != kid: continue
            gap = v[i+1][0] - e if i + 1 < len(v) else 0
            row = g[(gx, bx)]; row[0] += 1; row[1] += e - s; row[2] += max(gap, 0)
    print(k)
    cum = [0, 0, 0]
    for key in sorted(g):
        n, kt, gp = g[key]; cum = [cum[0]+n, cum[1]+kt, cum[2]+gp]
        print(f"  grid {key[0]:>7} block {key[1]:>4}: n {n:>6} ktime {kt/1e9:.3f}s avg {kt/n/1e3:.1f}us gap {gp/1e9:.3f}s | cum n {cum[0]} ktime {cum[1]/1e9:.3f} gap {cum[2]/1e9:.3f}")
