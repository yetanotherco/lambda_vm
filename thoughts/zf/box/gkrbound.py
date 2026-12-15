# Layer boundaries on the GKR main thread: between a grid-1/128 gkr2_round_slot launch (a layer's last
# card round) and the thread's next gkr2_round_slot launch: CUDA API time by call, kernels launched, host gap.
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
names = dict(c.execute("select id, value from StringIds")); inv = {v: k for k, v in names.items()}
kid = inv["gkr2_round_slot"]
rows = c.execute("""select r.globalTid, r.start, r.end, k.gridX, k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k
  join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId where k.shortName=? order by r.start""", (kid,)).fetchall()
main = collections.Counter(r[0] for r in rows).most_common(1)[0][0]
v = [r for r in rows if r[0] == main]
api = c.execute("""select r.start, r.end, r.nameId, k.shortName from CUPTI_ACTIVITY_KIND_RUNTIME r
  left join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId = r.correlationId where r.globalTid=? order by r.start""", (main,)).fetchall()
import bisect
ast = [a[0] for a in api]
tot_gap = 0; n = 0; calls = collections.Counter(); calltime = collections.Counter(); kern = collections.Counter(); apitime = 0
for a, b in zip(v, v[1:]):
    if not (a[3] == 1 and a[4] == 128): continue
    span = b[1] - a[2]
    if span > 2_000_000: continue
    n += 1; tot_gap += span
    i = bisect.bisect_right(ast, a[2]); j = bisect.bisect_left(ast, b[1])
    for x in api[i:j]:
        nm = names.get(x[2], "?"); calls[nm] += 1; calltime[nm] += x[1] - x[0]; apitime += x[1] - x[0]
        if x[3] is not None: kern[names.get(x[3], "?")] += 1
print(f"boundaries {n}, total span {tot_gap/1e9:.3f}s, avg {tot_gap/max(n,1)/1e3:.1f}us, CUDA API time inside {apitime/1e9:.3f}s")
print("API calls (count, total s):")
for nm, k in calltime.most_common(12): print(f"  {nm:45s} {calls[nm]:>7} {k/1e9:.3f}")
print("kernels launched inside (count):")
for nm, k in kern.most_common(15): print(f"  {nm:45s} {k:>7}")
