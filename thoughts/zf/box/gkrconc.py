# Concurrency of small gkr2_round_slot launches: streams, host threads, overlap, and round bursts.
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
names = dict(c.execute("select id, value from StringIds")); inv = {v: k for k, v in names.items()}
kid = inv["gkr2_round_slot"]
rows = c.execute("""select k.start, k.end, k.streamId, k.gridX, k.blockX, r.globalTid, r.start, r.end
  from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId
  where k.shortName=? order by k.start""", (kid,)).fetchall()
small = [r for r in rows if r[3] <= 16]
print("all", len(rows), "small", len(small))
print("streams (small):", collections.Counter(r[2] for r in small).most_common(12))
print("host threads (small):", len(set(r[5] for r in small)), collections.Counter(r[5] for r in small).most_common(6))
# queue delay: kernel start - launch call end
qd = sorted(r[0] - r[7] for r in small)
print("launch-call-end -> kernel-start us p10/p50/p90:", qd[len(qd)//10]/1e3, qd[len(qd)//2]/1e3, qd[9*len(qd)//10]/1e3)
dur = sorted(r[1]-r[0] for r in small)
print("small kernel dur us p10/p50/p90:", dur[len(dur)//10]/1e3, dur[len(dur)//2]/1e3, dur[9*len(dur)//10]/1e3)
# per host thread, successive small launches: interval between launch calls
byt = collections.defaultdict(list)
for r in small: byt[r[5]].append(r)
iv = []
same_grid_burst = collections.Counter()
for t, v in byt.items():
    v.sort(key=lambda r: r[6])
    for a, b in zip(v, v[1:]):
        iv.append(b[6] - a[6])
iv.sort()
print("interval between successive small launch calls on one thread us p10/p50/p90:", iv[len(iv)//10]/1e3, iv[len(iv)//2]/1e3, iv[9*len(iv)//10]/1e3)
# overlap with other kernels (any) while a small gkr2 runs
allk = c.execute("select start, end, streamId, gridX, blockX from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
import bisect
st = [r[0] for r in allk]
ov = []
for r in small[::20]:
    i = bisect.bisect_left(st, r[0] - 50_000_000)
    n = 0; blocks = 0
    while i < len(allk) and allk[i][0] < r[1]:
        if allk[i][1] > r[0] and allk[i][2] != r[2]:
            n += 1; blocks += allk[i][3]
        i += 1
    ov.append((n, blocks))
ns = sorted(o[0] for o in ov); bs = sorted(o[1] for o in ov)
print("other-stream kernels overlapping a small gkr2 launch p10/p50/p90:", ns[len(ns)//10], ns[len(ns)//2], ns[9*len(ns)//10], "their grid blocks p50/p90:", bs[len(bs)//2], bs[9*len(bs)//10])
print("fraction with zero overlap:", sum(1 for o in ov if o[0] == 0) / len(ov))
# isolated small launches' duration
iso = []
for r in small:
    pass
