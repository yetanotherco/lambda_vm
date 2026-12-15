# Small gkr2_round_slot launches: duration when no other-stream kernel overlaps vs when one does.
import sqlite3, sys, collections, bisect
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
names = dict(c.execute("select id, value from StringIds")); inv = {v: k for k, v in names.items()}
for kname in ["gkr2_round_slot", "gkr_round_gruen_slot"]:
    kid = inv[kname]
    allk = c.execute("select start, end, streamId, gridX, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    st = [r[0] for r in allk]
    maxdur = max(r[1]-r[0] for r in allk)
    by = collections.defaultdict(lambda: ([], []))
    for r in allk:
        if r[4] != kid or r[3] > 16: continue
        i = bisect.bisect_left(st, r[0] - maxdur)
        busy = 0
        while i < len(allk) and allk[i][0] < r[1]:
            if allk[i][1] > r[0] and allk[i][2] != r[2] and allk[i][4] != kid: busy += allk[i][3]
            i += 1
        by[r[3]][0 if busy == 0 else 1].append(r[1]-r[0])
    print(kname)
    for g in sorted(by):
        iso, con = by[g]
        f = lambda v: (len(v), sorted(v)[len(v)//2]/1e3 if v else 0, sorted(v)[len(v)//10]/1e3 if v else 0)
        print(f"  grid {g:>3}: idle-card n/p50/p10 {f(iso)}  contended n/p50/p10 {f(con)}")
