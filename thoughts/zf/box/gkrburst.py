# Round bursts on the main host thread: all gkr2_round_slot launches (any grid) grouped by launch-call gaps.
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); c = db.cursor()
names = dict(c.execute("select id, value from StringIds")); inv = {v: k for k, v in names.items()}
kid = inv["gkr2_round_slot"]
rows = c.execute("""select k.start, k.end, k.streamId, k.gridX, r.globalTid, r.start, r.end
  from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId
  where k.shortName=? order by r.start""", (kid,)).fetchall()
main = collections.Counter(r[4] for r in rows).most_common(1)[0][0]
v = [r for r in rows if r[4] == main]
bursts = []; cur = [v[0]]
for a, b in zip(v, v[1:]):
    if b[5] - a[6] < 20_000: cur.append(b)
    else: bursts.append(cur); cur = [b]
bursts.append(cur)
print("main-thread launches", len(v), "bursts", len(bursts))
sz = collections.Counter(len(b) for b in bursts)
print("burst sizes:", sorted(sz.items())[:40])
# classify burst by max grid; compute period to next burst, card span, host span after card
stats = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
for b, nb in zip(bursts, bursts[1:]):
    g = max(r[3] for r in b)
    first_call = b[0][5]; last_call_end = b[-1][6]
    card_done = max(r[1] for r in b)
    nxt = nb[0][5]
    period = nxt - first_call
    if period > 2_000_000: continue  # layer boundary or other work, skip
    s = stats[g]
    s[0] += 1; s[1] += period; s[2] += card_done - first_call; s[3] += max(nxt - card_done, 0); s[4] += len(b)
print("by max grid in burst: rounds, avg trees, avg period us, avg launch->last card end us, avg card end->next launch us, total period s")
cum = 0
for g in sorted(stats):
    n, p, cd, h, nl = stats[g]; cum += p
    print(f"  grid {g:>5}: rounds {n:>5} trees {nl/n:5.1f} period {p/n/1e3:7.1f} card {cd/n/1e3:7.1f} host-after {h/n/1e3:7.1f} total {p/1e9:.3f}s cum {cum/1e9:.3f}s")
