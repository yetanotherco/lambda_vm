#!/usr/bin/env python3
"""Sum the zcc export's stats-*.tsv by program: kernel seconds by kind.
usage: zcc_census.py EXPORT_DIR..."""
import sys, glob, os, collections
tot = collections.defaultdict(lambda: collections.defaultdict(float))
meta = {}
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, 'stats-*.tsv')):
        for line in open(f):
            key, kind, comp, rows, width, n, work, s = line.split('\t')
            tot[key][kind + ('*' if comp == '1' else '')] += float(s)
            tot[key]['n_' + kind] += int(n)
            meta.setdefault(key, set()).add(int(rows))
    for f in glob.glob(os.path.join(d, '*.zc')):
        k = os.path.basename(f)[:-3]
        lines = open(f).read().split('\n')
        meta.setdefault(k, set())
        meta[k + '_steps'] = len(lines[1].split()) // 2
        meta[k + '_slots'] = int(lines[0])
rows = []
for k, v in tot.items():
    s = sum(x for kk, x in v.items() if not kk.startswith('n_'))
    rows.append((s, k, v))
rows.sort(reverse=True)
grand = sum(r[0] for r in rows)
print(f"total zc kernel s {grand:.3f}")
print("key              total   gridF  gridL  gridH  round  steps slots  rows")
for s, k, v in rows:
    print(f"{k} {s:6.3f} {v.get('GridFull',0):6.3f} {v.get('GridLow',0):6.3f} {v.get('GridHigh',0):6.3f} {v.get('Round',0):6.3f} {meta.get(k+'_steps','?'):>6} {meta.get(k+'_slots','?'):>5} {sorted(meta.get(k,()))[-1:] }")
