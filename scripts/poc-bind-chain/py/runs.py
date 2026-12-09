#!/usr/bin/env python3
"""runs.py TAG...: per warm run (2-4) stage table for an n20+n24 pair invocation."""
import sys, os, re, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stages import parse
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs')
CK = ['execute-start','cut-placed','execute-prefix-done','execute-range-done','range-build-done','plan-assembled','final-commits-done','bind-sent-W0','base-openings-end','leaf-prove-start','leaf-prove-end','leaf-received-W0','join-prove-start','join-prove-end','wrap-prove-start','wrap-prove-end','PUBLISHED']
WK = ['execute-start','cut-placed','execute-range-done','range-build-done','receipts-sent','assign-received','bind-received','leaf-plan-done','leaf-compile-done','base-openings-end','leaf-prebuild-done','leaf-prove-start','leaf-prove-end','leaf-sent']
def load(tag):
    C = list(parse(f'{D}/{tag}/coordinator.log','C').values()); W = parse(f'{D}/{tag}/worker.log','W')
    out=[]
    for c in C:
        w = W.get(c['id'])
        if 'PUBLISHED' in c['s']: out.append((c, w))
    return out
def body(tag):
    p=f'{D}/{tag}/coordinator.log'
    return [int(x) for x in re.findall(r'range-file-parts .*?body_bytes=(\d+)', open(p,errors='replace').read())]
if __name__ == '__main__':
    for tag in sys.argv[1:]:
        rs = load(tag)
        print(f'== {tag}: {len(rs)} runs; published', ' '.join('%.3f' % c['s']['PUBLISHED'] for c,_ in rs), '; body bytes', body(tag))
        warm = rs[1:]
        print('%-24s' % 'C stage', ' '.join('run%d    ' % (i+2) for i in range(len(warm))))
        for k in CK:
            print('%-24s' % k, ' '.join('%7.3f ' % c['s'].get(k, float('nan')) for c,_ in warm))
        print('%-24s' % 'W stage (own clock)')
        for k in WK:
            print('%-24s' % k, ' '.join('%7.3f ' % (w['s'].get(k, float('nan')) if w else float('nan')) for _,w in warm))
        # worker clock offset: C unix_ms of attempt-start vs W's
        print('%-24s' % 'W clock offset (ms)', ' '.join('%7d ' % ((w['u']['attempt-start'] - c['u']['attempt-start']) if w else -1) for c,w in warm))
