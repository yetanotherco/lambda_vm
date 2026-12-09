#!/usr/bin/env python3
"""comp.py TAG...: compression 3 vs 4 read-out, warm runs 2-4."""
import sys, os, re, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import load, D
def ex(c, stage, key):
    m=re.search(key+r'=([0-9.]+)', c['x'].get(stage,'')); return float(m.group(1)) if m else float('nan')
def row(tag):
    rs=load(tag)[1:]
    g=lambda k: [c['s'].get(k,float('nan')) for c,_ in rs]
    d=lambda a,b: [c['s'][b]-c['s'][a] for c,_ in rs if a in c['s'] and b in c['s']]
    body=[int(re.search(r'body_bytes=(\d+)', c['x']['range-file-parts']).group(1)) for c,_ in rs]
    return dict(tag=tag, pub=g('PUBLISHED'), bind=g('bind-sent-W0'), wrap=d('wrap-prove-start','wrap-prove-end'), wa=[ex(c,'wrap-prove-end','phase_a') for c,_ in rs], wb=[ex(c,'wrap-prove-end','phase_b') for c,_ in rs],
        j2w=d('join-prove-end','wrap-prove-start'), join=d('join-prove-start','join-prove-end'), tail=d('join-prove-start','PUBLISHED'), enc=d('wrap-prove-end','PUBLISHED'), body=body,
        flight=[c['s']['leaf-received-W0']-(w['s']['leaf-sent']+(w['u']['attempt-start']-c['u']['attempt-start'])/1000) for c,w in rs],
        cleaf=g('leaf-prove-end'), wleaf=[w['s']['leaf-prove-end']+(w['u']['attempt-start']-c['u']['attempt-start'])/1000 for c,w in rs])
def r(v, f='%.3f'): 
    v=[x for x in v if x==x]
    return '-' if not v else (f%min(v) if f%min(v)==f%max(v) else (f%min(v))+'–'+(f%max(v)))
if __name__=='__main__':
    print('| tag | published (raw) | Bind | join start → published | join | join→wrap | wrap prove (commit / open) | wrap end → published | proof body bytes | W leaf flight | C leaf / W leaf end |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    allr={}
    for t in sys.argv[1:]:
        x=row(t); allr[t]=x
        print(f"| {t} | {r(x['pub'],'%.2f')} | {r(x['bind'],'%.2f')} | {r(x['tail'])} | {r(x['join'])} | {r(x['j2w'])} | {r(x['wrap'])} ({r(x['wa'])} / {r(x['wb'])}) | {r(x['enc'])} | {min(x['body'])}–{max(x['body'])} | {r(x['flight'],'%.2f')} | {r(x['cleaf'],'%.2f')} / {r(x['wleaf'],'%.2f')} |")
    # medians per (block, comp)
    import collections
    G=collections.defaultdict(lambda: collections.defaultdict(list))
    for t,x in allr.items():
        b,c=t.split('-')[0], t.split('-')[1]
        for k in ('tail','wrap','enc','j2w','join','pub','body'): G[(b,c)][k]+=x[k]
    for (b,c),v in sorted(G.items()):
        print(f"{b} {c}: n={len(v['tail'])} tail median {st.median(v['tail']):.3f} wrap {st.median(v['wrap']):.3f} join {st.median(v['join']):.3f} join→wrap {st.median(v['j2w']):.3f} encode {st.median(v['enc']):.3f} published raw median {st.median(v['pub']):.2f} body max {max(v['body'])} ({max(v['body'])/1024:.1f} KiB)")
