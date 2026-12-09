#!/usr/bin/env python3
"""lab.py NAME=tag,tag ...: the chain's pieces on the lab pair, medians over the warm runs of the named invocations."""
import sys, os, re, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import load
def med(v):
    v=[x for x in v if x==x]; return st.median(v) if v else float('nan')
def rows(tags):
    out=[]
    for t in tags:
        for c,w in load(t)[1:]:
            if w is None: continue
            off=(w['u']['attempt-start']-c['u']['attempt-start'])/1000
            s=c['s']; ws={k:v+off for k,v in w['s'].items()}
            out.append((s,ws,c,w))
    return out
def ex(x, key):
    m=re.search(key+r'=([0-9.]+)', x); return float(m.group(1)) if m else float('nan')
PIECES=[('C setup → execution starts','attempt-start','execute-start','C'),('C wait for the cut','execute-start','cut-placed','C'),('C prefix pass','cut-placed','execute-prefix-done','C'),('C own range executed','execute-prefix-done','execute-range-done','C'),('C walk lag + finish (+ streamed commits)','execute-range-done','range-build-done','C'),
 ('C finish group commit','final-commits-start','wait-global-groups','C'),('C counts added (after the readers)','range-readers-done','range-counts-added','C'),('C global groups commit','global-groups-received','final-commits-done','C'),('C range built → Bind','range-build-done','bind-sent-W0','C'),
 ('C plan (after the metas)','range-metas-done','plan-assembled','C'),('C plan → prepared roots and descriptors','plan-assembled','prepared-roots-done','C'),
 ('C openings','bind-sent-W0','base-openings-end','C'),('C openings end → leaf prove','base-openings-end','leaf-prove-start','C'),('C   of it: card request → acquired','leaf-card-request','leaf-card-acquired','C'),('C leaf prove','leaf-prove-start','leaf-prove-end','C'),
 ('C last opening → leaf filled','leaf-last-group','leaf-stream-filled','C'),('W last opening → leaf filled','leaf-last-group','leaf-stream-filled','W'),('C last leaf proof in → join prove start','leaf-relay-done','join-prove-start','C'),
 ('C join prove','join-prove-start','join-prove-end','C'),('C join end → leaf points done','join-prove-end','leaf-points-done','C'),('C leaf points done → wrap prove','leaf-points-done','wrap-prove-start','C'),('C join end → wrap prove','join-prove-end','wrap-prove-start','C'),('C wrap prove','wrap-prove-start','wrap-prove-end','C'),('C wrap end → published','wrap-prove-end','PUBLISHED','C'),
 ('W openings','bind-received','base-openings-end','W'),('W openings end → leaf prove','base-openings-end','leaf-prove-start','W'),('W   of it: card request → acquired','leaf-card-request','leaf-card-acquired','W'),('W leaf prove','leaf-prove-start','leaf-prove-end','W'),('W Bind → leaf program compiled','bind-received','leaf-compile-done','W')]
POINTS=[('C range built','range-build-done','C'),('C counts received from W','range-counts-received-W0','C'),('W range built (C clock)','range-build-done','W'),('W receipts sent (C clock)','receipts-sent','W'),('Bind sent','bind-sent-W0','C'),('C leaf proved','leaf-prove-end','C'),('W leaf proved (C clock)','leaf-prove-end','W'),('W leaf at C','leaf-received-W0','C'),('join prove start','join-prove-start','C'),('published','PUBLISHED','C')]
if __name__=='__main__':
    cols=[a.split('=') for a in sys.argv[1:]]
    data={n:rows(t.split(',')) for n,t in cols}
    print('| piece | '+' | '.join(n+' (n=%d)'%len(data[n]) for n,_ in cols)+' |'); print('|---|'+'---:|'*len(cols))
    for name,a,b,who in PIECES:
        r=[]
        for n,_ in cols:
            v=[(s if who=='C' else ws)[b]-(s if who=='C' else ws)[a] for s,ws,_,_ in data[n] if a in (s if who=='C' else ws) and b in (s if who=='C' else ws)]
            r.append('%.3f'%med(v))
        print('| '+name+' | '+' | '.join(r)+' |')
    for name,k,who in POINTS:
        r=[]
        for n,_ in cols:
            v=[(s if who=='C' else ws)[k] for s,ws,_,_ in data[n] if k in (s if who=='C' else ws)]
            r.append('%.3f'%med(v))
        print('| t: '+name+' | '+' | '.join(r)+' |')
    r=[];r2=[];r3=[]
    for n,_ in cols:
        later=[max(s['leaf-prove-end'], ws['leaf-prove-end']+0.033) for s,ws,_,_ in data[n] if 'leaf-prove-end' in ws]
        tail=[s['PUBLISHED']-s['join-prove-start'] for s,ws,_,_ in data[n]]
        r.append('%.3f'%med(later)); r2.append('%.3f'%med(tail)); r3.append('%.3f'%(med(later)+0.050+med(tail)))
    print('| later leaf proved, link-free (W + 0.033 s flight) | '+' | '.join(r)+' |')
    print('| join prove start → published | '+' | '.join(r2)+' |')
    print('| published, link-normalized (later leaf + 0.050 + tail) | '+' | '.join(r3)+' |')
    r=[]
    for n,_ in cols:
        v=[ex(w['x'].get('leaf-plan-done',''),'prepared') for _,_,_,w in data[n]]; r.append('%.3f'%med(v))
    print('| W leaf plan: prepared roots recomputed | '+' | '.join(r)+' |')
    r=[]
    for n,_ in cols:
        v=[ws['leaf-sent'] and s['leaf-received-W0']-ws['leaf-sent'] for s,ws,_,_ in data[n] if 'leaf-sent' in ws]; r.append('%.2f (%.2f–%.2f)'%(med(v),min(v),max(v)))
    print('| W leaf flight over the tunnel | '+' | '.join(r)+' |')
