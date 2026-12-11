import sys,re,os
sys.argv=[sys.argv[0]]+sys.argv[1:]
root=sys.argv[1]
def stages(path):
    out={}; order=[]
    for line in open(path,errors='replace'):
        m=re.match(r'CLUSTER STAGE [CW]\S* ([0-9a-f]{32}) (\S+) t=([0-9.]+) unix_ms=(\d+)(.*)',line)
        if not m: continue
        a,s,t,u,rest=m.groups()
        if a not in out: out[a]={}; order.append(a)
        d=out[a]; d.setdefault(s,float(t)); d[s+'#rest']=rest; d[s+'#ux']=int(u)
    return order,out
def series(path):
    res=[]
    for line in open(path,errors='replace'):
        m=re.match(r'BLOCK SERIES \d+/\?: .*input_(\d+)\.bin · levels ([0-9.]+)s · wall ([0-9.]+)s · .*?cycles (\d+) · (\w+)',line)
        if m: res.append((m.group(1),float(m.group(2)),float(m.group(3)),int(m.group(4))/1e6,m.group(5)))
    return res
def kv(rest,k):
    m=re.search(r'\b'+k+r'=([0-9]+)',rest); return int(m.group(1)) if m else None
data={}
for arm in sorted(os.listdir(root)):
    c=f'{root}/{arm}/coordinator.log'; w=f'{root}/{arm}/worker.log'
    if not os.path.exists(c): continue
    ser=series(c); co,cs=stages(c); wo,ws=stages(w)
    # attempts in coordinator order that reached owner-groups
    atts=[a for a in co if 'owner-groups' in cs[a]]
    j=-1
    for i,(blk,lv,wall,cyc,mode) in enumerate(ser):
        if mode=='pair': j+=1
        if i==0: continue
        a=atts[j] if mode=='pair' and j<len(atts) else None
        C=cs.get(a,{}); W=ws.get(a,{})
        r=dict(blk=blk,cyc=cyc,wall=wall,lv=lv,mode=mode)
        if C and W and 'leaf-prove-end' in C and 'leaf-prove-end' in W:
            r['crit']=max(C['leaf-prove-end']-C['base-openings-start'],W['leaf-prove-end']-W['base-openings-start'])
            lastw=max(v for k,v in W.items() if k.endswith('-write-end#ux') and 'leaf-piece' in k) if any('leaf-piece' in k and k.endswith('write-end#ux') for k in W) else 0
            lastc=max(v for k,v in C.items() if k.startswith('leaf-frame-read-W') and k.endswith('#ux')) if any(k.startswith('leaf-frame-read-W') for k in C) else 0
            r['flight']=(lastc-lastw)/1000
        for side,D in (('C',C),('W',W)):
            g=D.get('owner-groups#rest',''); gu=D.get('owner-guards#rest','')
            r[side+'ovl']=kv(g,'overlaps'); r[side+'n']=kv(g,'groups'); r[side+'pk']=kv(g,'ledger-peak'); r[side+'bud']=kv(g,'budget')
            r[side+'guard']=sum(kv(gu,k) or 0 for k in ['device_fallbacks','gkr_tree_refusals','handed_back','build_trims','open_host_fallbacks','room_turn_refusals','latched_serial'])
            r[side+'ref']=kv(g,'refusals')
        data.setdefault(arm,{})[blk]=r
arms=sorted(data); G=2**30
A=[a for a in arms if '-A' in a][0]; B=[a for a in arms if '-B' in a][0]
def fit(xs,ys):
    n=len(xs); mx=sum(xs)/n; my=sum(ys)/n; s=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs); return s*1000, my-s*mx
common=[b for b in data[A] if b in data[B]]
print('blocks',len(common),'modes',set(data[A][b]['mode'] for b in common)|set(data[B][b]['mode'] for b in common))
for key in ['wall','crit']:
    for arm in (A,B):
        pts=[(data[arm][b]['cyc'],data[arm][b][key]) for b in common if key in data[arm][b]]
        s,i=fit(*zip(*pts)); print(f'{arm} {key}: slope {s:.2f} ms/M intercept {i:.3f} s (n={len(pts)})')
    d=[(data[A][b]['cyc'],data[B][b][key]-data[A][b][key]) for b in common if key in data[A][b] and key in data[B][b]]
    s,i=fit(*zip(*d)); print(f'B-A {key}: slope {s:+.2f} ms/M, mean {sum(y for _,y in d)/len(d):+.3f} s, slower>0.05: {sum(y>0.05 for _,y in d)}, >0.03: {sum(y>0.03 for _,y in d)} of {len(d)}')
for arm in (A,B):
    rs=[data[arm][b] for b in common]
    print(arm,'guards C/W nonzero:',sum(r['Cguard']>0 for r in rs),sum(r['Wguard']>0 for r in rs),'refusals:',sum((r['Cref'] or 0)+(r['Wref'] or 0) for r in rs),
      'peak C/W max GiB:',round(max(r['Cpk'] or 0 for r in rs)/G,2),round(max(r['Wpk'] or 0 for r in rs)/G,2),'budget',round(rs[0]['Cbud']/G,2),round(rs[0]['Wbud']/G,2),
      'overlaps C/W:',sum(r['Covl'] or 0 for r in rs),'/',sum((r['Cn'] or 1)-1 for r in rs),sum(r['Wovl'] or 0 for r in rs),'/',sum((r['Wn'] or 1)-1 for r in rs),
      'flight median',sorted(r.get('flight',0) for r in rs)[len(rs)//2])
print('per block: blk cyc wallA wallB dWall critA critB dCrit flightA flightB')
for b in sorted(common,key=lambda b:data[A][b]['cyc']):
    a,bb=data[A][b],data[B][b]
    print(f"{b} {a['cyc']:6.1f} {a['wall']:.3f} {bb['wall']:.3f} {bb['wall']-a['wall']:+.3f} {a.get('crit',0):.3f} {bb.get('crit',0):.3f} {bb.get('crit',0)-a.get('crit',0):+.3f} {a.get('flight',0):.2f} {bb.get('flight',0):.2f}")
