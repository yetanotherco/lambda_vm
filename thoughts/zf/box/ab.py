import sys,re,glob,os,statistics as st
# usage: ab.py <dir with ARM/coordinator.log and ARM/worker.log>
CY={'26603912':43.685957,'26605597':74.936590,'25481021':110.515491}
def stages(path):
    out={}; order=[]
    for line in open(path,errors='replace'):
        m=re.match(r'CLUSTER STAGE [CW]\S* ([0-9a-f]{32}) (\S+) t=([0-9.]+)(.*)',line)
        if not m: continue
        a,s,t,rest=m.groups()
        if a not in out: out[a]={}; order.append(a)
        d=out[a]; d.setdefault(s,float(t)); d[s+'#rest']=rest
        if s.startswith('leaf-frame-read-W'):
            r=re.search(r'read_s=([0-9.]+)',rest); d['maxread']=max(d.get('maxread',0),float(r.group(1)) if r else 0)
    return order,out
def series(path):
    res=[]
    for line in open(path,errors='replace'):
        m=re.match(r'BLOCK SERIES \d+/\?: .*input_(\d+)\.bin · levels ([0-9.]+)s · wall ([0-9.]+)s',line)
        if m: res.append((m.group(1),float(m.group(2)),float(m.group(3))))
    return res
def kv(rest,k):
    m=re.search(k+r'=([0-9]+)',rest); return int(m.group(1)) if m else -1
root=sys.argv[1]; rows=[]
for arm in sorted(os.listdir(root)):
    c=os.path.join(root,arm,'coordinator.log'); w=os.path.join(root,arm,'worker.log')
    if not os.path.exists(c): continue
    ser=series(c); co,cs=stages(c); wo,ws=stages(w) if os.path.exists(w) else ([],{})
    for i,(blk,lv,wall) in enumerate(ser):
        if blk not in CY: continue
        a=co[i]; C=cs[a]; W=ws.get(a,{})
        cB=C['base-openings-end']-C['base-openings-start']; wB=W.get('base-openings-end',0)-W.get('base-openings-start',0)
        cL=C['leaf-prove-end']-C['base-openings-start']; wL=W.get('leaf-prove-end',0)-W.get('base-openings-start',0)
        g=lambda D,k: kv(D.get('owner-groups#rest',''),k)
        gu=lambda D: D.get('owner-guards#rest','').strip()
        rows.append(dict(arm=arm,ab=arm.split('-')[1][0],blk=blk,lv=lv,wall=wall,cB=cB,wB=wB,crit=max(cL,wL),cL=cL,wL=wL,
            covl=g(C,'overlaps'),cn=g(C,'groups'),wovl=g(W,'overlaps'),wn=g(W,'groups'),cpk=g(C,'ledger-peak'),wpk=g(W,'ledger-peak'),
            bud=g(C,'budget'),wbud=g(W,'budget'),stall=C.get('maxread',0),cg=gu(C),wg=gu(W)))
G=2**30
print("arm     blk       wall   levels  Cspan  Wspan  crit(postBind) Covl  Wovl  Cpeak Wpeak  maxWread")
for r in rows:
    print(f"{r['arm']:7} {r['blk']} {r['wall']:.3f} {r['lv']:.3f}  {r['cB']:.3f}  {r['wB']:.3f}  {r['crit']:.3f}        {r['covl']}/{r['cn']-1}  {r['wovl']}/{r['wn']-1}  {r['cpk']/G:5.2f} {r['wpk']/G:5.2f}  {r['stall']:.2f}")
bad=[r for r in rows if any(x!='0' for x in re.findall(r'=(\d+)',r['cg']+' '+r['wg']))]
print('guard lines nonzero:',[(r['arm'],r['blk'],r['cg'],r['wg']) for r in bad])
print('max peak C/W GiB vs budget:',max(r['cpk'] for r in rows)/G,max(r['wpk'] for r in rows)/G,rows[0]['bud']/G,rows[0]['wbud']/G)
for key in ['wall','lv','crit','cB','wB']:
    d={}
    for b in CY:
        A=[r[key] for r in rows if r['blk']==b and r['ab']=='A']; B=[r[key] for r in rows if r['blk']==b and r['ab']=='B']
        if A and B: d[b]=st.median(B)-st.median(A)
    xs=[CY[b] for b in d]; ys=[d[b] for b in d]
    if len(xs)>=2:
        mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
        sl=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)*1000
    else: sl=float('nan')
    print(f"{key:5} median B-A per block: "+' '.join(f"{b}:{d[b]:+.3f}" for b in d)+f"  slope {sl:+.2f} ms/M")
def slope(d):
    xs=[CY[b] for b in d]; ys=[d[b] for b in d]; mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)*1000
order_of=lambda arm: 1 if int(arm.split('-')[0])<=4 else 2
for key in ['cL','wL','crit','wall']:
    for o in (1,2):
        d={}
        for b in CY:
            A=[r[key] for r in rows if r['blk']==b and r['ab']=='A' and order_of(r['arm'])==o]; B=[r[key] for r in rows if r['blk']==b and r['ab']=='B' and order_of(r['arm'])==o]
            if A and B: d[b]=st.median(B)-st.median(A)
        if len(d)>=2: print(f"order{o} {key:4}: "+' '.join(f"{b}:{d[b]:+.3f}" for b in d)+f" slope {slope(d):+.2f} ms/M")
