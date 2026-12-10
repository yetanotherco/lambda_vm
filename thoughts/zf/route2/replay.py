"""Piece 4d: arrival replay of tail packing rules R0-R3 (route 2). Arrival = the statement's group order with
KECCAK_RND own groups and LOCAL_BYTES closers removed (today's packer places tables as they arrive)."""
import sys, re, collections, itertools
CAP=27; MAXP=4; BUDGET=MAXP<<CAP
STREAM={'CPU','MEMW_R','LT','SHIFT','KECCAK_RND','MEM_LOAD8','MEM_STORE8','MEM_LOADW','MEM_STOREW','MEM_LOAD2W','MEM_STORE2W','MEMW_W'}
WALK=STREAM-{'CPU','KECCAK_RND'}
PAGEFIX={'PAGE_W','PAGE_Z','PAGE_P','DECODE','BITWISE','REGISTER','HALT','KECCAK_RC','SHA256_K'}
SL={'ARITH256':1,'ARITH256_DIV':1,'BN254':1,'BRANCH':1,'BYTEWISE':2,'COPY_W':1,'CPU':2,'CPU32':1,'DVRM':1,'ECDAS':2,'ECDAS_BN254':1,'ECREC_W':1,'EQ':1,'FP254':1,'FP2_254':1,'FP2_381':1,'FP381':1,'JUMPDEST':1,'JUMPDEST_STEP':1,'KECCAK_RND':2,'KECCAK_W':1,'LT':1,'MEMW_R':1,'MEMW_W':3,'MEM_LOAD2W':1,'MEM_LOAD8':3,'MEM_LOADW':1,'MEM_STORE2W':1,'MEM_STORE8':2,'MEM_STOREW':1,'MUL':1,'SHA256':1,'SHA256_ROUND':1,'SHA256_SCHEDULE':1,'SHIFT':2}
# piece-2 marginal argue rows at nominal height (R2P2 KIND lines)
MARG={}
for l in open(sys.argv[3]):
    m=re.match(r'R2P2 KIND (\S+) width (\d+) marginal_rows_at_nominal (\d+)',l)
    if m: MARG[m.group(1)]=int(m.group(3))

def layout(tabs, h=None):
    tabs=[t for t in tabs if t[0]>0]
    if not tabs: return (0,0,0)
    if h is None:
        cells=sum(w<<v for w,v in tabs); h=max(min((cells-1).bit_length(),CAP),max(v for _,v in tabs))
    h=max(h,max(v for _,v in tabs)); cap=1<<h; poly=0; cur=0
    for w,v in tabs:
        s=1<<v; a=-(-cur//s)*s; fit=(cap-a)//s
        if w<=fit: cur=a+w*s
        else:
            w-=fit; per=cap//s; k=-(-w//per); poly+=k; cur=(w-(k-1)*per)*s
    return (h,poly+1,(poly+1)<<h)
def stack(g): return sorted([(w,v) for k,w,v in g],key=lambda x:-x[1]) + ([(7,16)] if any(k=='KECCAK_RND' for k,_,_ in g) else [])
def polys(g): return layout(stack(g),CAP)[1]

def read(path, tag):
    B=collections.OrderedDict()
    for l in open(path):
        if tag=='R2D':
            m=l.split()
            if len(m)==8 and m[0]=='R2D' and m[1]=='T':
                _,_,b,g,air,k,w,v=m; B.setdefault(b,[]).append((int(g),k,int(w),int(v)))
        else:
            if l.startswith('CENSUS FILE'):
                b=re.search(r'input_(\d+)',l).group(1); cur=b if b not in B else None
                if cur: B[cur]=[]
            elif l.startswith('CENSUS T') and cur:
                _,_,g,air,name,w,v=l.split(); B[cur].append((int(g),re.sub(r'\[\d+\]','',name).split(':')[0],int(w),int(v)))
    out={}
    for b,T in B.items():
        groups=collections.OrderedDict()
        for g,k,w,v in T: groups.setdefault(g,[]).append((k,w,v))
        seq=[]; walk_end=None
        for g,ts in groups.items():
            kinds={k for k,_,_ in ts if k!='LOCAL_BYTES'}
            if kinds=={'KECCAK_RND'}: continue   # own groups
            for t in ts:
                if t[0]=='LOCAL_BYTES': continue
                # a KECCAK_RND outside an own group is a rest table (Key::Air): the rest begins there
                if walk_end is None and (t[0] not in STREAM or t[0]=='KECCAK_RND'): walk_end=len(seq)
                seq.append(t)
        out[b]=(seq, walk_end if walk_end is not None else len(seq), T)
    return out

def full_cpu_split(seq, walk_end):
    """CPU at 2^21 six a group during the walk; leftovers to the tail at the walk's end."""
    cpu=[]; ncpu=0; rest=[]  # rest: (t, phase)
    for i,t in enumerate(seq):
        if t[0]=='CPU' and t[2]==21 and i<walk_end:
            cpu.append(t)
            if len(cpu)==6: ncpu+=1; cpu=[]
            continue
        rest.append((t,'walk' if i<walk_end else 'finish'))
    return ncpu, cpu, rest

def R0(seq, walk_end, open_max=8, slack=1<<20):
    ncpu, cpu_left, rest = full_cpu_split(seq, walk_end)
    opn=[]; T=0; tp=[]
    def close(g): tp.append(polys(g))
    def place(t):
        k=t[0]
        for g in opn:
            if g['c'][k]>=SL.get(k,1): continue
            cand=g['t']+[t]
            if polys(cand)<=MAXP:
                g['t']=cand; g['c'][k]+=1; closefull(); return
        if len(opn)>=open_max: close(opn.pop(0)['t'])
        opn.append({'t':[t],'c':collections.Counter({k:1})}); closefull()
    def closefull():
        for g in list(opn):
            used=layout(stack(g['t']),CAP)[2]; cells=sum(w<<v for _,w,v in g['t'])
            if used>=BUDGET and BUDGET-cells<slack: close(g['t']); opn.remove(g)
    tails=[(t,ph) for t,ph in rest if t[0] not in PAGEFIX]
    # the CPU leftovers go at the finish (SlotStream.finish)
    for t,ph in tails: place(t)
    for t in cpu_left: place(t)
    open_at_last=len(opn)
    for g in opn: close(g['t'])
    return dict(T=len(tp), tp=tp, open_last=open_at_last, cpu=ncpu)

def depth(seq_tabs):
    """one open group, close when the next does not fit 4 polys: returns groups"""
    gs=[]; cur=[]
    for t in seq_tabs:
        if cur and polys(cur+[t])>MAXP: gs.append(cur); cur=[]
        cur.append(t)
    return gs, cur

def depth_capped(seq_tabs, caps):
    gs=[]; cur=[]; c=collections.Counter()
    for t in seq_tabs:
        if cur and (polys(cur+[t])>MAXP or c[t[0]]>=caps.get(t[0],1)): gs.append(cur); cur=[]; c=collections.Counter()
        cur.append(t); c[t[0]]+=1
    return gs, cur

def R1(seq, walk_end, ecdas_full=False, caps=None):
    ncpu, cpu_left, rest = full_cpu_split(seq, walk_end)
    walk=[t for t,ph in rest if ph=='walk' and t[0] in WALK]
    fin=[t for t,ph in rest if not (ph=='walk' and t[0] in WALK) and t[0] not in PAGEFIX]
    wg, wleft = depth(walk)          # walk groups: full ones only; the open one's tables are leftovers
    nec=0
    if ecdas_full:
        ec=[t for t in fin if t[0]=='ECDAS' and t[2]==17]
        nec=len(ec)//7; take=nec*7; keep=[]
        for t in fin:
            if t[0]=='ECDAS' and t[2]==17 and take>0: take-=1; continue
            keep.append(t)
        fin=keep
    fg, fcur = depth(wleft + cpu_left + fin) if caps is None else depth_capped(wleft + cpu_left + fin, caps)
    if fcur: fg.append(fcur)
    return dict(Tw=len(wg), Tf=len(fg), tp=[polys(g) for g in wg]+[polys(g) for g in fg], open_last=1 if fg else 0,
                wg=wg, fg=fg, cpu=ncpu, ec=nec)

def R3(seq, walk_end):
    ncpu, cpu_left, rest = full_cpu_split(seq, walk_end)
    tabs=[t for t,ph in rest if t[0] not in PAGEFIX]+cpu_left
    gs=[]; cur=[]; c=collections.Counter()
    for t in tabs:
        if cur and (polys(cur+[t])>MAXP or c[t[0]]>=SL.get(t[0],1)): gs.append(cur); cur=[]; c=collections.Counter()
        cur.append(t); c[t[0]]+=1
    if cur: gs.append(cur)
    return dict(T=len(gs), tp=[polys(g) for g in gs], open_last=1)

named=read(sys.argv[1],'R2D')
corpus=read(sys.argv[2],'CENSUS')
# slot lists by arrival: the most of a kind one group held, over the corpus and the named blocks
def lists(rule, **kw):
    wl=collections.Counter(); fl=collections.Counter()
    for src in (corpus, named):
        for b,(seq,we,_) in src.items():
            r=rule(seq,we,**kw)
            for g in r['wg']:
                for k,n in collections.Counter(t[0] for t in g).items(): wl[k]=max(wl[k],n)
            for g in r['fg']:
                for k,n in collections.Counter(t[0] for t in g).items(): fl[k]=max(fl[k],n)
    return wl, fl
def absent_rows(r, wl, fl):
    ab=0; n=0
    for g in r['wg']:
        c=collections.Counter(t[0] for t in g)
        for k,s in wl.items(): ab+=(s-c[k])*MARG.get(k,4000); n+=s-c[k]
    for g in r['fg']:
        c=collections.Counter(t[0] for t in g)
        for k,s in fl.items(): ab+=(s-c[k])*MARG.get(k,4000); n+=s-c[k]
    return ab, n
P2={'25475471':812925,'25481021':1217286,'26427147':1570759}
TODAY_T={'25475471':4,'25481021':6,'26427147':8}   # finish-time slot T (piece 1 / run 1)
print('== R0 (4c as built) on the named blocks (calibration: 26427147 T=8, 6 open at the last arrival)')
for b,(seq,we,_) in named.items():
    r=R0(seq,we); print(f'  {b}: walk_end {we}/{len(seq)} T {r["T"]} open_at_last {r["open_last"]} tail polys {r["tp"]}')
print('== R3 (one list, seal at 4 polys or a slot full)')
for b,(seq,we,_) in named.items():
    r=R3(seq,we); print(f'  {b}: T {r["T"]} polys {r["tp"]}')
VARIANTS=[('R1 two classes',{}),('R2 two classes + ECDAS x7 full groups',{'ecdas_full':True})]
for m in (2,3):
    caps={k:m*v for k,v in SL.items()}
    VARIANTS.append((f'R1c{m}: R1, finish class capped at {m}x the slot list',{'caps':caps}))
    VARIANTS.append((f'R2c{m}: R2, finish class capped at {m}x the slot list',{'caps':caps,'ecdas_full':True}))
for name,kw in VARIANTS:
    wl,fl=lists(R1,**kw)
    print(f'== {name}: walk list {sum(wl.values())} slots {dict(sorted(wl.items()))}')
    print(f'   finish list {sum(fl.values())} slots {dict(sorted(fl.items()))}')
    for b,(seq,we,_) in named.items():
        r=R1(seq,we,**kw); ab,n=absent_rows(r,wl,fl)
        print(f'  {b}: Tw {r["Tw"]} Tf {r["Tf"]} (T {r["Tw"]+r["Tf"]} vs slot T {TODAY_T[b]}) ECDAS groups {r["ec"]} open_at_last {r["open_last"]} polys {r["tp"]} absent {n} slots, {ab} rows ({100*(ab-P2[b])/P2[b]:+.1f}% vs piece 2 {P2[b]})')
    # catalog over the corpus: (K, CPU, E, Tw, Tf, p)
    tup=[]
    for b,(seq,we,T) in corpus.items():
        r=R1(seq,we,**kw)
        K=sum(1 for g,k,w,v in T if k=='KECCAK_RND' and v==16)//5
        tup.append((K, r['cpu'], r['ec'], r['Tw'], r['Tf'], r['tp'][-1] if r['tp'] else 0))
    rng=[sorted(set(t[i] for t in tup)) for i in range(6)]; prod=1
    for x in rng: prod*=x[-1]-x[0]+1
    print(f'   corpus: distinct tuples {len(set(tup))}, ranges {[(x[0],x[-1]) for x in rng]}, catalog {prod}')
print('== R0 absent-slot rows on these statements (46-slot list), for a like-for-like base')
def R0groups(seq, we):
    ncpu, cpu_left, rest = full_cpu_split(seq, we)
    opn=[]; closed=[]
    def place(t):
        k=t[0]
        for g in opn:
            if g['c'][k]>=SL.get(k,1): continue
            cand=g['t']+[t]
            if polys(cand)<=MAXP:
                g['t']=cand; g['c'][k]+=1; return
        if len(opn)>=8: closed.append(opn.pop(0)['t'])
        opn.append({'t':[t],'c':collections.Counter({k:1})})
    for t,ph in rest:
        if t[0] not in PAGEFIX: place(t)
    for t in cpu_left: place(t)
    return closed+[g['t'] for g in opn]
for b,(seq,we,_) in named.items():
    gs=R0groups(seq,we); ab=0; n=0
    for g in gs:
        c=collections.Counter(t[0] for t in g)
        for k,s in SL.items(): ab+=max(0,s-c[k])*MARG.get(k,4000); n+=max(0,s-c[k])
        if not any(t[0]=='KECCAK_RND' for t in g): ab+=MARG.get('LOCAL_BYTES',673); n+=1
    print(f'  {b}: T {len(gs)} absent {n} slots, {ab} rows')
