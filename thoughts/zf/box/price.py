import sys
sys.path.insert(0,'/private/tmp/claude-501/-Users-mauro-workspace-lambda-vm/3e0749b3-6c88-4c42-bba5-c895fa7c7278/scratchpad')
from dump import parse  # noqa
G=2**30; M=1.0
BUD={'coordinator.log':26987043224/G,'worker.log':26931573552/G}
GAIN=float(sys.argv[1]) if len(sys.argv)>1 and not sys.argv[1].endswith('.log') else None
def analyse(path):
    order,blocks=parse(path); out=[]
    bud=BUD[path.split('/')[-1]]
    for att in order:
        rows=blocks[att]; n=len(rows)
        cells=[int(r['cells'])*8/G for r in rows]
        X=[None]*n; Y=[None]*n; paid=[float(r['encode'])+float(r['open']) for r in rows]
        for i in range(n-1):
            r=rows[i]; need=int(r['need'])/G; free=int(r['free'])/G; op=int(r['plan_open'])/G
            nup=r['next_up']=='1'; nc=int(r['next_cols'])/G
            A=need-op-M-nc                       # next's argue price
            Y[i+1]=A+cells[i+1]                  # next's argue + its columns
            R0=bud-free-(cells[i+1] if nup else 0)
            X[i]=op+R0+M
        def fits(a,b): return X[a]+Y[b]<=bud+1e-9
        base=[fits(i,i+1) for i in range(n-1)]
        obs=[rows[i]['ovl']=='1' for i in range(n-1)]
        # Y[0] unknown (first group never a 'next'); X[n-1] unknown (last group)
        best=[]
        for k in range(1,n-2):     # swap slots k,k+1 ; first (0) and last (n-1) fixed
            a,b=k,k+1; prev=k-1; nxt=k+2
            before=fits(prev,a)+fits(a,b)+fits(b,nxt)
            after=fits(prev,b)+fits(b,a)+fits(a,nxt)
            if after>before: best.append((k,rows[a]['group'],rows[b]['group'],after-before))
        out.append((att[:8],n,sum(obs),sum(base),best,
                    [f"{rows[i]['group']}:X{X[i]:.1f}" if X[i] is not None else '' for i in range(n)],
                    [f"{rows[i]['group']}:Y{Y[i]:.1f}" if Y[i] is not None else '' for i in range(n)]))
    return out
for p in sys.argv[1:]:
    if not p.endswith('.log'): continue
    for att,n,obs,model,best,X,Y in analyse(p):
        print(p.split('/')[-1][:5],att,'groups',n,'observed ovl',obs,'model ovl',model,'improving swaps',best)
        print('   ',' '.join(x for x in X if x)); print('   ',' '.join(y for y in Y if y))
