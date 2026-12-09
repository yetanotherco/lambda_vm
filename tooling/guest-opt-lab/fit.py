import re, sys, statistics as st
rows=[]
for l in open(sys.argv[1]):
    m=re.search(r'BLOCK (\d+): proving_time (\d+) ms \(cli wall (\d+) ms\) . cycles (\d+)', l)
    if m: rows.append((int(m[1]), int(m[2])/1000, int(m[3])/1000, int(m[4])/1e6))
print("n", len(rows))
xs=[r[3] for r in rows]; ys=[r[1] for r in rows]
def fit(xs,ys):
    n=len(xs); mx=sum(xs)/n; my=sum(ys)/n
    sxx=sum((x-mx)**2 for x in xs); sxy=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    b=sxy/sxx; a=my-b*mx
    res=[y-(a+b*x) for x,y in zip(xs,ys)]
    sd=(sum(r*r for r in res)/(n-2))**.5
    return a,b,sd
a,b,sd=fit(xs,ys)
print("all: time = %.3f + %.4f s/Mcycle * M ; resid sd %.3f"%(a,b,sd))
print("median cycles %.1f M, median time %.3f s, mean cycles %.1f, mean time %.3f"%(st.median(xs), st.median(ys), st.mean(xs), st.mean(ys)))
qs=sorted(xs)
for p in (10,25,50,75,90,99):
    print("p%d cycles %.1f M"%(p, qs[int(len(qs)*p/100)]))
# binned
for lo,hi in ((0,20),(20,40),(40,60),(60,80),(80,120),(120,200),(200,1000)):
    sel=[(x,y) for x,y in zip(xs,ys) if lo<=x<hi]
    if len(sel)>5:
        a2,b2,sd2=fit([s[0] for s in sel],[s[1] for s in sel])
        print("bin %d-%d: n %d, mean t %.2f, local slope %.4f s/M, sd %.3f"%(lo,hi,len(sel),st.mean([s[1] for s in sel]),b2,sd2))
