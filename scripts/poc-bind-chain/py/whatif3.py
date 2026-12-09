import sys; sys.path.insert(0,'../py')
from whatif import run
A=dict(tail_after_built=0.27); A2=dict(tail_after_built=0.157)
Cc=dict(c_post=0.065, w_post=0.055); D=dict(wleaf=True)
E=dict(c_post=0.031, w_post=0.034, jgap=0.012, tail=0.003); F=dict(tail=0.045); G=dict(tail=0.141)
def add(*ds):
    out={}
    for d in ds:
        for k,v in d.items():
            if k=='tail_after_built': out[k]=min(out.get(k,9),v)
            elif k=='wleaf': out[k]=True
            else: out[k]=out.get(k,0.0)+v
    return out
rows=[('today',{}),('A + D',add(A,D)),('A + A2 + D',add(A2,D)),('A + A2 + C + D',add(A2,Cc,D)),('A + A2 + C + D + E',add(A2,Cc,D,E)),('A + A2 + C + D + E + F',add(A2,Cc,D,E,F)),('same + B half',dict(aot=0.5,**add(A2,Cc,D,E,F))),('same + B whole',dict(aot=1.0,**add(A2,Cc,D,E,F))),('A + C + D + E + F (no A2)',add(A,Cc,D,E,F)),('F alone',F),('A2 with plan+prepared at 0.10',dict(tail_after_built=0.13))]
for name,kw in rows:
    run(name+' · c4', **kw)
    kw3=dict(kw); kw3['tail']=kw3.get('tail',0.0)+0.141
    run(name+' · c3', **kw3)
