import sys; sys.path.insert(0,'../py')
from whatif import run
print('Korea replay with the lab-measured values (1,756 live blocks re-sorted)')
run('baseline')
A=dict(tail_after_built=0.27); A2=dict(tail_after_built=0.157)
Cc=dict(c_post=0.065, w_post=0.055); D=dict(wleaf=True)
E=dict(c_post=0.031, w_post=0.034, jgap=0.012, tail=0.003); F=dict(tail=0.04); G=dict(tail=0.141)
def add(*ds):
    out={}
    for d in ds:
        for k,v in d.items():
            if k=='tail_after_built': out[k]=min(out.get(k,9),v)
            elif k=='wleaf': out[k]=True
            else: out[k]=out.get(k,0.0)+v
    return out
run('A   last commits off the chain (as measured)', **A)
run('A2  + fixed columns kept', **A2)
run('C   leaf card (untrimmed or admitted early)', **Cc)
run('D   worker leaf plan at Bind', **D)
run('E   beside-fill (measured)', **E)
run('G   compression 3', **G)
run('A + D', **add(A,D))
run('A + A2 + D', **add(A2,D))
run('A + A2 + C + D', **add(A2,Cc,D))
run('A + A2 + C + D + E', **add(A2,Cc,D,E))
run('A + A2 + C + D + E + compression 3', **add(A2,Cc,D,E,G))
run('A + C + D + E (no A2)', **add(A,Cc,D,E))
run('A + C + D + E + compression 3 (no A2)', **add(A,Cc,D,E,G))
run('A + A2 + C + D + E + F if F holds (0.04)', **add(A2,Cc,D,E,F))
run('A + A2 + C + D + E + B at half the model', aot=0.5, **add(A2,Cc,D,E))
run('A + A2 + C + D + E + B at the whole model', aot=1.0, **add(A2,Cc,D,E))
run('A + A2 + C + D + E + B half + compression 3', aot=0.5, **add(A2,Cc,D,E,G))
