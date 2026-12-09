import sys; sys.path.insert(0,'../py')
from stages import parse
import statistics as st, pickle, os
def load(path, role):
    pk = path + '.' + role + '.pkl'
    if os.path.exists(pk): return pickle.load(open(pk,'rb'))
    a = parse(path, role); pickle.dump(a, open(pk,'wb')); return a
A = load('A.log','C'); B = load('B.log','W')
full = [a for a in A.values() if 'PUBLISHED' in a['s'] and 'cycles' in a and 'bind-sent-W0' in a['s']]
for a in full:
    a['w'] = B.get(a['id'])
print('attempts', len(full), 'with worker log', sum(1 for a in full if a['w']))
CH = ['attempt-start','execute-start','cut-placed','execute-prefix-done','execute-range-done','streamed-commits-done','range-build-done','plan-assembled','range-counts-added','global-groups-received','prepared-roots-done','final-commits-done','bind-sent-W0','base-openings-end','leaf-prove-start','leaf-prove-end','leaf-received-W0','join-prove-start','join-prove-end','wrap-prove-start','wrap-prove-end','PUBLISHED']
WSEEN = ['stream-closed-received-W0','range-counts-received-W0','range-ready-received-W0','leaf-artifacts-received-W0','leaf-front-received-W0']
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
def table(sel, name):
    print('\n== %s: n=%d, cycles median %.1f M, published median %.3f' % (name, len(sel), st.median(a['cycles'] for a in sel)/1e6, st.median(a['s']['PUBLISHED'] for a in sel)))
    print('%-28s %7s %7s %7s   %7s (interval from the previous stage, median; p25–p75)' % ('stage','p25','median','p75','Δmed'))
    prev=None
    for c in CH:
        v=[a['s'][c] for a in sel if c in a['s']]
        if not v: continue
        line='%-28s %7.3f %7.3f %7.3f' % (c, q(v,.25), st.median(v), q(v,.75))
        if prev:
            d=[a['s'][c]-a['s'][prev] for a in sel if c in a['s'] and prev in a['s']]
            line+='   %7.3f (%.3f–%.3f)' % (st.median(d), q(d,.25), q(d,.75))
        print(line); prev=c
    print('-- worker events on the coordinator clock')
    for c in WSEEN:
        v=[a['s'][c] for a in sel if c in a['s']]
        if v: print('%-28s %7.3f %7.3f %7.3f' % (c, q(v,.25), st.median(v), q(v,.75)))
    d=[a['s']['bind-sent-W0']-a['s']['range-ready-received-W0'] for a in sel if 'range-ready-received-W0' in a['s']]
    print('worker ready -> Bind (worker idle before Bind): median %.3f p25 %.3f p75 %.3f; share with worker ready before C range-build-done: %.0f%%' % (st.median(d), q(d,.25), q(d,.75), 100*sum(1 for a in sel if a['s'].get('range-ready-received-W0',9e9) < a['s']['range-build-done'])/len(sel)))
    d=[a['s']['leaf-received-W0']-a['s']['leaf-prove-end'] for a in sel if 'leaf-received-W0' in a['s'] and 'leaf-prove-end' in a['s']]
    print('W leaf at C minus C leaf end: median %+.3f p25 %+.3f p75 %+.3f; worker later in %.0f%%' % (st.median(d), q(d,.25), q(d,.75), 100*sum(1 for x in d if x>0)/len(d)))
if __name__=='__main__':
    table(full,'all live pair blocks (Korea, PR #1072 build)')
    for lo,hi in [(0,35),(35,50),(50,65),(65,85),(85,110),(110,400)]:
        sel=[a for a in full if lo*1e6<=a['cycles']<hi*1e6]
        if sel: table(sel,'%d–%d M cycles'%(lo,hi))
