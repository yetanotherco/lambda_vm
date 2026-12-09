#!/usr/bin/env python3
"""whatif.py: replay the 1,756 live Korea blocks with modelled cuts and re-sort (run from korea/).
Each cut is a function of the block's own stage times; the worker's readiness bounds every pre-Bind cut."""
import sys, re, statistics as st
sys.path.insert(0,'../py')
from chain import full, q
import split  # fills a['d'] (walk thread-seconds, windows, execute seconds)
C=lambda a,k:a['s'][k]
def base(a):
    w=a['w']['s']; off=(a['w']['u']['attempt-start']-a['u']['attempt-start'])/1000
    d=dict(bind=C(a,'bind-sent-W0'), built=C(a,'range-build-done'),
        wready=w['receipts-sent']+off+0.005,                      # W's receipts at C
        prep=max(C(a,'prepared-roots-done'),C(a,'descriptors-done'))-C(a,'range-build-done'),   # plan + prepared, beside the commits
        cpost=C(a,'leaf-prove-end')-C(a,'bind-sent-W0'), wpost=C(a,'leaf-received-W0')-C(a,'bind-sent-W0'),
        jgap=C(a,'join-prove-start')-max(C(a,'leaf-prove-end'),C(a,'leaf-received-W0')),
        tail=C(a,'PUBLISHED')-C(a,'join-prove-start'), pub=C(a,'PUBLISHED'))
    d['w_gap']=w['leaf-prove-start']-w['base-openings-end']; d['c_gap']=C(a,'leaf-prove-start')-C(a,'base-openings-end')
    d['w_prebuild_late']=max(0.0, w['leaf-prebuild-done']-w['base-openings-end'])
    x=a.get('d',{})
    if 'walk' in x:
        ph=(C(a,'range-build-done')-x['build']+x['collected'])-C(a,'execute-prefix-done')
        d['aot']=max(0.0, ph-max(x['walk']/6/0.92, x['execute']/3+x['walk']/x['nwin']))
    else: d['aot']=0.0
    return d
B=[base(a) for a in full]
def run(name, tail_after_built=None, pre=0.0, aot=0.0, c_post=0.0, w_post=0.0, wleaf=False, jgap=0.0, tail=0.0):
    """tail_after_built: the new range-built -> Bind seconds of the commit chain (None: unchanged); pre: constant off the chain
    before the range is built; aot: share of the walker-bound model taken; c_post / w_post: off each leaf chain; wleaf: the
    worker's prebuild no longer trails its openings; jgap, tail: off the join's start and off join start -> published."""
    out=[]
    for d in B:
        chain=d['bind']-d['built']
        if tail_after_built is not None: chain=min(chain, max(tail_after_built, d['prep']))
        bind=max(d['built']-pre-aot*d['aot']+chain, min(d['bind'], d['wready']))
        wp=d['wpost']-w_post-(min(d['w_prebuild_late'], max(0.0,d['w_gap']-d['c_gap'])) if wleaf else 0.0)
        cp=d['cpost']-c_post
        out.append(bind+max(cp,wp)+max(0.0,d['jgap']-jgap)+d['tail']-tail)
    b=[d['pub'] for d in B]
    print('%-66s median %.3f (%+.3f)  p90 %.3f (%+.3f)  mean %+.3f'%(name, st.median(out), st.median(out)-st.median(b), q(out,.9), q(out,.9)-q(b,.9), sum(out)/len(out)-sum(b)/len(b)))
    return st.median(out)
if __name__=='__main__':
    run('baseline')

def report():
    run('baseline')
    print('-- single cuts (Korea replay; pre-Bind cuts bounded per block by the worker\'s receipts)')
    run('A  last commits: tail after range built 0.27 s (PoC as measured)', tail_after_built=0.27)
    run('A+ last commits with the fixed-column check kept per process: 0.17 s', tail_after_built=0.17)
    run('B  translated lean stream, half of the walker-bound model', aot=0.5)
    run('B+ translated lean stream, the whole walker-bound model', aot=1.0)
    run('C  leaf card admission early / untrimmed (0.072 C, 0.056 W)', c_post=0.072, w_post=0.056)
    run('D  worker leaf plan at Bind with the sealed roots', wleaf=True)
    run('E  beside-fill of the lean tables: a third of the fills', c_post=0.029, w_post=0.031, jgap=0.016, tail=0.009)
    run('E+ beside-fill: two thirds of the fills', c_post=0.057, w_post=0.062, jgap=0.031, tail=0.018)
    run('F  wrap claims beside the wrap prove (0.04)', tail=0.04)
    run('G  compression 3 (measured 0.141)', tail=0.141)
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='report':
    report()
    print('-- combinations')
    run('A + C + D + F', tail_after_built=0.27, c_post=0.072, w_post=0.056, wleaf=True, tail=0.04)
    run('A + C + D + E + F', tail_after_built=0.27, c_post=0.072+0.029, w_post=0.056+0.031, wleaf=True, jgap=0.016, tail=0.04+0.009)
    run('A+ + C + D + E + F', tail_after_built=0.17, c_post=0.072+0.029, w_post=0.056+0.031, wleaf=True, jgap=0.016, tail=0.04+0.009)
    run('A+ + C + D + E + F + B (half)', tail_after_built=0.17, aot=0.5, c_post=0.072+0.029, w_post=0.056+0.031, wleaf=True, jgap=0.016, tail=0.04+0.009)
    run('A+ + C + D + E + F + B (half) + compression 3', tail_after_built=0.17, aot=0.5, c_post=0.072+0.029, w_post=0.056+0.031, wleaf=True, jgap=0.016, tail=0.04+0.009+0.141)
    run('A + C + D + E + F + compression 3 (no executor change)', tail_after_built=0.27, c_post=0.072+0.029, w_post=0.056+0.031, wleaf=True, jgap=0.016, tail=0.04+0.009+0.141)
