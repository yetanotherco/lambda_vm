import sys, re, statistics as st
sys.path.insert(0,'../py')
from chain import full, q
def med(v): return st.median(v)
def pr(name, v): print('%-66s med %+.3f  p25 %+.3f  p75 %+.3f  (n %d)' % (name, med(v), q(v,.25), q(v,.75), len(v)))
ok=[a for a in full if a['w'] and 'leaf-prove-start' in a['w']['s'] and 'leaf-prebuild-done' in a['w']['s']]
print('n', len(ok))
W=lambda a,k: a['w']['s'][k]; C=lambda a,k: a['s'][k]
off=[(a['w']['u']['attempt-start']-a['u']['attempt-start'])/1000 for a in ok]
pr('W clock offset (W attempt-start after C attempt-start)', off)
pr('C: openings end -> leaf-prove-start', [C(a,'leaf-prove-start')-C(a,'base-openings-end') for a in ok])
pr('W: openings end -> leaf-prove-start', [W(a,'leaf-prove-start')-W(a,'base-openings-end') for a in ok])
pr('C: leaf-prebuild-done minus openings end', [C(a,'leaf-prebuild-done')-C(a,'base-openings-end') for a in ok if 'leaf-prebuild-done' in a['s']])
pr('W: leaf-prebuild-done minus openings end', [W(a,'leaf-prebuild-done')-W(a,'base-openings-end') for a in ok])
pr('W: leaf-compile-done minus bind-received', [W(a,'leaf-compile-done')-W(a,'bind-received') for a in ok])
pr('C: leaf-compile-done minus bind-sent', [C(a,'leaf-compile-done')-C(a,'bind-sent-W0') for a in ok if 'leaf-compile-done' in a['s']])
prep=[float(re.search(r'prepared=([0-9.]+)', a['w']['x'].get('leaf-plan-done','prepared=nan')).group(1)) for a in ok]
pr('W: leaf plan "prepared" seconds', prep)
pr('W: assign-received -> bind-received (W has the plan, waits)', [W(a,'bind-received')-W(a,'assign-received') for a in ok])
pr('W: receipts-sent -> bind-received (W idle before Bind)', [W(a,'bind-received')-W(a,'receipts-sent') for a in ok])
pr('W: openings (bind -> openings end)', [W(a,'base-openings-end')-W(a,'bind-received') for a in ok])
pr('C: openings (bind -> openings end)', [C(a,'base-openings-end')-C(a,'bind-sent-W0') for a in ok])
pr('W: leaf prove', [W(a,'leaf-prove-end')-W(a,'leaf-prove-start') for a in ok])
pr('C: leaf prove', [C(a,'leaf-prove-end')-C(a,'leaf-prove-start') for a in ok])
pr('W leaf-sent (C clock) minus C leaf-prove-end', [W(a,'leaf-sent')+o-C(a,'leaf-prove-end') for a,o in zip(ok,off)])
pr('flight: C leaf-received-W0 minus W leaf-sent (C clock)', [C(a,'leaf-received-W0')-(W(a,'leaf-sent')+o) for a,o in zip(ok,off)])
pr('join-prove-start minus max(C leaf end, W leaf received)', [C(a,'join-prove-start')-max(C(a,'leaf-prove-end'),C(a,'leaf-received-W0')) for a in ok])
pr('join prove', [C(a,'join-prove-end')-C(a,'join-prove-start') for a in ok])
pr('join-prove-end -> wrap-prove-start', [C(a,'wrap-prove-start')-C(a,'join-prove-end') for a in ok])
pr('wrap prove', [C(a,'wrap-prove-end')-C(a,'wrap-prove-start') for a in ok])
pr('wrap-prove-end -> PUBLISHED', [C(a,'PUBLISHED')-C(a,'wrap-prove-end') for a in ok])
pr('bind -> PUBLISHED', [C(a,'PUBLISHED')-C(a,'bind-sent-W0') for a in ok])
# what if W's leaf chain started as early as C's: W prove-start = openings end + C's gap
gain=[]
for a,o in zip(ok,off):
    wgap=W(a,'leaf-prove-start')-W(a,'base-openings-end'); cgap=C(a,'leaf-prove-start')-C(a,'base-openings-end')
    save=max(0.0, wgap-cgap)
    wl=C(a,'leaf-received-W0'); cl=C(a,'leaf-prove-end')
    gain.append(max(cl,wl)-max(cl,wl-save))
pr('MODEL: published gain if W leaf gap = C leaf gap', gain)
print('mean gain %.3f' % (sum(gain)/len(gain)))
# imbalance post-Bind
imb=[C(a,'leaf-received-W0')-C(a,'leaf-prove-end') for a in ok]
pr('post-Bind imbalance (W leaf at C minus C leaf end)', imb)
print('mean |imbalance| %.3f; mean positive part %.3f; mean negative part %.3f' % (sum(abs(x) for x in imb)/len(imb), sum(max(x,0) for x in imb)/len(imb), sum(max(-x,0) for x in imb)/len(imb)))
