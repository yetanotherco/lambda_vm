import sys, re, statistics as st
sys.path.insert(0,'../py')
from chain import full, q
def med(v): return st.median(v) if v else float('nan')
rows=[]
for a in full:
    d={}
    for l in a['lines']:
        if l.startswith('BLOCK CLUSTER RANGE') and 'SPLIT' in l:
            m=re.search(r'windows collected at ([0-9.]+)s · run built at ([0-9.]+)s · finish ([0-9.]+)s · executor send-blocked ([0-9.]+)s · walker recv-wait ([0-9.]+)s · accumulator recv-wait ([0-9.]+)s', l)
            if m: d.update(collected=float(m.group(1)), built=float(m.group(2)), finish=float(m.group(3)), sendblk=float(m.group(4)), wrecv=float(m.group(5)), accrecv=float(m.group(6)))
        elif l.startswith('BLOCK CLUSTER RANGE') and 'MARKS' not in l and 'execute' in l:
            m=re.search(r'cycles (\d+)\.\.(\d+) · execute ([0-9.]+)s · walk ([0-9.]+) thread-s · build ([0-9.]+)s', l)
            if m: d.update(c0=int(m.group(1)), c1=int(m.group(2)), execute=float(m.group(3)), walk=float(m.group(4)), build=float(m.group(5)))
        elif l.startswith('BLOCK WALKERS'):
            m=re.search(r'walkers busy ([0-9.]+)s.*?(\d+) windows walked.*walkers job wait ([0-9.]+)s', l)
            if m: d.update(busy=float(m.group(1)), nwin=int(m.group(2)), jobwait=float(m.group(3)))
            m=re.search(r'slowest windows \[(\d+): ([0-9.]+)s', l)
            if m: d.update(slow_i=int(m.group(1)), slow=float(m.group(2)))
        elif l.startswith('BLOCK OWNER COMMITS'):
            m=re.search(r'groups (\d+) · wait for tables ([0-9.]+) · upload paid ([0-9.]+) · commit ([0-9.]+) · retire ([0-9.]+) \(summed\) · first done@([0-9.]+) · last done@([0-9.]+)', l)
            if m:
                k='oc2' if 'oc1' in d else 'oc1'
                d[k]=tuple(float(x) for x in m.groups())
        elif l.startswith('BLOCK CUT PADDING'):
            m=re.search(r'KECCAK_RND (\d+)', l)
            if m: d['rnd']=int(m.group(1))
    a['d']=d
    if 'execute' in d and 'collected' in d: rows.append(a)
print('n', len(rows))
def show(sel, name):
    D=[a['d'] for a in sel]
    print('\n==', name, 'n', len(sel))
    print('C range cycles M: med %.1f; share of block %.2f' % (med([(d['c1']-d['c0'])/1e6 for d in D]), med([(d['c1']-d['c0'])/d['c1'] for d in D])))
    print('C execute s %.3f; MHz %.1f (p25 %.1f p75 %.1f)' % (med([d['execute'] for d in D]), med([(d['c1']-d['c0'])/1e6/d['execute'] for d in D]), q([(d['c1']-d['c0'])/1e6/d['execute'] for d in D],.25), q([(d['c1']-d['c0'])/1e6/d['execute'] for d in D],.75)))
    print('windows %d; walk thread-s %.2f; per window %.4f; walkers job wait (summed) %.2f; executor send-blocked %.3f; walker recv-wait %.2f; accumulator recv-wait %.2f' % (med([d['nwin'] for d in D]), med([d['walk'] for d in D]), med([d['walk']/d['nwin'] for d in D]), med([d['jobwait'] for d in D]), med([d['sendblk'] for d in D]), med([d['wrecv'] for d in D]), med([d['accrecv'] for d in D])))
    print('windows collected at %.3f; run built at %.3f; finish %.3f; build %.3f' % (med([d['collected'] for d in D]), med([d['built'] for d in D]), med([d['finish'] for d in D]), med([d['build'] for d in D])))
    lag=[a['d']['collected']-(a['s']['execute-range-done']-(a['s']['range-build-done']-a['d']['build'])) for a in sel]
    print('executor end -> windows collected (lag) %.3f (p25 %.3f p75 %.3f)' % (med(lag), q(lag,.25), q(lag,.75)))
    print('run built -> range-build-done (streamed commit tail) %.3f (p25 %.3f, p75 %.3f)' % (med([d['build']-d['built'] for d in D]), q([d['build']-d['built'] for d in D],.25), q([d['build']-d['built'] for d in D],.75)))
    print('slowest window is the last in %.0f%%; slowest window s %.3f' % (100*sum(1 for d in D if d.get('slow_i')==d['nwin']-1)/len(D), med([d.get('slow',0) for d in D])))
    o1=[d['oc1'] for d in D if 'oc1' in d]; o2=[d['oc2'] for d in D if 'oc2' in d]
    print('streamed commits: groups %.0f wait %.3f upload %.3f commit %.3f first@%.3f last@%.3f' % tuple(med([o[i] for o in o1]) for i in (0,1,2,3,5,6)))
    print('final commits:    groups %.0f wait %.3f upload %.3f commit %.3f first@%.3f last@%.3f' % tuple(med([o[i] for o in o2]) for i in (0,1,2,3,5,6)))
    import collections
    print('final commit groups histogram', collections.Counter(int(o[0]) for o in o2).most_common(5))
show(rows,'all')
for lo,hi in [(0,35),(50,65),(85,110),(110,400)]:
    show([a for a in rows if lo*1e6<=a['cycles']<hi*1e6], '%d-%d M'%(lo,hi))
