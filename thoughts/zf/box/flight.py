import sys,re,os
root=sys.argv[1]
def ux(path,pat):
    d={}
    for line in open(path,errors='replace'):
        m=re.match(r'CLUSTER STAGE [CW]\S* ([0-9a-f]{32}) (\S+) t=[0-9.]+ unix_ms=(\d+)',line)
        if m and re.fullmatch(pat,m.group(2)): d.setdefault(m.group(1),{})[m.group(2)]=int(m.group(3))
    return d
for arm in sorted(os.listdir(root)):
    c=ux(f'{root}/{arm}/coordinator.log',r'leaf-frame-read-W0-\d+|join-prove-start|leaf-prove-end')
    w=ux(f'{root}/{arm}/worker.log',r'leaf-piece-\d+-write-end|leaf-prove-end')
    out=[]
    for a in list(c)[1:]:
        if a not in w: continue
        lastw=max(v for k,v in w[a].items() if 'write-end' in k)
        lastc=max(v for k,v in c[a].items() if 'frame-read' in k)
        wl=w[a]['leaf-prove-end']; cl=c[a]['leaf-prove-end']
        out.append(f"flight {lastc-lastw:5d}ms  Cleaf-Wleaf {cl-wl:+5d}ms")
    print(arm,' | '.join(out))
