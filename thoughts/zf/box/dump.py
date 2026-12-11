import sys,re
G=2**30
def parse(path):
    blocks={}; order=[]
    for line in open(path,errors='replace'):
        if 'owner-group-dump' not in line: continue
        parts=line.split(); att=parts[3]
        d=dict(kv.split('=',1) for kv in parts[6:] if '=' in kv)
        if att not in blocks: blocks[att]=[]; order.append(att)
        blocks[att].append(d)
    return order,blocks
if __name__=="__main__":
  for path in sys.argv[1:]:
    order,blocks=parse(path)
    for att in order:
        rows=blocks[att]
        print(f"== {path.split('/')[-1]} {att[:8]} n={len(rows)} ovl={sum(int(r['ovl']) for r in rows)}")
        print(" sl grp  cells(M) argue  enc+open  paid  span   ovl pout  need  free  open  ncols nup  sref lane")
        for r in rows:
            f=lambda k: float(r[k])
            span=f('end_b')-f('start_b')
            print(f" {int(r['slot']):2d} {int(r['group']):3d} {int(r['cells'])/1e6:8.1f} {f('argue'):.3f} {f('encode')+f('open'):.3f}   {f('open_paid'):.3f} {span:.3f}  {r['ovl']}   {r['planned_out']}  {int(r['need'])/G:5.2f} {int(r['free'])/G:5.2f} {int(r['plan_open'])/G:5.2f} {int(r['next_cols'])/G:5.2f} {r['next_up']}   {r['store_refused']}   {r['lane']}")
