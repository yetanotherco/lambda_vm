"""The two tables of ethcount.sh's logs: V-1 (the checker's work, V's cell model) and F-1 (the last proof by phase)."""
import collections, glob, os, re, sys
Q = ("q_sample", "q_leaf", "q_path", "q_fold", "q_claim", "q_final")
LAST = ("statement", "ladder", "constraint", "reduce", "batch", "round_sumcheck", "round_ood", "final_poly", "final_weight") + Q
def net(c):
    """Base operations outside the extension's own: each extension operation's limbs taken off."""
    c = collections.Counter(c)
    a = c["base_add_raw"] - 3*c["ext_add"] - 2*c["ext_mul"] - 4*c["ext_square"] - 3*c["ext_double"] - c["mix_add"]
    s = c["base_sub_raw"] - 3*c["ext_sub"] - c["mix_sub"]
    m = c["base_mul"] - 3*c["mix_mul"]
    return a, s, m
def read(path):
    text = open(path, errors="replace").read()
    steps = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for step, phase, rest in re.findall(r"^OPCOUNT \[(.*?)\] (\w+):(.*)$", text, re.M):
        for k, v in re.findall(r"(\w+)=(\d+)", rest):
            steps[step][phase][k] += int(v)
    return text, steps
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    name = os.path.basename(path)[:-4]
    if not re.match(r"(gen|tuned|rec)-", name): continue
    text, steps = read(path)
    if "verified in" not in text: print(f"== {name}: not verified, left out"); continue
    print(f"== {name}")
    total = collections.Counter()
    for ph in steps.values():
        for c in ph.values(): total.update(c)
    if not name.startswith("rec-"):
        g = lambda rx: (lambda m: int(m.group(1)) if m else 0)(re.search(rx, text))
        N = g(r"(\d+) instrs, \d+ new shapes"); L = g(r"over (\d+) leaves in \d+ entries"); E = g(r"\((\d+) items, \d+ templates")
        emitted = g(r"(\d+) leaves emitted"); new = g(r"instrs, (\d+) new shapes")
        J, T = total["pages"], total["tmpl_cells"]
        core = [160*N + 64*L + 128*E + 512*J + 24*T + 32*u for u in (total["lane_products"], total["lane_column_products"])]
        b3 = total["b3_sponge"] + total["b3_other"]
        hashes = 2874*(b3 + total["file_bytes"]//64) + 35520*total["keccak_f"]
        low, high = 2*core[0] + 0.2e9 + hashes, 2*core[1] + 0.2e9 + hashes
        a, s, m = net(total)
        print(f"  N={N} L={L} (emitted {emitted}) E={E} J={J} T={T} lane products={total['lane_products']} lane-column={total['lane_column_products']} new shapes={new}")
        print(f"  field: ext mul {total['ext_mul']+total['ext_square']} mix mul {total['mix_mul']} base mul {m} ext add/sub {total['ext_add']+total['ext_sub']} base add/sub {a+s}")
        print(f"  hashes: BLAKE3 {b3} compressions, Keccak-f {total['keccak_f']}, release bytes {total['file_bytes']}; stream words {total['stream_words']}")
        mem = re.findall(r"OPMEM \[.*?\] allocated_since_start=(\d+) live=\d+ most_live=(\d+)", text)
        if mem: print(f"  memory: {int(mem[-1][0])/1e6:.0f} MB allocated in all, {int(mem[-1][1])/1e6:.0f} MB most live; {re.search('RSSKB=.*', text).group(0)}")
        print(f"  ESTIMATE: core {core[0]/1e9:.2f}..{core[1]/1e9:.2f} G, with frame and hashes {low/1e9:.2f}..{high/1e9:.2f} G cells, + 0..3.0 G boundary; segments of 2^29: {low/2**29:.1f}..{(high+3.01e9)/2**29:.1f}; seconds at 1 G/s {low/1e9:.1f}..{(high+3.01e9)/1e9:.1f}")
    last = collections.defaultdict(collections.Counter)
    for step, ph in steps.items():
        for p, c in ph.items():
            if p in LAST: last[p].update(c)
    shape = re.search(r"^OPSHAPE (.*)$", text, re.M); body = re.search(r"^OPBODY (\d+)", text, re.M)
    print(f"  F-1 last proof {body.group(1) if body else '?'} bytes; {shape.group(1) if shape else '?'}")
    head = "ext_mul ext_sq mix_mul base_mul ext_addsub base_addsub inv b3_sponge b3_other absorbed opened nodes".split()
    print("  " + "phase".ljust(15) + "".join(h.rjust(12) for h in head))
    def row(label, c):
        a, s, m = net(c)
        v = [c["ext_mul"], c["ext_square"], c["mix_mul"], m, c["ext_add"]+c["ext_sub"], a+s, c["base_inv"], c["b3_sponge"], c["b3_other"], c["absorbed_bytes"], c["opened_bytes"], c["node_bytes"]]
        print("  " + label.ljust(15) + "".join(str(x).rjust(12) for x in v))
    out, qs = collections.Counter(), collections.Counter()
    for p in LAST:
        row(p, last[p]); (qs if p in Q else out).update(last[p])
    row("OUTSIDE", out); row("QUERIES", qs)
