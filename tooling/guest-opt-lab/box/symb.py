#!/usr/bin/env python3
# symb.py <elf> <pcs.tsv> <out.tsv> : per pc: count, inline chain (innermost first) "func@file:line|..."
import subprocess, sys
elf, pcs, out = sys.argv[1:4]
rows = []
for l in open(pcs):
    pc, n = l.split()
    rows.append((pc, int(n)))
p = subprocess.run(['llvm-addr2line', '-e', elf, '-i', '-f', '-C', '-a'] + ['0x' + pc for pc, _ in rows],
                   capture_output=True, text=True, check=True)
chains = {}
cur = None
lines = p.stdout.splitlines()
i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith('0x'):
        cur = l[2:].lstrip('0') or '0'
        chains[cur] = []
        i += 1
        continue
    func = l
    loc = lines[i + 1] if i + 1 < len(lines) else '?'
    loc = loc.split(' (discriminator')[0]
    chains[cur].append(func + '@' + loc)
    i += 2
with open(out, 'w') as f:
    for pc, n in rows:
        key = pc.lstrip('0') or '0'
        f.write('%s\t%d\t%s\n' % (pc, n, '|'.join(chains.get(key, ['?']))))
