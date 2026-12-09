#!/usr/bin/env python3
# mix.py <elf> <pcs.tsv> : executed-instruction mix by mnemonic
import subprocess, sys, collections, re
elf, pcs = sys.argv[1:3]
cnt = {}
for l in open(pcs):
    pc, n = l.split(); cnt[int(pc, 16)] = int(n)
p = subprocess.run(['llvm-objdump', '-d', '--no-show-raw-insn', '-M', 'no-aliases', elf], capture_output=True, text=True)
mix = collections.Counter(); tot = 0
for l in p.stdout.splitlines():
    m = re.match(r'\s*([0-9a-f]+):\s+(\S+)', l)
    if not m: continue
    a = int(m.group(1), 16)
    if a in cnt:
        mix[m.group(2)] += cnt[a]; tot += cnt[a]
groups = collections.Counter()
def grp(m):
    if m in ('ld',): return 'load 8B (ld)'
    if m in ('lw', 'lwu', 'lh', 'lhu', 'lb', 'lbu'): return 'load <8B (' + m + ')'
    if m == 'sd': return 'store 8B (sd)'
    if m in ('sw', 'sh', 'sb'): return 'store <8B (' + m + ')'
    if m in ('slli', 'srli', 'srai', 'sll', 'srl', 'sra', 'slliw', 'srliw', 'sraiw', 'sllw', 'srlw', 'sraw'): return 'shift'
    if m in ('beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu'): return 'branch'
    if m in ('jal', 'jalr'): return 'jump/call'
    if m.startswith('mul') or m.startswith('div') or m.startswith('rem'): return 'mul/div'
    if m in ('and', 'andi', 'or', 'ori', 'xor', 'xori'): return 'bitwise (and/or/xor)'
    if m in ('slt', 'slti', 'sltu', 'sltiu'): return 'set-less-than'
    if m in ('add', 'addi', 'sub', 'addw', 'addiw', 'subw', 'lui', 'auipc'): return 'add/sub/li'
    if m == 'ecall': return 'ecall'
    return 'other:' + m
for m, n in mix.items(): groups[grp(m)] += n
print('total', tot)
for g, n in groups.most_common(): print('%-24s %11d %5.1f%%' % (g, n, 100.0 * n / tot))
