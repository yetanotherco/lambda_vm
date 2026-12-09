#!/usr/bin/env python3
# mk-code-dict.py <train-codes.bin> <recent.tsv> <budget-bytes> <out-prefix> <workdir>
# The training blocks' codes that save the most permutations (blocks using it x permutations), up to
# the byte budget. Writes <out>.idx (keccak || offset u32 || len u32, sorted by the hash's first 8
# bytes little-endian), <out>.bin (codes back to back) and <out>.sha256 (the chosen codes' sha256, hex).
import sys, hashlib, subprocess, os, re, collections
src, tsv, budget, out, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
os.makedirs(work, exist_ok=True)
data = open(src, 'rb').read(); i = 0; codes = {}
while i < len(data):
    n = int.from_bytes(data[i:i + 4], 'little'); c = data[i + 4:i + 4 + n]; i += 4 + n
    codes[hashlib.sha256(c).hexdigest()[:20]] = c
blocks = collections.defaultdict(set)
for l in open(tsv):
    b, cid, ln = l.split(); blocks[b].add(cid)
score = collections.Counter()
for b, ids in blocks.items():
    for cid in ids:
        if cid in codes: score[cid] += len(codes[cid]) // 136 + 1
chosen = []; used = 0
for cid, _ in score.most_common():
    if used + len(codes[cid]) > budget: continue
    chosen.append(cid); used += len(codes[cid])
empty = subprocess.run(['openssl', 'dgst', '-keccak-256'], input=b'', capture_output=True).stdout.decode()
assert 'c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470' in empty, empty
paths = []
for k, cid in enumerate(chosen):
    p = os.path.join(work, '%05d' % k); open(p, 'wb').write(codes[cid]); paths.append(p)
kec = {}
for b in range(0, len(paths), 400):
    r = subprocess.run(['openssl', 'dgst', '-keccak-256'] + paths[b:b + 400], capture_output=True, text=True, check=True)
    for line in r.stdout.splitlines():
        m = re.match(r'KECCAK-256\((.*)\)= ([0-9a-f]{64})', line)
        kec[chosen[int(os.path.basename(m.group(1)))]] = bytes.fromhex(m.group(2))
assert len(kec) == len(chosen)
blob = b''; rows = []
for cid in chosen:
    c = codes[cid]
    # 8-aligned in the blob, with 40 zero bytes after each code (room for a reader past the end)
    while len(blob) % 8: blob += b'\0'
    rows.append((kec[cid], len(blob), len(c))); blob += c + b'\0' * 40
rows.sort(key=lambda r: (int.from_bytes(r[0][:8], 'little'), r[0]))
open(out + '.idx', 'wb').write(b''.join(h + o.to_bytes(4, 'little') + n.to_bytes(4, 'little') for h, o, n in rows))
open(out + '.bin', 'wb').write(blob)
open(out + '.sha256', 'w').write('\n'.join(hashlib.sha256(codes[c]).hexdigest() for c in chosen) + '\n')
for p in paths: os.remove(p)
print('codes', len(chosen), 'code bytes', used, 'blob', len(blob), 'index', 40 * len(rows))
