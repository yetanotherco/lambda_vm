#!/usr/bin/env python3
# mk-code-table.py <train-codes.bin> <code_table.bin> <workdir>
# Each distinct code's sha256 (hashlib) and keccak256 (openssl dgst -keccak-256), 64 bytes an entry,
# sorted by the digest's first 8 bytes read little-endian.
import sys, hashlib, subprocess, os, re
src, out, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
data = open(src, 'rb').read(); i = 0; codes = []
while i < len(data):
    n = int.from_bytes(data[i:i + 4], 'little'); codes.append(data[i + 4:i + 4 + n]); i += 4 + n
assert hashlib.sha256(b'').hexdigest().startswith('e3b0c442')
empty = subprocess.run(['openssl', 'dgst', '-keccak-256'], input=b'', capture_output=True).stdout.decode()
assert 'c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470' in empty, empty
entries = {}
paths = []
for k, c in enumerate(codes):
    p = os.path.join(work, '%05d' % k); open(p, 'wb').write(c); paths.append(p)
for b in range(0, len(paths), 400):
    r = subprocess.run(['openssl', 'dgst', '-keccak-256'] + paths[b:b + 400], capture_output=True, text=True, check=True)
    for line in r.stdout.splitlines():
        m = re.match(r'KECCAK-256\((.*)\)= ([0-9a-f]{64})', line)
        k = int(os.path.basename(m.group(1)))
        entries[hashlib.sha256(codes[k]).digest()] = bytes.fromhex(m.group(2))
assert len(entries) == len(codes), (len(entries), len(codes))
rows = sorted(entries.items(), key=lambda e: (int.from_bytes(e[0][:8], 'little'), e[0]))
open(out, 'wb').write(b''.join(s + k for s, k in rows))
for p in paths: os.remove(p)
print('entries', len(rows), 'table bytes', 64 * len(rows))
