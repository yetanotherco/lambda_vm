#!/usr/bin/env python3
# strip-codes.py <dict.sha256> <in.bin> <out.bin> : the GP2 input without the witness codes the dictionary holds
import sys, hashlib
def u32(b, i): return int.from_bytes(b[i:i + 4], 'little')
def varlist(b):
    if not b: return []
    n = u32(b, 0) // 4
    offs = [u32(b, 4 * i) for i in range(n)] + [len(b)]
    return [b[offs[i]:offs[i + 1]] for i in range(n)]
def encode(items):
    out = b''; off = 4 * len(items)
    for it in items: out += off.to_bytes(4, 'little'); off += len(it)
    return out + b''.join(items)
known = set(open(sys.argv[1]).read().split())
raw = open(sys.argv[2], 'rb').read()
envelope = raw[:4] == b'LPR1'
inner = raw[8:8 + u32(raw, 4)] if envelope else raw
records = raw[8 + u32(raw, 4):] if envelope else b''
assert inner[:2] == b'\x14\x01'
body = inner[2:]
o_wit = u32(body, 4); wit = body[o_wit:]
o_state, o_codes, o_headers = u32(wit, 0), u32(wit, 4), u32(wit, 8)
assert o_state == 12
codes = varlist(wit[o_codes:o_headers])
assert encode(codes) == wit[o_codes:o_headers]
kept = [c for c in codes if hashlib.sha256(c).hexdigest() not in known]
new_codes = encode(kept)
new_wit = (o_state.to_bytes(4, 'little') + o_codes.to_bytes(4, 'little') + (o_codes + len(new_codes)).to_bytes(4, 'little')
           + wit[12:o_codes] + new_codes + wit[o_headers:])
new_inner = inner[:2] + body[:o_wit] + new_wit
out = (b'LPR1' + len(new_inner).to_bytes(4, 'little') + new_inner + records) if envelope else new_inner
open(sys.argv[3], 'wb').write(out)
perm = lambda cs: sum(len(c) // 136 + 1 for c in cs if c)
print('%s: codes %d -> %d, code bytes %d -> %d, code perms %d -> %d, input %d -> %d B' % (
    sys.argv[2].split('_')[-1], len(codes), len(kept), sum(map(len, codes)), sum(map(len, kept)), perm(codes), perm(kept), len(raw), len(out)))
