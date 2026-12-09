#!/usr/bin/env python3
# codes-census.py <out.tsv> <files...> : per block, each witness code's id (sha256 prefix) and length.
# Reads ethrex-replay cache JSONs (witness.codes) and GP2 inputs (.bin: optional LPR1 envelope, 0x1401, SSZ body).
import sys, json, hashlib, re, os
from multiprocessing import Pool
def u32(b, i): return int.from_bytes(b[i:i + 4], 'little')
def varlist(b):
    if not b: return []
    n = u32(b, 0) // 4
    offs = [u32(b, 4 * i) for i in range(n)] + [len(b)]
    return [b[offs[i]:offs[i + 1]] for i in range(n)]
def one(path):
    num = int(re.findall(r'(\d{8})', os.path.basename(path))[-1])
    if path.endswith('.json'):
        d = json.load(open(path))
        codes = [bytes.fromhex(c[2:]) for c in d['witness']['codes']]
        nodes = [bytes.fromhex(c[2:]) for c in d['witness']['state']]
    else:
        b = open(path, 'rb').read()
        if b[:4] == b'LPR1': b = b[8:8 + u32(b, 4)]
        assert b[:2] == b'\x14\x01', path
        body = b[2:]
        wit = body[u32(body, 4):]
        o_state, o_codes, o_headers = u32(wit, 0), u32(wit, 4), u32(wit, 8)
        codes = varlist(wit[o_codes:o_headers]); nodes = varlist(wit[o_state:o_codes])
    rows = [(num, hashlib.sha256(c).hexdigest()[:20], len(c)) for c in codes]
    node_perms = sum(len(n) // 136 + 1 for n in nodes)
    return rows, (num, len(nodes), node_perms)
if __name__ == '__main__':
    out = sys.argv[1]; files = sys.argv[2:]
    with Pool(24) as p: res = p.map(one, files, chunksize=4)
    with open(out, 'w') as f:
        for rows, _ in res:
            for r in rows: f.write('%d\t%s\t%d\n' % r)
    with open(out + '.nodes', 'w') as f:
        for _, r in res: f.write('%d\t%d\t%d\n' % r)
    print('blocks', len(res), 'codes', sum(len(r) for r, _ in res))
