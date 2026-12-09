#!/usr/bin/env python3
# dump-codes.py <out.bin> <cache.json...> : distinct witness codes of the given blocks, [u32 len][bytes] each
import sys, json, hashlib
from multiprocessing import Pool
def one(path):
    d = json.load(open(path))
    return [bytes.fromhex(c[2:]) for c in d['witness']['codes']]
if __name__ == '__main__':
    out = sys.argv[1]; seen = set(); n = 0; total = 0
    with Pool(12) as p, open(out, 'wb') as f:
        for codes in p.imap(one, sys.argv[2:], chunksize=4):
            for c in codes:
                if len(c) < 136: continue
                h = hashlib.sha256(c).digest()
                if h in seen: continue
                seen.add(h); f.write(len(c).to_bytes(4, 'little')); f.write(c); n += 1; total += len(c)
    print('codes', n, 'bytes', total)
