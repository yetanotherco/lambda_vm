import sys, collections, re
sys.path.insert(0, sys.path[0])
from prof import load
PRIM = ('gp2/primitives/src/u256.rs', 'gp2/primitives/src/uint.rs', 'gp2/primitives/src/fixed_bytes.rs',
        'gp2/primitives/src/chunks.rs', 'gp2/primitives/src/heap.rs', 'gp2/primitives/src/hex.rs', 'gp2/primitives/src/lib.rs')
def classify(frames, real):
    names = [f[0] for f in frames]; files = [f[1] for f in frames]
    if any(n.startswith('swap64') for n in names): return 'byte swap (BE<->LE words)'
    if real in ('memcpy', 'memmove', 'memset', 'memcmp', 'bcmp') or real.startswith('compiler_builtins'): return 'memcpy/memset/memcmp'
    for (name, path) in frames:
        if path.startswith('rust/'):
            if 'alloc/src/raw_vec' in path or 'alloc/src/alloc.rs' in path: return 'alloc (vec growth, allocator)'
            continue
        if path in PRIM: continue
        if path.startswith('lvm/syscalls/src/allocator'): return 'alloc (vec growth, allocator)'
        if 'keccak' in path or 'keccak' in name: return 'keccak wrapper (call, cache, guards)'
        if path.startswith('lvm/syscalls/src/syscalls.rs'):
            return 'keccak wrapper (call, cache, guards)' if 'keccak' in name else 'other syscall wrappers'
        if path.startswith('lvm/crypto/ethrex-crypto') or path.startswith('lvm/syscalls/src/') or path.startswith('lvm/crypto/') or path.startswith('dep/'):
            return 'precompiles + signatures (bn254, ecrecover, modexp, sha256, kzg)'
        if path.startswith('guest/src/crypto.rs'): return 'precompiles + signatures (bn254, ecrecover, modexp, sha256, kzg)'
        if path == 'gp2/primitives/src/rlp.rs': return 'RLP encode/decode'
        if path == 'gp2/primitives/src/hash_table.rs' or path == 'gp2/primitives/src/avl.rs':
            blob = ' '.join(names) + ' ' + real
            if 'KeccakKey' in blob or 'NodeEntry' in blob or 'witness' in blob: return 'witness index (node/code table by hash)'
            if 'trie::' in real: return 'witness trie: decode + reads'
            return 'state cache (account/slot tables, journal)'
        if path.startswith('gp2/trie/src/post_state') or path.startswith('gp2/trie/src/root_builder'): return 'post-state + ordered roots (MPT rebuild)'
        if path.startswith('gp2/trie/src/witness'): return 'witness index (node/code table by hash)'
        if path.startswith('gp2/trie/'): return 'witness trie: decode + reads'
        if path.startswith('gp2/evm/src/state.rs') or path.startswith('gp2/evm/src/storage.rs') or path.startswith('gp2/evm/src/bal'):
            return 'state cache (account/slot tables, journal)'
        if path.startswith('gp2/evm/src/code.rs'): return 'code prep (copy, JUMPDEST call)'
        if path.startswith('gp2/evm/src/precompiles'): return 'precompiles + signatures (bn254, ecrecover, modexp, sha256, kzg)'
        if path.startswith('gp2/evm/src/transaction') or path.startswith('gp2/evm/src/execution') or path.startswith('gp2/evm/src/environment'):
            return 'tx decode, intrinsic gas, top-level'
        if path.startswith('gp2/evm/src/memory'): return 'EVM memory (grow, copy, ranges)'
        if path.startswith('gp2/evm/src/frames') or path.startswith('gp2/evm/src/system') or path.startswith('gp2/evm/src/delegation'):
            return 'EVM calls/frames (CALL, CREATE, return)'
        if path.startswith('gp2/evm/'):
            return 'EVM interpreter: handlers + dispatch'
        if path.startswith('gp2/stateless/'): return 'block level: header, receipts, bloom, requests'
        if path.startswith('gp2/ssz/'): return 'input decode (SSZ)'
        if path.startswith('guest/src/main.rs'): return 'guest main + output commit'
        if path.startswith('ethrex_gp2.'): continue
        return 'other: ' + path
    return 'other: ' + real
if __name__ == '__main__':
    d = sys.argv[1]; blocks = sys.argv[2].split(',')
    table = collections.OrderedDict(); tots = {}
    for b in blocks:
        rows = load(f'{d}/sym_{b}.tsv', f'{d}/nm.txt')
        agg = collections.Counter(); tot = 0
        for pc, n, frames, real in rows:
            agg[classify(frames, real)] += n; tot += n
        tots[b] = tot
        for k, v in agg.items(): table.setdefault(k, {})[b] = v
    keys = sorted(table, key=lambda k: -sum(table[k].values()))
    print('| component | ' + ' | '.join(blocks) + ' | share (sum) |')
    print('|---|' + '---:|' * (len(blocks) + 1))
    allt = sum(tots.values())
    for k in keys:
        s = sum(table[k].values())
        print('| %s | ' % k + ' | '.join('%.2f M (%.1f%%)' % (table[k].get(b, 0) / 1e6, 100.0 * table[k].get(b, 0) / tots[b]) for b in blocks) + ' | %.1f%% |' % (100.0 * s / allt))
    print('| total | ' + ' | '.join('%.2f M' % (tots[b] / 1e6) for b in blocks) + ' | |')
