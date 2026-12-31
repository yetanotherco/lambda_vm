#!/usr/bin/env python3
"""Writes vectors.h: known-answer vectors for selftest.c, in the EF ABI's layout.

Sources: hashlib (SHA-256, RIPEMD-160), this file's own Keccak, secp256k1 and
BLAKE2b compression (checked against published vectors below), Python's pow
(MODEXP), and the precompile vectors in crypto/ethrex-crypto/testdata
(go-ethereum, p256), converted from the EVM input encoding to the EF one.

Run from anywhere: python3 -B gen_vectors.py
"""
import gzip
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
TESTDATA = os.path.join(ROOT, "crypto", "ethrex-crypto", "testdata")

# ---- Keccak-256 ---------------------------------------------------------------
RC = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
]
M64 = (1 << 64) - 1


def rol(x, n):
    n %= 64
    return ((x << n) | (x >> (64 - n))) & M64


def keccak_f(a):
    # a[x][y], the reference formulation (FIPS 202 section 3.2).
    r = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]
    for rc in RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ rol(c[(x + 1) % 5], 1) for x in range(5)]
        a = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = rol(a[x][y], r[x][y])
        a = [[b[x][y] ^ (~b[(x + 1) % 5][y] & b[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
        a[0][0] ^= rc
    return a


def keccak256(data):
    rate = 136
    msg = bytearray(data) + b"\x01"
    while len(msg) % rate:
        msg += b"\x00"
    msg[-1] |= 0x80
    a = [[0] * 5 for _ in range(5)]
    for off in range(0, len(msg), rate):
        for i in range(rate // 8):
            a[i % 5][i // 5] ^= int.from_bytes(msg[off + 8 * i: off + 8 * i + 8], "little")
        a = keccak_f(a)
    return b"".join(a[i % 5][i // 5].to_bytes(8, "little") for i in range(4))


assert keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
assert keccak256(b"abc").hex() == "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"

# ---- secp256k1 -------------------------------------------------------------------
P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)


def ec_add(p, q):
    if p is None:
        return q
    if q is None:
        return p
    if p[0] == q[0] and (p[1] + q[1]) % P == 0:
        return None
    if p == q:
        lam = 3 * p[0] * p[0] * pow(2 * p[1], -1, P) % P
    else:
        lam = (q[1] - p[1]) * pow(q[0] - p[0], -1, P) % P
    x = (lam * lam - p[0] - q[0]) % P
    return (x, (lam * (p[0] - x) - p[1]) % P)


def ec_mul(k, p):
    r = None
    while k:
        if k & 1:
            r = ec_add(r, p)
        p = ec_add(p, p)
        k >>= 1
    return r


def be32(x):
    return x.to_bytes(32, "big")


def ecdsa_case(d, z, k):
    """msg ‖ sig ‖ recid, and the key x ‖ y."""
    R = ec_mul(k, G)
    r = R[0] % N
    s = pow(k, -1, N) * (z + r * d) % N
    Q = ec_mul(d, G)
    return be32(z) + be32(r) + be32(s), R[1] & 1, be32(Q[0]) + be32(Q[1]), r, s


# ---- BLAKE2b compression (RFC 7693 F) ------------------------------------------------
IV = [0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
      0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179]
SIGMA = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4], [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13], [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11], [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5], [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
]


def ror(x, n):
    return ((x >> n) | (x << (64 - n))) & M64


def blake2f(rounds, h, m, t, f):
    v = h[:] + IV[:]
    v[12] ^= t[0]
    v[13] ^= t[1]
    if f:
        v[14] ^= M64

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & M64
        v[d] = ror(v[d] ^ v[a], 32)
        v[c] = (v[c] + v[d]) & M64
        v[b] = ror(v[b] ^ v[c], 24)
        v[a] = (v[a] + v[b] + y) & M64
        v[d] = ror(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & M64
        v[b] = ror(v[b] ^ v[c], 63)

    for i in range(rounds):
        s = SIGMA[i % 10]
        g(0, 4, 8, 12, m[s[0]], m[s[1]])
        g(1, 5, 9, 13, m[s[2]], m[s[3]])
        g(2, 6, 10, 14, m[s[4]], m[s[5]])
        g(3, 7, 11, 15, m[s[6]], m[s[7]])
        g(0, 5, 10, 15, m[s[8]], m[s[9]])
        g(1, 6, 11, 12, m[s[10]], m[s[11]])
        g(2, 7, 8, 13, m[s[12]], m[s[13]])
        g(3, 4, 9, 14, m[s[14]], m[s[15]])
    return [h[i] ^ v[i] ^ v[i + 8] for i in range(8)]


def le_words(b):
    return [int.from_bytes(b[i: i + 8], "little") for i in range(0, len(b), 8)]


def blake2f_ef(eip152_input):
    """The EIP-152 input (rounds BE ‖ h ‖ m ‖ t ‖ f) as the EF call's operands
    (rounds LE u32 ‖ h ‖ m ‖ t ‖ f), and the output h."""
    rounds = int.from_bytes(eip152_input[:4], "big")
    h, m, t, f = eip152_input[4:68], eip152_input[68:196], eip152_input[196:212], eip152_input[212]
    out = blake2f(rounds, le_words(h), le_words(m), le_words(t), f)
    return rounds.to_bytes(4, "little") + h + m + t + bytes([f]), b"".join(w.to_bytes(8, "little") for w in out)


# EIP-152 test vector 5: the one block of BLAKE2b-512("abc"), 12 rounds. Built
# here, its output checked against hashlib's BLAKE2b.
_h = IV[:]
_h[0] ^= 0x01010040  # digest 64 bytes, no key
EIP152_5 = (12).to_bytes(4, "big") + b"".join(w.to_bytes(8, "little") for w in _h) + b"abc".ljust(128, b"\0") \
    + (3).to_bytes(8, "little") + bytes(8) + b"\x01"
assert len(EIP152_5) == 213
assert blake2f_ef(EIP152_5)[1] == hashlib.blake2b(b"abc").digest()

# ---- precompile vector files ---------------------------------------------------------


def cases(rel):
    return json.load(gzip.open(os.path.join(TESTDATA, rel)))


def pick(rel, names):
    by = {c["Name"]: c for c in cases(rel)}
    return [(n, bytes.fromhex(by[n]["Input"]), bytes.fromhex(by[n]["Expected"])) for n in names]


def unpad(b):
    """EIP-2537 field elements (64 bytes, 16 zero) to packed 48-byte ones."""
    assert len(b) % 64 == 0
    out = b""
    for i in range(0, len(b), 64):
        assert b[i: i + 16] == bytes(16)
        out += b[i + 16: i + 64]
    return out


# ---- emit -----------------------------------------------------------------------------------
families = {}


def add(family, name, inp, out, ok=True):
    families.setdefault(family, []).append((name, inp, out, ok))


# Hashes. Lengths around the block edges; 1000 bytes is several blocks.
pattern = bytes((i * 131 + 7) & 0xFF for i in range(1000))
for n in [0, 3, 55, 56, 64, 135, 136, 137, 1000]:
    m = b"abc" if n == 3 else pattern[:n]
    add("keccak", "len%d" % n, m, keccak256(m))
    add("sha256", "len%d" % n, m, hashlib.sha256(m).digest())
add("ripemd160", "abc", b"abc", bytes(12) + hashlib.new("ripemd160", b"abc").digest())
add("ripemd160", "len1000", pattern, bytes(12) + hashlib.new("ripemd160", pattern).digest())

# ECRECOVER: in = msg ‖ r ‖ s ‖ recid (1 byte), out = x ‖ y.
d = 0x4C0883A69102937D6231471B5DBB6204FE5129617082792AE468D01A3F362318
z = int.from_bytes(hashlib.sha256(b"lambda accel").digest(), "big")
k = 0x1D8A4A4B1D1F5E8C2C1E0B4E6E5A3B2C1D0E0F1A2B3C4D5E6F708192A3B4C5D6
msgsig, recid, pub, r, s = ecdsa_case(d, z, k)
add("ecrecover", "valid", msgsig + bytes([recid]), pub)
# The other signature of the same key (s -> N - s flips R's parity).
add("ecrecover", "high_s", msgsig[:64] + be32(N - s) + bytes([recid ^ 1]), pub)
add("ecrecover", "r_zero", msgsig[:32] + bytes(32) + msgsig[64:] + bytes([recid]), b"", ok=False)
add("ecrecover", "s_at_n", msgsig[:64] + be32(N) + bytes([recid]), b"", ok=False)
add("ecrecover", "recid_2", msgsig + bytes([2]), b"", ok=False)
# r in range but no curve point has x = r: proven "no key" (status 2).
x_bad = next(x for x in range(1, 100) if pow((x**3 + 7) % P, (P - 1) // 2, P) == P - 1)
add("ecrecover", "r_not_an_x", msgsig[:32] + be32(x_bad) + msgsig[64:] + bytes([0]), b"", ok=False)

# P256VERIFY: in = msg ‖ r ‖ s ‖ x ‖ y, out = 1 byte (verified).
pv = cases("p256/p256Verify.json.gz")
good = next(c for c in pv if len(c["Input"]) == 320 and c["Expected"].endswith("01"))
bad = next(c for c in pv if len(c["Input"]) == 320 and c["Expected"] == "")
add("p256", good["Name"][:40], bytes.fromhex(good["Input"]), b"\x01")
add("p256", bad["Name"][:40], bytes.fromhex(bad["Input"]), b"\x00")

# MODEXP: in = base_len, exp_len, mod_len (4 bytes LE each) ‖ base ‖ exp ‖ mod.
def modexp_case(name, b, e, m):
    bl, el, ml = len(b), len(e), len(m)
    bi, ei, mi = (int.from_bytes(x, "big") for x in (b, e, m))
    res = 0 if mi == 0 else pow(bi, ei, mi)
    add("modexp", name, bl.to_bytes(4, "little") + el.to_bytes(4, "little") + ml.to_bytes(4, "little") + b + e + m,
        res.to_bytes(ml, "big") if ml else b"")


modexp_case("small", b"\x03", b"\x05", b"\x07")
modexp_case("fermat_32", be32(3), be32(N - 2), be32(N))
modexp_case("wide_100", pattern[:100], pattern[100:140], pattern[200:300])
modexp_case("zero_exp", be32(7), bytes(32), be32(13))
modexp_case("zero_mod", be32(7), be32(3), bytes(32))
modexp_case("mod_one", be32(7), be32(3), bytes(31) + b"\x01")

# BN254: the EVM inputs as they are (EF = EVM order: G2 imag first), right-padded.
for n, i, o in pick("go-ethereum/bn256Add.json.gz", ["chfast1", "cdetrio1", "cdetrio2"]):
    add("bn_add", n, i.ljust(128, b"\0"), o)
add("bn_add", "not_on_curve", be32(1) + be32(3) + bytes(64), b"", ok=False)
for n, i, o in pick("go-ethereum/bn256ScalarMul.json.gz", ["chfast1", "chfast2", "cdetrio1"]):
    add("bn_mul", n, i.ljust(96, b"\0"), o)
for n, i, o in pick("go-ethereum/bn256Pairing.json.gz", ["jeff1", "jeff6", "one_point"]):
    add("bn_pairing", n, i, o[-1:])
add("bn_pairing", "g1_not_on_curve", be32(1) + be32(3) + pick("go-ethereum/bn256Pairing.json.gz", ["jeff1"])[0][1][64:192],
    b"", ok=False)

# BLS12-381: EIP-2537 inputs unpadded to the EF's packed 48-byte elements.
for n, i, o in pick("go-ethereum/blsG1Add.json.gz", ["bls_g1add_(2*g1+3*g1=5*g1)", "bls_g1add_(inf+g1=g1)"]):
    add("bls_g1add", n, unpad(i), unpad(o))
for n, i, o in pick("go-ethereum/blsG2Add.json.gz", [c["Name"] for c in cases("go-ethereum/blsG2Add.json.gz")[:2]]):
    add("bls_g2add", n, unpad(i), unpad(o))


def msm(i, plen, slen=32):
    out = b""
    for off in range(0, len(i), plen + slen):
        out += unpad(i[off: off + plen]) + i[off + plen: off + plen + slen]
    return out


g1m = [c for c in cases("go-ethereum/blsG1MultiExp-subset.json.gz") if len(c["Input"]) // 2 <= 160 * 2][:2]
for c in g1m:
    add("bls_g1msm", c["Name"], msm(bytes.fromhex(c["Input"]), 128), unpad(bytes.fromhex(c["Expected"])))
g2m = [c for c in cases("go-ethereum/blsG2MultiExp-subset.json.gz") if len(c["Input"]) // 2 <= 288 * 2][:2]
for c in g2m:
    add("bls_g2msm", c["Name"], msm(bytes.fromhex(c["Input"]), 256), unpad(bytes.fromhex(c["Expected"])))
for n, i, o in pick("go-ethereum/blsPairing.json.gz",
                    ["bls_pairing_e(2*G1,3*G2)=e(6*G1,G2)", "bls_pairing_e(2*G1,3*G2)=e(5*G1,G2)"]):
    add("bls_pairing", n, unpad(i), o[-1:])
for c in cases("go-ethereum/blsMapG1.json.gz")[:2]:
    add("bls_map_g1", c["Name"], unpad(bytes.fromhex(c["Input"])), unpad(bytes.fromhex(c["Expected"])))
for c in cases("go-ethereum/blsMapG2.json.gz")[:2]:
    add("bls_map_g2", c["Name"], unpad(bytes.fromhex(c["Input"])), unpad(bytes.fromhex(c["Expected"])))

# KZG: in = commitment ‖ z ‖ y ‖ proof (the EF argument order), out = 1 byte.
pe = cases("go-ethereum/pointEvaluation.json.gz")[0]
i = bytes.fromhex(pe["Input"])
vh, zz, yy, cm, pf = i[:32], i[32:64], i[64:96], i[96:144], i[144:192]
assert pe["Expected"] != ""
add("kzg", pe["Name"], cm + zz + yy + pf, b"\x01")
yb = (int.from_bytes(yy, "big") ^ 1).to_bytes(32, "big")
add("kzg", "wrong_y", cm + zz + yb + pf, b"\x00")
add("kzg", "z_not_below_r", cm + b"\xff" * 32 + yy + pf, b"", ok=False)

# BLAKE2F: in = rounds (LE u32) ‖ h ‖ m ‖ t ‖ f, out = h.
ef, out = blake2f_ef(EIP152_5)
add("blake2f", "eip152_5", ef, out)
ef, out = blake2f_ef(bytes.fromhex("00000000") + EIP152_5[4:])
add("blake2f", "zero_rounds", ef, out)
add("blake2f", "f_is_2", ef[:-1] + b"\x02", b"", ok=False)

# U256 (little-endian limbs): in = op (8 bytes LE) ‖ a ‖ b ‖ m (32 bytes LE each),
# out = the result (32 bytes LE), or quotient ‖ remainder for the divmods.
# Ops: 0 add, 1 sub, 2 mul, 3 addmod, 4 mulmod, 5 exp, 6 div, 7 mod, 8 divmod,
# 9 sdiv, 10 smod, 11 sdivmod.
W = 2**256


def signed(x):
    return x - W if x >> 255 else x


def sdiv_evm(a, b):
    if b == 0:
        return 0
    sa, sb = signed(a), signed(b)
    q = abs(sa) // abs(sb)
    return (-q if (sa < 0) != (sb < 0) else q) % W


def smod_evm(a, b):
    if b == 0:
        return 0
    sa, sb = signed(a), signed(b)
    r = abs(sa) % abs(sb)
    return (-r if sa < 0 else r) % W


def u256_ops(a, b, m):
    return [
        (a + b) % W, (a - b) % W, (a * b) % W,
        0 if m == 0 else (a + b) % m, 0 if m == 0 else (a * b) % m,
        pow(a, b, W),
        0 if b == 0 else a // b, 0 if b == 0 else a % b,
        None,
        sdiv_evm(a, b), smod_evm(a, b),
        None,
    ]


big = int.from_bytes(hashlib.sha256(b"a").digest(), "big")
big2 = int.from_bytes(hashlib.sha256(b"b").digest(), "big")
triples = [
    ("big_big_bigm", big, big2, int.from_bytes(hashlib.sha256(b"m").digest(), "big")),
    ("ops_above_m", W - 1, W - 2, 2**200 + 12345),
    ("zero_divisor", big, 0, 0),
    ("small_divisor", big, 1000003, 97),
    ("pow2_divisor", big, 2**40, 2**40),
    ("one_limb", 0xDEADBEEFCAFEBABE, 0x123456789, 7),
    ("two_limb_divisor", big, 2**100 + 7, 2**128 + 51),
    ("a_below_b", 5, big, big),
    ("neg_by_neg1", 2**255, W - 1, W - 1),
    ("neg_by_pos", W - big2 % 2**250, 3 * 2**70 + 1, 2**70),
    ("exp_wide", 3, big, 1),
]
for name, a, b, m in triples:
    res = u256_ops(a, b, m)
    for op in range(12):
        if op == 8:
            out = (0 if b == 0 else a // b).to_bytes(32, "little") + (0 if b == 0 else a % b).to_bytes(32, "little")
        elif op == 11:
            out = sdiv_evm(a, b).to_bytes(32, "little") + smod_evm(a, b).to_bytes(32, "little")
        else:
            out = res[op].to_bytes(32, "little")
        add("u256", "%s_op%d" % (name, op),
            op.to_bytes(8, "little") + a.to_bytes(32, "little") + b.to_bytes(32, "little") + m.to_bytes(32, "little"), out)

# JUMPDEST analysis (vectors_jumpdest.h, for selftest_jumpdest.c): in = the code,
# padded to whole words with JUMPDEST bytes the call must ignore; out = the
# bitmap's words, little-endian. Written separately: only an executor with the
# call (ECALL -23) runs them.
def jump_dests(code):
    bits, i = [], 0
    while i < len(code):
        op = code[i]
        if op == 0x5B:
            bits.append(i)
        if 0x60 <= op <= 0x7F:
            i += op - 0x5F
        i += 1
    words = [0] * ((len(code) + 63) // 64)
    for b in bits:
        words[b // 64] |= 1 << (b % 64)
    return b"".join(w.to_bytes(8, "little") for w in words)


def bytecode(n, seed):
    out, x = bytearray(), seed
    while len(out) < n:
        x = (x * 6364136223846793005 + 1442695040888963407) % 2**64
        r = x >> 56
        out.append(0x5B if r < 64 else 0x60 + (r % 32) if r < 96 else r)
    return bytes(out[:n])


jd = []
for n, seed in [(1, 1), (7, 2), (63, 3), (64, 4), (65, 5), (200, 6), (1000, 7)]:
    code = bytecode(n, seed)
    jd.append(("random_%d" % n, code, jump_dests(code)))
jd.append(("push32_cut_by_end", b"\x5b" * 10 + b"\x7f" + b"\x5b" * 5, jump_dests(b"\x5b" * 10 + b"\x7f" + b"\x5b" * 5)))
jd.append(("all_jumpdests_130", b"\x5b" * 130, jump_dests(b"\x5b" * 130)))
assert jump_dests(b"\x60\x5b\x5b") == (4).to_bytes(8, "little")

# ---- write vectors.h --------------------------------------------------------------------


def carr(b):
    if not b:
        return "{0}"
    return "{" + ",".join("0x%02x" % x for x in b) + "}"


lines = [
    "/* Generated by gen_vectors.py; do not edit. */",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "typedef struct { const char* name; const uint8_t* in; size_t in_len; const uint8_t* out; size_t out_len; int ok; } vec_t;",
]
for fam, vs in families.items():
    for idx, (name, inp, out, ok) in enumerate(vs):
        lines.append("static const uint8_t %s_in_%d[] __attribute__((aligned(8))) = %s;" % (fam, idx, carr(inp)))
        lines.append("static const uint8_t %s_out_%d[] __attribute__((aligned(8))) = %s;" % (fam, idx, carr(out)))
    lines.append("static const vec_t VEC_%s[] = {" % fam.upper())
    for idx, (name, inp, out, ok) in enumerate(vs):
        lines.append('  {"%s", %s_in_%d, %d, %s_out_%d, %d, %d},' % (name.replace('"', "'"), fam, idx, len(inp), fam, idx, len(out), int(ok)))
    lines.append("};")
    lines.append("#define N_%s %d" % (fam.upper(), len(vs)))
open(os.path.join(HERE, "vectors.h"), "w").write("\n".join(lines) + "\n")

lines = lines[:4]
for idx, (name, code, bitmap) in enumerate(jd):
    padded = code + b"\x5b" * (-len(code) % 8)
    lines.append("static const uint8_t jd_in_%d[] __attribute__((aligned(8))) = %s;" % (idx, carr(padded)))
    lines.append("static const uint8_t jd_out_%d[] __attribute__((aligned(8))) = %s;" % (idx, carr(bitmap)))
lines.append("static const vec_t VEC_JUMPDEST[] = {")
for idx, (name, code, bitmap) in enumerate(jd):
    lines.append('  {"%s", jd_in_%d, %d, jd_out_%d, %d, 1},' % (name, idx, len(code), idx, len(bitmap)))
lines.append("};")
lines.append("#define N_JUMPDEST %d" % len(jd))
open(os.path.join(HERE, "vectors_jumpdest.h"), "w").write("\n".join(lines) + "\n")
print("vectors.h:", {f: len(v) for f, v in families.items()})
