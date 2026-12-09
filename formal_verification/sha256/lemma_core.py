"""
Lemma 6-8: the SHA256 core chip (prover/src/tables/sha256.rs), the row of one
compression call under the word memory format.

The row reads and writes memory as 8-byte words: each word a message carries
is the little-endian sum of eight byte columns (`word_at`, through
`word_memory::word_of_bytes`), and every one of the 128 byte columns of the
state, the block and the result is range-checked by `ARE_BYTES` in pairs
(`byte_pair_checks` over H, M, OUT). The rounds, the schedule and the
feed-forward read the same columns big-endian (`be`). Lemma 7 shows the bounds
are what make that reading unique: two byte vectors that satisfy them and give
memory's word give the same big-endian words, and the words the row writes are
canonical. Like lemma 6, it is a congruence mod p over the integers, since the
message's halves are field elements.

The row has no pointer arithmetic of its own: a word's key is the register's
low word plus 8i, and only the page table mints keys (aligned, below 2^32), so
no address bound is modeled here.
"""
import sys

from z3 import ULE, BitVec, Int, Or, Solver, sat, unsat

P = (1 << 64) - (1 << 32) + 1          # Goldilocks
TWO32 = 1 << 32
M32 = TWO32 - 1


# ---------------------------------------------------------------- lemma 6 ----
def feed_forward(bug=None):
    """`MU * (h_i + last_i - out_i - 2^32 * carry_i) = 0` with carry_i a bit
    (sha256.rs `check_bits(b, &mut id, CARRY, 8)`), h_i and out_i the big-endian
    recompositions of four memory bytes.

    Claim: out_i is uniquely (h_i + last_i) mod 2^32.
    """
    s = Solver()
    h, last, out, carry, kf = (Int(n) for n in ("h", "last", "out", "carry", "kf"))
    s.add(h >= 0, h <= M32)            # four bytes, big-endian recomposition
    s.add(last >= 0, last <= M32)      # from the ShaRound bus
    if bug == "drop_out_range":
        s.add(out >= 0, out < P)
    else:
        s.add(out >= 0, out <= M32)    # AreBytes on the output byte pairs
    if bug == "drop_carry_bit":
        s.add(carry >= 0, carry < P)
    else:
        s.add(Or(carry == 0, carry == 1))
    # The circuit emits this over the FIELD, so it is a congruence mod p, not an
    # integer identity. Writing `== 0` instead let the integer ranges force the
    # carry to a bit on their own and made `drop_carry_bit` sit green while
    # testing nothing — the constraint has to be modeled where it lives.
    s.add(h + last - out - TWO32 * carry == kf * P)
    # counterexample sought: out is not the true low 32 bits
    s.add(out != (h + last) % TWO32)
    return s.check()


# ---------------------------------------------------------------- lemma 7 ----
def _le(bs):
    return sum(bs[k] * (1 << (8 * k)) for k in range(4))


def _be(bs):
    return sum(bs[j] * (1 << (8 * (3 - j))) for j in range(4))


def word_bytes_no_wrap(bug=None):
    """Step 1, over the integers mod p: given the bytes' bounds, two byte
    vectors whose halves agree mod p have halves equal as integers (the
    multiple of p is 0), since each half is below 2^32 < p.
    """
    s = Solver()
    bs = [Int(f"b{k}") for k in range(4)]
    cs = [Int(f"c{k}") for k in range(4)]
    k = Int("k")
    bound = P - 1 if bug == "drop_byte_bounds" else 255
    for v in bs + cs:
        s.add(v >= 0, v <= bound)
    s.add(_le(bs) - _le(cs) == k * P)
    # counterexample sought: the halves agree mod p but not as integers
    s.add(k != 0)
    return s.check()


def word_bytes_unique(bug=None):
    """Step 2, as bitvectors wide enough not to wrap (64 bits a byte, the
    bound explicit, never the sort's): equal little-endian halves of bounded
    bytes mean equal bytes, so the big-endian words differ nowhere.

    Together with step 1: memory's word has one big-endian reading.
    """
    s = Solver()
    bs = [BitVec(f"b{k}", 64) for k in range(8)]
    cs = [BitVec(f"c{k}", 64) for k in range(8)]
    if bug != "drop_byte_bounds":
        for v in bs + cs:
            s.add(ULE(v, 255))
    le = lambda xs: sum(xs[k] << (8 * k) for k in range(4))
    be = lambda xs: sum(xs[j] << (8 * (3 - j)) for j in range(4))
    s.add(le(bs[:4]) == le(cs[:4]), le(bs[4:]) == le(cs[4:]))
    s.add(Or(be(bs[:4]) != be(cs[:4]), be(bs[4:]) != be(cs[4:])))
    return s.check()


def written_canonical(bug=None):
    """The halves of a word the row writes are below 2^32 as integers, so the
    word token it produces is canonical (the format's rule for chip writes)."""
    s = Solver()
    bs = [Int(f"b{k}") for k in range(4)]
    bound = P - 1 if bug == "drop_byte_bounds" else 255
    for v in bs:
        s.add(v >= 0, v <= bound)
    half, k = Int("half"), Int("k")
    s.add(half >= 0, half < P)          # the half as the field element it is
    s.add(_le(bs) - half == k * P)
    s.add(half > M32)
    return s.check()


# ---------------------------------------------------------------- lemma 8 ----
def be_cast():
    """The memory boundary is big-endian while the chips are little-endian
    inside. `be(c)` in sha256_common.rs sums byte_j * 2^(8*(3-j)); check that it really
    is the big-endian reading, and that swapping it for little-endian is a
    different function (so the check is not vacuous)."""
    s = Solver()
    bs = [Int(f"byte_{j}") for j in range(4)]
    for v in bs:
        s.add(v >= 0, v <= 255)
    be = sum(bs[j] * (1 << (8 * (3 - j))) for j in range(4))
    spec = bs[0] * (1 << 24) + bs[1] * (1 << 16) + bs[2] * (1 << 8) + bs[3]
    s.add(be != spec)
    ok = s.check()

    s2 = Solver()
    bs2 = [Int(f"byte_{j}") for j in range(4)]
    for v in bs2:
        s2.add(v >= 0, v <= 255)
    le = sum(bs2[j] * (1 << (8 * j)) for j in range(4))
    spec2 = bs2[0] * (1 << 24) + bs2[1] * (1 << 16) + bs2[2] * (1 << 8) + bs2[3]
    s2.add(le != spec2)
    return ok, s2.check()


def positive_control():
    """Non-vacuity: two byte vectors with equal halves exist (the same one), and
    the feed-forward has models with a real carry."""
    s = Solver()
    bs = [Int(f"b{k}") for k in range(8)]
    for v in bs:
        s.add(v >= 1, v <= 255)
    s.add(_le(bs[:4]) == 0x01020304)
    first = s.check()
    s2 = Solver()
    h, last, out = Int("h"), Int("last"), Int("out")
    s2.add(h >= 0, h <= M32, last >= 0, last <= M32, out >= 0, out <= M32)
    s2.add(h + last - out == TWO32)
    return first, s2.check()


if __name__ == "__main__":
    first, second = positive_control()
    print("=== positive controls (non-vacuity) ===")
    print("  word halves have byte models:        ", first)
    print("  the feed-forward has a real carry:   ", second)

    controls = [("feed_forward      drop_out_range", feed_forward("drop_out_range")),
                ("feed_forward      drop_carry_bit", feed_forward("drop_carry_bit")),
                ("word_bytes_no_wrap drop_byte_bounds", word_bytes_no_wrap("drop_byte_bounds")),
                ("word_bytes_unique drop_byte_bounds", word_bytes_unique("drop_byte_bounds")),
                ("written_canonical drop_byte_bounds", written_canonical("drop_byte_bounds"))]
    print("\n=== negative controls (each MUST be sat) ===")
    for name, r in controls:
        print(f"  {name:<36} {str(r):<6} {'CAUGHT' if r == sat else '!!! MISSED'}")

    print("\n=== lemma 8: the big-endian cast ===")
    be_ok, le_ok = be_cast()
    print(f"  be(c) is the big-endian reading: {be_ok}")
    print(f"  little-endian would differ:      {le_ok} (sat = the check is not vacuous)")

    print("\n=== lemma 6: the feed-forward ===")
    print("  out_i uniquely (h_i + last_i) mod 2^32:", feed_forward())

    print("\n=== lemma 7: the word messages' bytes, mod p ===")
    print("  equal halves mod p are equal integers:   ", word_bytes_no_wrap())
    print("  equal halves have equal big-endian words:", word_bytes_unique())
    print("  a written half is canonical:             ", written_canonical())

    bad = 0
    if first != sat or second != sat:
        print("  FAIL a positive control"); bad += 1
    if any(r != sat for _, r in controls):
        print("  FAIL a control did not flip"); bad += 1
    be_ok, le_ok = be_cast()
    if be_ok != unsat or le_ok != sat:
        print("  FAIL the big-endian cast check"); bad += 1
    if (feed_forward() != unsat or word_bytes_no_wrap() != unsat
            or word_bytes_unique() != unsat or written_canonical() != unsat):
        print("  FAIL a lemma is not unsat"); bad += 1
    sys.exit(1 if bad else 0)
