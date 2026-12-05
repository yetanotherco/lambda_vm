"""Re-check every `sha256_*.rs:NN` citation in this directory against the files.

The citations are the gate's only audit trail into the Rust: the README makes
faithfulness of the model to the circuit a human obligation, and the citations
are how a reviewer discharges it. PR #950 found every citation in the keccak
gate stale — one had been wrong for three days because an unrelated PR grew the
file. This script makes that a check instead of a hope.

It verifies the cited line ranges still contain the identifier the comment
names, not merely that the file is long enough.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
RS = {
    "sha256_round.rs": ROOT / "prover/src/tables/sha256_round.rs",
    "sha256_schedule.rs": ROOT / "prover/src/tables/sha256_schedule.rs",
    "sha256_common.rs": ROOT / "prover/src/tables/sha256_common.rs",
    "sha256.rs": ROOT / "executor/src/sha256.rs",
    "core.rs": ROOT / "prover/src/tables/sha256.rs",
}

# what each cited range must still contain, so a citation that drifted onto
# unrelated code is caught rather than merely one that ran off the end
EXPECT = [
    ("sha256_round.rs", 15, 42, "pub const MU"),
    ("sha256_round.rs", 72, 76, "put_bits(r, E_"),
    ("sha256_round.rs", 73, 78, "put_bytes(r, G"),
    ("sha256_round.rs", 91, 94, "r[OUT_E + 1]"),
    ("sha256_round.rs", 114, 140, "BusId::ByteAlu"),
    ("sha256_round.rs", 149, 153, "BusId::IsHalfword"),
    ("sha256_round.rs", 154, 154, "BusId::AreBytes"),
    ("sha256_round.rs", 167, 179, "send(BusId::ShaRound"),
    ("sha256_round.rs", 194, 198, "1u64 << (8 * j)"),
    ("sha256_round.rs", 199, 199, "let half"),
    ("sha256_round.rs", 202, 204, "check_bits"),
    ("sha256_round.rs", 208, 209, "let maj"),
    ("sha256_round.rs", 213, 221, "CARRY_E"),
    ("sha256_schedule.rs", 40, 54, "pub const MU"),
    ("sha256_schedule.rs", 109, 111, "BusId::IsHalfword"),
    ("sha256_schedule.rs", 112, 116, "BusId::AreBytes"),
    ("sha256_schedule.rs", 174, 182, "b.main(0, CARRY)"),
    ("sha256_schedule.rs", 185, 192, "(b.const_base(1) - b.main(0, MU)) * b.main(0, AMOUNT)"),
    ("sha256_schedule.rs", 169, 171, "check_bits"),
    ("sha256.rs", 3, 12, "pub const K"),
    ("sha256.rs", 13, 15, "pub const IV"),
    ("sha256_common.rs", 30, 32, "pub fn be"),
    ("core.rs", 271, 274, "fn word_at"),
    ("core.rs", 319, 323, "byte_pair_checks"),
    ("core.rs", 360, 363, "check_bits(b, &mut id, CARRY, 8)"),
    ("core.rs", 364, 379, "CARRY + i"),
]

bad = 0
for fname, lo, hi, needle in EXPECT:
    path = RS[fname]
    if not path.exists():
        print(f"MISSING  {fname}: {path}")
        bad += 1
        continue
    lines = path.read_text().splitlines()
    if hi > len(lines):
        print(f"STALE    {fname}:{lo}-{hi} — file has {len(lines)} lines")
        bad += 1
        continue
    window = "\n".join(lines[lo - 1:hi])
    if needle not in window:
        print(f"STALE    {fname}:{lo}-{hi} — no {needle!r} in the cited range")
        actual = [i + 1 for i, l in enumerate(lines) if needle in l]
        print(f"         {needle!r} is at line(s) {actual[:6]}")
        bad += 1
    else:
        print(f"ok       {fname}:{lo}-{hi} contains {needle!r}")

print()
print("ALL CITATIONS FRESH" if not bad else f"{bad} STALE CITATION(S) — fix before trusting the gate")
sys.exit(1 if bad else 0)
