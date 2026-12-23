module

public import LambdaVM.Field
public import LambdaVM.AluOp
public import LambdaVM.StaticLookup
public import LambdaVM.Tables.Bitwise
public import LambdaVM.Templates.IsBit

@[expose] public section

/-!
# LOCAL_BYTES (`prover/src/tables/local_bytes.rs`)

The source is the `.rs`: the spec's `spec/src/local_bytes.toml` exists only in PR #1049, which is
open, and is not on this branch.

Preprocessed table with one row per byte pair `(X, Y)`, indexed by `i = X + 2^8·Y`, exactly as
`preprocessed_columns` in that file. Four columns — `X`, `Y`, `X ∧ Y`,
`X ⊕ Y` — and three multiplicities. The chip has no constraints (`table_airs.rs` builds it with
`EmptyConstraints`): every receiver tuple comes from fixed columns, so there is nothing to
constrain.

It exists for one reason, and the reason is about the proof system and not about bytes: a
lookup on a **local** bus is argued under its own group's challenges, and only LOCAL_BYTES
receives those buses (`LOCAL_BUSES` in that file). A sender's group placement therefore
matters — a matching tuple in another group cannot balance a local send. None of that is
visible in the AIR, so none of it is stated here; what is stated is the table.

The table is BITWISE's byte half, with two differences that matter to a caller:

* **There is no `OR`.** `LOCAL_BYTE_ALU` serves `AND` and `XOR` only, where `BYTE_ALU` serves
  three operations. KECCAK_ROUND, its only sender today, uses exactly those two.
* **There is no `Z`.** BITWISE carries a shift amount and serves `IS_HALF`, `MSB8`, `MSB16`,
  `IS_B20` and `HWSL` besides; this table is `2^16` rows against BITWISE's `2^20`.

`Bitwise.Row`'s `and` and `xor` columns are the same functions of `(x, y)`, so the two bounds
this file needs are imported rather than reproved.
-/

namespace LambdaVM.LocalBytes

open LambdaVM.Bitwise (ByteAluMsg and_lt_256 xor_lt_256)

/-- `local_bytes::NUM_ROWS`, `1 <<< LOG_ROWS`. -/
def numRows : ℕ := 2^16

/-- The four precomputed columns of one row, as naturals. The three multiplicity columns are
the trace's, not the table's, so they are not here. -/
structure Row where
  x : ℕ
  y : ℕ
  and : ℕ
  xor : ℕ
deriving DecidableEq

/-- `local_bytes::row_of`, read backwards: the row index of the pair `(x, y)`. -/
def index (x y : ℕ) : ℕ := x + 2^8 * y

/-- The precomputed columns of `(x, y)`, the body of `preprocessed_columns`. -/
def rowOf (x y : ℕ) : Row := { x, y, and := x &&& y, xor := x ^^^ y }

/-- Row `i` of the table, with `%` and `/` where Rust writes `r % 256` and `r / 256`. -/
def row (i : ℕ) : Row := rowOf (i % 2^8) (i / 2^8 % 2^8)

def rows : List Row := (List.range numRows).map row

lemma mem_rows_iff {r : Row} : r ∈ rows ↔ ∃ i < numRows, row i = r := by
  simp [rows, List.mem_map, List.mem_range]

lemma index_lt {x y : ℕ} (hx : x < 2^8) (hy : y < 2^8) : index x y < numRows := by
  unfold index numRows; omega

lemma row_x_lt (i : ℕ) : (row i).x < 2^8 := Nat.mod_lt _ (by norm_num)
lemma row_y_lt (i : ℕ) : (row i).y < 2^8 := Nat.mod_lt _ (by norm_num)

lemma row_index {x y : ℕ} (hx : x < 2^8) (hy : y < 2^8) : row (index x y) = rowOf x y := by
  have h1 : index x y % 2^8 = x := by unfold index; omega
  have h2 : index x y / 2^8 % 2^8 = y := by unfold index; omega
  simp only [row, h1, h2]

lemma row_and (i : ℕ) : (row i).and = (row i).x &&& (row i).y := rfl
lemma row_xor (i : ℕ) : (row i).xor = (row i).x ^^^ (row i).y := rfl

lemma row_and_lt (i : ℕ) : (row i).and < 2^8 := by rw [row_and]; exact and_lt_256 (row_y_lt i)
lemma row_xor_lt (i : ℕ) : (row i).xor < 2^8 := by
  rw [row_xor]; exact xor_lt_256 (row_x_lt i) (row_y_lt i)

/-! ## The two local channels

`local_bytes::bus_interactions` is three receivers: one on `LOCAL_ARE_BYTES` and two on
`LOCAL_BYTE_ALU`, the second pair differing only in which column answers. -/

/-- `LOCAL_ARE_BYTES[X, Y]` (`BusId::LocalAreBytes`): both values are bytes. The guarantee is
`ARE_BYTES`'s word for word; the bus is what differs. -/
def localAreBytesTable : StaticLookupChannel (F p) fieldPair where
  name := "LOCAL_ARE_BYTES"
  table := rows.map fun r => ((r.x : F p), (r.y : F p))
  Guarantees | (x, y) => x.val < 2^8 ∧ y.val < 2^8
  guarantees_iff := by
    rintro ⟨x, y⟩
    simp only [List.mem_map, mem_rows_iff, Prod.mk.injEq]
    constructor
    · rintro ⟨hx, hy⟩
      refine ⟨row (index x.val y.val), ⟨_, index_lt hx hy, rfl⟩, ?_, ?_⟩
      · rw [row_index hx hy]; exact ZMod.natCast_zmod_val x
      · rw [row_index hx hy]; exact ZMod.natCast_zmod_val y
    · rintro ⟨r, ⟨i, _, rfl⟩, rfl, rfl⟩
      exact ⟨by rw [val_natCast_of_lt_two_pow_40 (by linarith [row_x_lt i])]; exact row_x_lt i,
             by rw [val_natCast_of_lt_two_pow_40 (by linarith [row_y_lt i])]; exact row_y_lt i⟩

abbrev LocalAreBytes : Channel (F p) fieldPair := localAreBytesTable.toChannel

/-- `LOCAL_BYTE_ALU[opsel, X, Y] -> out` (`BusId::LocalByteAlu`), `opsel` = AND 0 / XOR 2.
`OR` has no row here: `local_bytes::bus_interactions` emits two `LocalByteAlu` receivers, on
`MU_AND` and `MU_XOR`, and nothing answers an `OR` tuple. -/
def localByteAluTable : StaticLookupChannel (F p) ByteAluMsg where
  name := "LOCAL_BYTE_ALU"
  table := rows.flatMap fun r =>
    [ ⟨opselAND, r.x, r.y, r.and⟩, ⟨opselXOR, r.x, r.y, r.xor⟩ ]
  Guarantees
  | { opsel, x, y, out } =>
    x.val < 2^8 ∧ y.val < 2^8 ∧
      ((opsel = opselAND ∧ out.val = x.val &&& y.val) ∨
       (opsel = opselXOR ∧ out.val = x.val ^^^ y.val))
  guarantees_iff := by
    rintro ⟨opsel, x, y, out⟩
    simp only [List.mem_flatMap, mem_rows_iff, List.mem_cons,
      List.not_mem_nil, or_false, ByteAluMsg.mk.injEq]
    constructor
    · rintro ⟨hx, hy, hop⟩
      refine ⟨row (index x.val y.val), ⟨_, index_lt hx hy, rfl⟩, ?_⟩
      rw [row_index hx hy]
      simp only [rowOf]
      rcases hop with ⟨rfl, hout⟩ | ⟨rfl, hout⟩
      · left; refine ⟨by simp, (ZMod.natCast_zmod_val x).symm, (ZMod.natCast_zmod_val y).symm, ?_⟩
        rw [← hout]; exact (ZMod.natCast_zmod_val out).symm
      · right; refine ⟨by simp, (ZMod.natCast_zmod_val x).symm, (ZMod.natCast_zmod_val y).symm, ?_⟩
        rw [← hout]; exact (ZMod.natCast_zmod_val out).symm
    · rintro ⟨r, ⟨i, _, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl, rfl⟩⟩
      · refine ⟨?_, ?_, .inl ⟨rfl, ?_⟩⟩
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_x_lt i])]; exact row_x_lt i
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_y_lt i])]; exact row_y_lt i
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_and_lt i]),
              val_natCast_of_lt_two_pow_40 (by linarith [row_x_lt i]),
              val_natCast_of_lt_two_pow_40 (by linarith [row_y_lt i])]
          exact row_and i
      · refine ⟨?_, ?_, .inr ⟨rfl, ?_⟩⟩
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_x_lt i])]; exact row_x_lt i
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_y_lt i])]; exact row_y_lt i
        · rw [val_natCast_of_lt_two_pow_40 (by linarith [row_xor_lt i]),
              val_natCast_of_lt_two_pow_40 (by linarith [row_x_lt i]),
              val_natCast_of_lt_two_pow_40 (by linarith [row_y_lt i])]
          exact row_xor i

abbrev LocalByteAlu : Channel (F p) ByteAluMsg := localByteAluTable.toChannel

/-- `LOCAL_ARE_BYTES<X, Y>`: both `x` and `y` are bytes, checked on the local bus. The twin of
`areBytes` in `Templates/IsByte.lean`; a chip picks one by which bus its group argues. -/
@[circuit_norm]
def localAreBytes (x y : Expression (F p)) : Circuit (F p) Unit :=
  LocalAreBytes.pull (x, y)

-- Circuit inference does not unfold user wrappers; bridge this one to its body.
instance (x y : Expression (F p)) : ExplicitCircuit (localAreBytes x y) :=
  .of_eq (circuit' := LocalAreBytes.pull (x, y)) rfl (by infer_explicit_circuit)

end LambdaVM.LocalBytes
