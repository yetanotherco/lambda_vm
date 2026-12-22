module

public import LambdaVM.Field
public import LambdaVM.Mu
public import LambdaVM.AluOp
public import LambdaVM.Buses.Alu
public import LambdaVM.Buses.Cpu32
public import LambdaVM.Buses.Memw
public import LambdaVM.Tables.Bitwise
public import LambdaVM.Tables.Decode
public import LambdaVM.Templates.Add
public import LambdaVM.Templates.IsBit
public import LambdaVM.Templates.IsByte
public import LambdaVM.Templates.Sign

@[expose] public section

/-!
# CPU32, the `*W` instruction chip (`prover/src/tables/cpu32.rs`)

RV64 has a handful of instructions -- `ADDW`, `SUBW`, `SLLW` and the rest -- that work on the
low 32 bits of their operands and sign-extend the 32-bit result back to 64. The main CPU does
not execute them: it hands each one over the `CPU32` bus, and this chip answers. Every `*W`
instruction is ALU-only, so there is no branch, memory or syscall path here (`cpu32.rs:3`).

One row, in the order the spec groups it:

- **decode**: pull `DECODE[pc, imm, packed_decode]`, with `word_instr` the constant `1`;
- **read**: up to two register reads over `MEMW`, at `T` and `T + 1`;
- **extend**: sign- or zero-extend the low word of each source into a 64-bit operand,
  with `signed` read out of `alu_flags` bit 5 through one `BYTE_ALU[AND, 32, alu_flags]`;
- **compute**: either the `ADD`/`SUB` fast path, as two carry templates, or an `ALU` lookup;
- **write**: sign-extend the low word of the result and write it to `rd` over `MEMW`, at `T + 2`;
- **answer**: push `CPU32[timestamp, pc] -> half_instruction_length` back to the CPU.

## Which spec this is

`cpu32.toml` in `zf/spec-update` at `402ad9389` (PR #1049), which is open. It differs from
`origin/main` and `origin/spec/main` in exactly the places the prover changed:

- the register reads and the write are `MEMW` requests, of the two shapes `Buses/Memw.lean`
  describes. The older spec has the architecture before `MEMW_R`;
- the five padding constraints `(1 − μ)·flag` for `read_register1/2`, `write_register`,
  `signed` and `res_sign`, which the older spec does not have;
- the byte range checks go to `ARE_BYTES[x, 0]`, where the older spec has `IS_BYTE`.

`cpu32.rs` and the PR's TOML agree on every constraint and every interaction; the TOML even
cites the `.rs` line by line. This file follows them both.

## The wire shapes

`rv1` and `rv2` are `DWordWHH`: two halfwords for the low word, then the whole high word. The
`MEMW` message carries the register as a `DWordWL`, so the low word goes out as
`rv[0] + 2^16·rv[1]` and the high word as it is (`register_dword`, `cpu32.rs:268`). `res` is
`DWordHL`, four halfwords, and goes into `ALU` as two words the same way.
-/

namespace LambdaVM.CPU32

open LambdaVM.Bitwise (IsHalf Msb16 ByteAlu)

/-- A source register, in column order: its index, whether it is read, the value as
`DWordWHH` -- two halves for the low word, then the whole high word -- and the sign bit of the
low word. Six columns. -/
structure Src (F : Type) where
  rs : F
  read : F
  h0 : F
  h1 : F
  w1 : F
  sgn : F
deriving ProvableStruct

/-- `res` as `DWordHL`: four halfwords. -/
structure Halves4 (F : Type) where
  x0 : F
  x1 : F
  x2 : F
  x3 : F
deriving ProvableStruct

/-- One CPU32 row, in column order (`cpu32.rs:37`). Thirty-eight columns. -/
structure Row (F : Type) where
  ts : DWordWL F
  pc : DWordWL F
  src1 : Src F
  arg1 : DWordWL F
  src2 : Src F
  imm : DWordWL F
  arg2 : DWordWL F
  res : Halves4 F
  resSign : F
  rd : F
  writeRegister : F
  rvd : DWordWL F
  alu : F
  aluFlags : F
  add : F
  sub : F
  halfLen : F
  signed : F
  mu : F
deriving ProvableStruct

/-- `2^32 − 1`, the high word of a negative sign extension (`HI_FILL`, `cpu32.rs:103`). -/
def hiFill : ℕ := 2 ^ 32 - 1

/-- `packed_decode`, the `[[variables.virtual]]` of `cpu32.toml`: the decode flags and bytes
at their `packed_decode_shrunk` offsets, with `word_instr` the constant `1` and every
memory, branch and syscall field zero. -/
def packedDecode (r : Var Row (F p)) : Expression (F p) :=
  1 * r.src1.read + 2 * r.src2.read + 4 * r.writeRegister + 8
    + 16 * r.alu + 32 * r.add + 64 * r.sub
    + 1024 * r.src1.rs + 262144 * r.src2.rs + 67108864 * r.rd
    + 17179869184 * r.halfLen + 4398046511104 * r.aluFlags

/-- The low word of `rv1` read back from its two halves. -/
def rv1Lo (r : Var Row (F p)) : Expression (F p) := r.src1.h0 + 65536 * r.src1.h1

/-- The low word of `rv2` read back from its two halves. -/
def rv2Lo (r : Var Row (F p)) : Expression (F p) := r.src2.h0 + 65536 * r.src2.h1

/-- `res` as a `DWordWL`, the shape `ALU` and the `ADD`/`SUB` templates take it in. -/
def resWL (r : Var Row (F p)) : DWordWL (Expression (F p)) :=
  ⟨r.res.x0 + 65536 * r.res.x1, r.res.x2 + 65536 * r.res.x3⟩

/-- A register-read request: the register at `2·rs` with `value` as the old value too, since a
read writes back what it found. `old` first; see `Buses/Memw.lean`. -/
def regRead (rs lo hi off : Expression (F p)) (ts0 ts1 : Expression (F p)) :
    Var Memw.ReadMsg (F p) :=
  { old := #v[lo, hi, 0, 0, 0, 0, 0, 0]
    req :=
      { isRegister := 1
        address := ⟨2 * rs, 0⟩
        value := #v[lo, hi, 0, 0, 0, 0, 0, 0]
        timestamp := ⟨ts0 + off, ts1⟩
        write2 := 1
        write4 := 0
        write8 := 0 } }

/-- The write of `rd` at `T + 2`. -/
def regWrite (r : Var Row (F p)) : Var Memw.Req (F p) :=
  { isRegister := 1
    address := ⟨2 * r.rd, 0⟩
    value := #v[r.rvd.lo, r.rvd.hi, 0, 0, 0, 0, 0, 0]
    timestamp := ⟨r.ts.lo + 2, r.ts.hi⟩
    write2 := 1
    write4 := 0
    write8 := 0 }

def main (prog : DECODE.Program) (r : Var Row (F p)) : Circuit (F p) Unit := do
  -- range: IS_BIT on the six flags and on μ (`cpu32.rs:614`, idx 0-6)
  isBit r.src1.read
  isBit r.src2.read
  isBit r.writeRegister
  isBit r.alu
  isBit r.add
  isBit r.sub
  isBit r.mu
  -- alu: ADD<ADD; arg1, arg2> = res, and SUB<SUB; arg1, arg2> = res as ADD<SUB; arg2, res> = arg1
  addIf r.add r.arg1 r.arg2 (resWL r)
  addIf r.sub r.arg2 (resWL r) r.arg1
  -- mem: an unread register's limbs are zero
  assertZero ((1 - r.src1.read) * r.src1.h0)
  assertZero ((1 - r.src1.read) * r.src1.h1)
  assertZero ((1 - r.src1.read) * r.src1.w1)
  assertZero ((1 - r.src2.read) * r.src2.h0)
  assertZero ((1 - r.src2.read) * r.src2.h1)
  assertZero ((1 - r.src2.read) * r.src2.w1)
  -- ext: the extension arithmetic for arg1, arg2 and rvd
  assertZero (r.arg1.lo - rv1Lo r)
  assertZero (r.arg1.hi - (hiFill : F p) * r.src1.sgn)
  assertZero (r.arg2.lo - rv2Lo r - r.imm.lo)
  assertZero (r.arg2.hi - (hiFill : F p) * r.src2.sgn - r.imm.hi)
  assertZero (r.rvd.lo - (resWL r).lo)
  assertZero (r.rvd.hi - (hiFill : F p) * r.resSign)
  -- ext: SIGN<rv·_sign; rv·[1], signed>, one MSB16 pull each gated by `signed`
  sign r.signed r.src1.h1 r.src1.sgn
  sign r.signed r.src2.h1 r.src2.sgn
  -- assumptions: reading rs2 forces each immediate word to zero
  assertZero (r.src2.read * r.imm.lo)
  assertZero (r.src2.read * r.imm.hi)
  -- alu: a padding row sets no flag and sends no ALU lookup
  assertZero ((1 - r.mu) * r.src1.read)
  assertZero ((1 - r.mu) * r.src2.read)
  assertZero ((1 - r.mu) * r.writeRegister)
  assertZero ((1 - r.mu) * r.signed)
  assertZero ((1 - r.mu) * r.resSign)
  assertZero ((1 - r.mu) * r.alu)
  -- decode: the instruction at `pc`
  (DECODE.channel prog).pullUpTo muMax r.mu
    ⟨r.pc.lo, r.pc.hi, r.imm.lo, r.imm.hi, packedDecode r⟩
  -- range: the five byte fields, as ARE_BYTES[x, 0]
  isByte r.mu r.halfLen
  isByte r.mu r.aluFlags
  isByte r.mu r.src1.rs
  isByte r.mu r.src2.rs
  isByte r.mu r.rd
  -- range: the halves of the two low words and of the result
  IsHalf.pullUpTo muMax r.mu r.src1.h0
  IsHalf.pullUpTo muMax r.mu r.src1.h1
  IsHalf.pullUpTo muMax r.mu r.src2.h0
  IsHalf.pullUpTo muMax r.mu r.src2.h1
  IsHalf.pullUpTo muMax r.mu r.res.x0
  IsHalf.pullUpTo muMax r.mu r.res.x1
  IsHalf.pullUpTo muMax r.mu r.res.x2
  IsHalf.pullUpTo muMax r.mu r.res.x3
  -- mem: read rs1 at T, rs2 at T + 1, write rd at T + 2
  Memw.readChannel.pullUpTo muMax r.src1.read
    (regRead r.src1.rs (rv1Lo r) r.src1.w1 0 r.ts.lo r.ts.hi)
  Memw.readChannel.pullUpTo muMax r.src2.read
    (regRead r.src2.rs (rv2Lo r) r.src2.w1 1 r.ts.lo r.ts.hi)
  Memw.writeChannel.pullUpTo muMax r.writeRegister (regWrite r)
  -- alu: ALU[arg1, arg2, alu_flags] -> res
  Alu.channel.pullUpTo muMax r.alu
    ⟨r.arg1.lo, r.arg1.hi, r.arg2.lo, r.arg2.hi, r.aluFlags, (resWL r).lo, (resWL r).hi⟩
  -- ext: BYTE_ALU[AND, 32, alu_flags] -> 32·signed
  ByteAlu.pullUpTo muMax r.mu ⟨(opselAND : F p), 32, r.aluFlags, 32 * r.signed⟩
  -- ext: MSB16[res[1]] -> res_sign; the result is always sign-extended, so gated by μ
  Msb16.pullUpTo muMax r.mu (r.res.x1, r.resSign)
  -- logup: answer the CPU
  Cpu32.channel.emitUpTo muMax r.mu ⟨r.ts.lo, r.ts.hi, r.pc.lo, r.pc.hi, r.halfLen⟩

/-- The program the export is taken against. `DECODE`'s message does not depend on it -- the
program only says which messages the table answers -- so any program exports the same
circuit. -/
def exportProgram : DECODE.Program := ⟨[], by simp, by simp⟩

/-! ## What a row means -/

/-- The counted spellings this chip pulls on. -/
abbrev IsHalfC : RawChannel (F p) := IsHalf.counted muMax
abbrev Msb16C : RawChannel (F p) := Msb16.counted muMax
abbrev ByteAluC : RawChannel (F p) := ByteAlu.counted muMax
abbrev DecodeC (prog : DECODE.Program) : RawChannel (F p) := (DECODE.channel prog).counted muMax

/-- `x` extended from a 32-bit word to 64 bits: by its sign when `s = 1`, by zeros otherwise.
`ext 1` is the sign extension RV64 applies to every `*W` result. -/
def ext (s w : ℕ) : ℕ := if s = 1 ∧ 2 ^ 31 ≤ w then w + 2 ^ 32 * hiFill else w

/-- The low word of `rv1`, of `rv2` and of `res`, read from their halves on naturals. -/
def lo1 (r : Row (F p)) : ℕ := r.src1.h0.val + 2 ^ 16 * r.src1.h1.val
def lo2 (r : Row (F p)) : ℕ := r.src2.h0.val + 2 ^ 16 * r.src2.h1.val
def resLo (r : Row (F p)) : ℕ := r.res.x0.val + 2 ^ 16 * r.res.x1.val

/-- `res` as a 64-bit natural. -/
def resVal (r : Row (F p)) : ℕ := resLo r + 2 ^ 32 * (r.res.x2.val + 2 ^ 16 * r.res.x3.val)

/-- `packed_decode` on a filled row: the value spelling of `packedDecode`. -/
def packedVal (r : Row (F p)) : F p :=
  1 * r.src1.read + 2 * r.src2.read + 4 * r.writeRegister + 8
    + 16 * r.alu + 32 * r.add + 64 * r.sub
    + 1024 * r.src1.rs + 262144 * r.src2.rs + 67108864 * r.rd
    + 17179869184 * r.halfLen + 4398046511104 * r.aluFlags

/-- The `ALU` message a row sends, on a filled row. -/
def aluMsg (r : Row (F p)) : Alu.Msg (F p) :=
  ⟨r.arg1.lo, r.arg1.hi, r.arg2.lo, r.arg2.hi, r.aluFlags,
   r.res.x0 + 65536 * r.res.x1, r.res.x2 + 65536 * r.res.x3⟩

/-- `signed` is bit 5 of a flag byte: what `BYTE_ALU[AND, 32, alu_flags]` returns, over 32. -/
theorem and32 {y : ℕ} (hy : y < 256) : 32 &&& y = 32 * (y / 32 % 2) := by
  interval_cases y <;> decide

/-- A value below two is a bit. -/
theorem bit_of_val {s : F p} (h : s.val < 2) : s = 0 ∨ s = 1 := isBool_of_val_lt_two h

/-- The fill word on a bit: `(2^32 − 1)·s` is `2^32 − 1` or `0`, read as a natural. -/
theorem fill_val {s : F p} (hs : s = 0 ∨ s = 1) :
    ((hiFill : F p) * s).val = hiFill * s.val := by
  have hf : ((hiFill : ℕ) : F p).val = hiFill :=
    val_natCast_of_lt_two_pow_40 (by simp only [hiFill]; norm_num)
  rcases hs with rfl | rfl
  · simp
  · rw [mul_one, hf, val_one_eq, mul_one]

/-- A word read from two halfwords. -/
theorem word_val {a b : F p} (ha : a.val < 2 ^ 16) (hb : b.val < 2 ^ 16) :
    (a + 65536 * b).val = a.val + 2 ^ 16 * b.val := by
  rw [val_limb (by omega)]; norm_num

/-- **The extension, on naturals.** A low word `h0 + 2^16·h1` with its sign bit `sg` -- the top
bit of `h1` when extending by sign, zero otherwise -- and `2^32 − 1` times that bit as its high
word is `ext s` of the low word. -/
theorem ext_of_sign {s sg h0 h1 : ℕ} (b0 : h0 < 2 ^ 16) (b1 : h1 < 2 ^ 16)
    (hsg : sg = if s = 1 then h1 / 2 ^ 15 else 0) :
    h0 + 2 ^ 16 * h1 + 2 ^ 32 * (hiFill * sg) = ext s (h0 + 2 ^ 16 * h1) := by
  unfold ext hiFill
  subst hsg
  split_ifs <;> omega

/-- **`signed` from one `BYTE_ALU` answer.** `BYTE_ALU[AND, 32, alu_flags] = 32·signed` with the
flags a byte makes `signed` exactly bit 5 of the flags -- and so a bit, which no `IS_BIT` on
this chip says. -/
theorem signed_of_and {s f : F p} (hf : f.val < 256)
    (h : (32 * s).val = (32 : F p).val &&& f.val) :
    s.val = f.val / 32 % 2 ∧ (s = 0 ∨ s = 1) := by
  have h32 : (32 : F p).val = 32 := val_ofNat 32 (by norm_num)
  rw [h32, and32 hf] at h
  have hb : f.val / 32 % 2 < 2 := Nat.mod_lt _ (by norm_num)
  have e : (32 : F p) * s = (32 : F p) * ((f.val / 32 % 2 : ℕ) : F p) := by
    have := congrArg (fun n : ℕ => (n : F p)) h
    simp only [ZMod.natCast_zmod_val] at this
    rw [this]; push_cast; ring
  have hne : (32 : F p) ≠ 0 := by
    intro h0
    have := congrArg ZMod.val h0
    rw [h32, ZMod.val_zero] at this
    norm_num at this
  have hs := mul_left_cancel₀ hne e
  have hv : s.val = f.val / 32 % 2 := by rw [hs]; exact val_natCast_of_lt_two_pow_40 (by omega)
  exact ⟨hv, bit_of_val (by omega)⟩

/-- Two different `opsel` values are different field elements. -/
theorem opsel_ne {a b : ℕ} (ha : a < 2 ^ 40) (hb : b < 2 ^ 40) (hne : a ≠ b)
    (h : ((a : ℕ) : F p) = ((b : ℕ) : F p)) : False :=
  hne (by rw [← val_natCast_of_lt_two_pow_40 (n := a) ha, h,
    val_natCast_of_lt_two_pow_40 (n := b) hb])

/-- **What a row establishes.**

On every row, padding included, the six flags and `μ` are bits; a source that is not read has
its three value columns zero; and when `rs2` is read the immediate is zero, so the second
operand is one or the other and never their sum. And a padding row (`μ = 0`)
reads no register, writes none, sends no `ALU` lookup and has `signed` and `res_sign` zero:
the `MEMW` and `ALU` interactions go out with the flags as multiplicities, not `μ`, so without
this a padding row could send a register request nobody accounts for. These come from the
`IS_BIT` and padding constraints alone, with no lookup, which is why they need no guard.

On an active row, the row runs the instruction the program holds at `pc`: the `DECODE` pull names an entry of
the committed table whose `pc` and immediate are the row's and whose packed fields are the
row's flags and bytes; the bytes are bytes and the eight halves (`rv1`, `rv2` and `res`, low
limbs first) are below `2^16`, so `lo1`, `lo2`, `resLo` and `resVal` are the words they name.
`signed` is bit 5 of `alu_flags`. The two operands are each two words below `2^32` -- the
pair `ALU` receives -- and are the low words of
the sources extended by `signed` -- or, when `rs2` is not read, the immediate -- and the value
written back is the low word of the result, sign-extended. The result itself is the sum on the
`ADD` path, the difference on the `SUB` path, and on the `ALU` path whatever the ALU bus
guarantees for the operation `alu_flags` names.

Nothing is claimed about the register values read: `MEMW` carries no guarantee (see
`Buses/Memw.lean`), so what ties `rv1` and `rv2` to the register file is the ensemble's
balance, not this row. -/
def RowSpec (prog : DECODE.Program) (r : Row (F p)) : Prop :=
  IsBool r.src1.read ∧ IsBool r.src2.read ∧ IsBool r.writeRegister ∧
  IsBool r.alu ∧ IsBool r.add ∧ IsBool r.sub ∧ IsBool r.mu ∧
  (r.src1.read = 0 → r.src1.h0 = 0 ∧ r.src1.h1 = 0 ∧ r.src1.w1 = 0) ∧
  (r.src2.read = 0 → r.src2.h0 = 0 ∧ r.src2.h1 = 0 ∧ r.src2.w1 = 0) ∧
  (r.src2.read ≠ 0 → r.imm.lo = 0 ∧ r.imm.hi = 0) ∧
  (r.mu = 0 → r.src1.read = 0 ∧ r.src2.read = 0 ∧ r.writeRegister = 0 ∧
    r.alu = 0 ∧ r.signed = 0 ∧ r.resSign = 0) ∧
  (r.mu ≠ 0 →
    (∃ e ∈ prog.entries,
      r.pc.lo.val = e.pcLo ∧ r.pc.hi.val = e.pcHi ∧
      r.imm.lo.val = e.immLo ∧ r.imm.hi.val = e.immHi ∧
      (packedVal r).val = DecodeCore.pack e.fields) ∧
    r.halfLen.val < 2 ^ 8 ∧ r.aluFlags.val < 2 ^ 8 ∧
    r.src1.rs.val < 2 ^ 8 ∧ r.src2.rs.val < 2 ^ 8 ∧ r.rd.val < 2 ^ 8 ∧
    r.src1.h0.val < 2 ^ 16 ∧ r.src1.h1.val < 2 ^ 16 ∧
    r.src2.h0.val < 2 ^ 16 ∧ r.src2.h1.val < 2 ^ 16 ∧
    r.res.x0.val < 2 ^ 16 ∧ r.res.x1.val < 2 ^ 16 ∧
    r.res.x2.val < 2 ^ 16 ∧ r.res.x3.val < 2 ^ 16 ∧
    r.signed.val = r.aluFlags.val / 32 % 2 ∧
    r.arg1.lo.val < 2 ^ 32 ∧ r.arg1.hi.val < 2 ^ 32 ∧
    r.arg2.lo.val < 2 ^ 32 ∧ r.arg2.hi.val < 2 ^ 32 ∧
    dword r.arg1.lo r.arg1.hi = ext r.signed.val (lo1 r) ∧
    (r.src2.read = 0 → dword r.arg2.lo r.arg2.hi = dword r.imm.lo r.imm.hi) ∧
    (r.src2.read ≠ 0 → dword r.arg2.lo r.arg2.hi = ext r.signed.val (lo2 r)) ∧
    dword r.rvd.lo r.rvd.hi = ext 1 (resLo r) ∧
    (r.add ≠ 0 →
      resVal r = (dword r.arg1.lo r.arg1.hi + dword r.arg2.lo r.arg2.hi) % 2 ^ 64) ∧
    (r.sub ≠ 0 →
      (dword r.arg2.lo r.arg2.hi + resVal r) % 2 ^ 64 = dword r.arg1.lo r.arg1.hi) ∧
    (r.alu ≠ 0 → Alu.Guarantees (aluMsg r)))

/-- **A guarded `ADD`, honestly filled.** When `cond` is off both carry constraints vanish; when
it is on and `lhs + rhs = sum (mod 2^64)` on words in range, the two carries are the bits of
the limb-wise addition. The completeness half of both fast paths. -/
theorem addIf_complete {c l0 l1 r0 r1 s0 s1 : F p} (hc : IsBool c)
    (hl0 : l0.val < 2 ^ 32) (hl1 : l1.val < 2 ^ 32) (hr0 : r0.val < 2 ^ 32)
    (hr1 : r1.val < 2 ^ 32) (hs0 : s0.val < 2 ^ 32) (hs1 : s1.val < 2 ^ 32)
    (hsum : c ≠ 0 → (dword l0 l1 + dword r0 r1) % 2 ^ 64 = dword s0 s1) :
    c * ((l0 + r0 - s0) * inv32) * (1 - (l0 + r0 - s0) * inv32) = 0 ∧
    c * ((l1 + r1 + (l0 + r0 - s0) * inv32 - s1) * inv32) *
      (1 - (l1 + r1 + (l0 + r0 - s0) * inv32 - s1) * inv32) = 0 := by
  rcases hc with rfl | rfl
  · simp
  · obtain ⟨k0, k1, hk0, hk1, -, -, hc0k, hc1k⟩ :=
      Add.carries_of_sum hl0 hl1 hr0 hr1 hs0 hs1 (hsum one_ne_zero)
    rw [hc1k, hc0k]
    refine ⟨?_, ?_⟩
    · rcases (by omega : k0 = 0 ∨ k0 = 1) with rfl | rfl <;> simp
    · rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;> simp

/-- **The honest prover's row**, as `generate_cpu32_trace` fills it from a `Cpu32Operation`
and `compute_aux`: bit flags, bytes and halves in range, `signed` read off the flags, the
unread register limbs and -- when `rs2` is read -- the immediate zero, the sign bits the top
bits of their halves, the extension columns computed from them, and a result that is the sum
or the difference on the fast paths and what the ALU answers otherwise. An active row is one
of the program's instructions. The all-zero padding row is inside this model. The Rust
generator itself is not formalized. -/
def Honest (prog : DECODE.Program) (r : Row (F p)) : Prop :=
  IsBool r.src1.read ∧ IsBool r.src2.read ∧ IsBool r.writeRegister ∧ IsBool r.alu ∧
  IsBool r.add ∧ IsBool r.sub ∧ IsBool r.mu ∧ IsBool r.signed ∧
  (r.mu = 0 → r.src1.read = 0 ∧ r.src2.read = 0 ∧ r.writeRegister = 0 ∧ r.signed = 0 ∧
    r.resSign = 0 ∧ r.alu = 0) ∧
  (r.mu ≠ 0 → ∃ e ∈ prog.entries,
      r.pc.lo.val = e.pcLo ∧ r.pc.hi.val = e.pcHi ∧
      r.imm.lo.val = e.immLo ∧ r.imm.hi.val = e.immHi ∧
      (packedVal r).val = DecodeCore.pack e.fields) ∧
  r.halfLen.val < 2 ^ 8 ∧ r.aluFlags.val < 2 ^ 8 ∧
  r.src1.rs.val < 2 ^ 8 ∧ r.src2.rs.val < 2 ^ 8 ∧ r.rd.val < 2 ^ 8 ∧
  r.src1.h0.val < 2 ^ 16 ∧ r.src1.h1.val < 2 ^ 16 ∧
  r.src2.h0.val < 2 ^ 16 ∧ r.src2.h1.val < 2 ^ 16 ∧
  r.res.x0.val < 2 ^ 16 ∧ r.res.x1.val < 2 ^ 16 ∧
  r.res.x2.val < 2 ^ 16 ∧ r.res.x3.val < 2 ^ 16 ∧
  (r.mu ≠ 0 → r.signed.val = r.aluFlags.val / 32 % 2) ∧
  (r.src1.read = 0 → r.src1.h0 = 0 ∧ r.src1.h1 = 0 ∧ r.src1.w1 = 0) ∧
  (r.src2.read = 0 → r.src2.h0 = 0 ∧ r.src2.h1 = 0 ∧ r.src2.w1 = 0) ∧
  (r.src2.read ≠ 0 → r.imm.lo = 0 ∧ r.imm.hi = 0) ∧
  (r.signed = 0 → r.src1.sgn = 0 ∧ r.src2.sgn = 0) ∧
  (r.signed ≠ 0 → r.src1.sgn.val = r.src1.h1.val / 2 ^ 15 ∧
    r.src2.sgn.val = r.src2.h1.val / 2 ^ 15) ∧
  (r.mu ≠ 0 → r.resSign.val = r.res.x1.val / 2 ^ 15) ∧
  r.arg1.lo = r.src1.h0 + 65536 * r.src1.h1 ∧ r.arg1.hi = (hiFill : F p) * r.src1.sgn ∧
  r.arg2.lo = r.src2.h0 + 65536 * r.src2.h1 + r.imm.lo ∧
  r.arg2.hi = (hiFill : F p) * r.src2.sgn + r.imm.hi ∧
  r.rvd.lo = r.res.x0 + 65536 * r.res.x1 ∧ r.rvd.hi = (hiFill : F p) * r.resSign ∧
  r.arg1.lo.val < 2 ^ 32 ∧ r.arg1.hi.val < 2 ^ 32 ∧
  r.arg2.lo.val < 2 ^ 32 ∧ r.arg2.hi.val < 2 ^ 32 ∧
  (r.add ≠ 0 → resVal r = (dword r.arg1.lo r.arg1.hi + dword r.arg2.lo r.arg2.hi) % 2 ^ 64) ∧
  (r.sub ≠ 0 → (dword r.arg2.lo r.arg2.hi + resVal r) % 2 ^ 64 = dword r.arg1.lo r.arg1.hi) ∧
  (r.alu ≠ 0 → Alu.Guarantees (aluMsg r))

def circuit (prog : DECODE.Program) : GeneralFormalCircuit (F p) Row unit where
  name := "CPU32"
  main := main prog
  Spec r _ _ := RowSpec prog r
  ProverAssumptions r _ _ := Honest prog r
  channelsWithRequirements := [DecodeC prog, IsHalfC, Memw.readChannelC, Memw.writeChannelC,
    Alu.channelC, ByteAluC, Msb16C, Cpu32.channelC]

  requirementsChannelsLawful input_var i₀ := by
    simp only [circuit_norm, main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign, isByte,
      DecodeC, IsHalfC, Msb16C, ByteAluC, Memw.readChannelC, Memw.writeChannelC, Alu.channelC,
      Cpu32.channelC, DECODE.channel, Bitwise.IsHalf, Bitwise.Msb16, Bitwise.ByteAlu,
      Bitwise.AreBytes, Memw.readChannel, Memw.writeChannel, Alu.channel, Cpu32.channel,
      regRead, regWrite, resWL, rv1Lo, rv2Lo, packedDecode]
    constructor
    · intro channel h; tauto
    · intro env h
      have hmb : IsBool (ProvableStruct.eval env input_var).mu :=
        mul_one_sub_eq_zero_iff.mp h.2.2.2.2.2.2.1
      exact Or.inr hmb

  soundness := by
    circuit_proof_start [main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign, isByte,
      RowSpec, regRead, regWrite, resWL, rv1Lo, rv2Lo, packedDecode, packedVal, aluMsg,
      lo1, lo2, resLo, resVal, dword, DECODE.channel, Alu.channel, Cpu32.channel,
      Memw.readChannel, Memw.writeChannel, Memw.Guarantees,
      Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.byteAluTable, Bitwise.areBytesTable]
    obtain ⟨hr1, hr2, hwr, halu, hadd, hsub, hmu, hca0, hca1, hcs0, hcs1,
      hu10, hu11, hu1w, hu20, hu21, hu2w, he1l, he1h, he2l, he2h, hel, heh,
      hm1, hz1, hm2, hz2, hi0, hi1, hp1, hp2, hpw, hps, hpr, hpa,
      hdec, hb1, hb2, hb3, hb4, hb5, hh0, hh1, hh2, hh3, hh4, hh5, hh6, hh7,
      haluG, hbalu, hmres⟩ := h_holds
    have hr1b := mul_one_sub_eq_zero_iff.mp hr1
    have hr2b := mul_one_sub_eq_zero_iff.mp hr2
    have hwrb := mul_one_sub_eq_zero_iff.mp hwr
    have halub := mul_one_sub_eq_zero_iff.mp halu
    have haddb := mul_one_sub_eq_zero_iff.mp hadd
    have hsubb := mul_one_sub_eq_zero_iff.mp hsub
    -- the guarded zeros: an unread source is zero, and a read `rs2` leaves no immediate
    have U1 : input_src1_read = 0 →
        input_src1_h0 = 0 ∧ input_src1_h1 = 0 ∧ input_src1_w1 = 0 := fun h =>
      ⟨by simpa [h] using hu10, by simpa [h] using hu11, by simpa [h] using hu1w⟩
    have U2 : input_src2_read = 0 →
        input_src2_h0 = 0 ∧ input_src2_h1 = 0 ∧ input_src2_w1 = 0 := fun h =>
      ⟨by simpa [h] using hu20, by simpa [h] using hu21, by simpa [h] using hu2w⟩
    have I2 : input_src2_read ≠ 0 → input_imm_lo = 0 ∧ input_imm_hi = 0 := fun h => by
      have hr := (or_iff_right h).mp hr2b
      exact ⟨by simpa [hr] using hi0, by simpa [hr] using hi1⟩
    rcases mul_one_sub_eq_zero_iff.mp hmu with hm0 | hm1'
    · -- a padding row: every flag the padding constraints name is zero, and the spec is vacuous
      subst hm0
      have hs0 : input_signed = 0 := by simpa using hps
      have h10 : input_src1_read = 0 := by simpa using hp1
      have h20 : input_src2_read = 0 := by simpa using hp2
      have hw0 : input_writeRegister = 0 := by simpa using hpw
      have ha0 : input_alu = 0 := by simpa using hpa
      have hrs0 : input_resSign = 0 := by simpa using hpr
      refine ⟨⟨hr1b, hr2b, hwrb, halub, haddb, hsubb, Or.inl rfl, U1, U2, I2,
        fun _ => ⟨h10, h20, hw0, ha0, hs0, hrs0⟩, fun h => (h rfl).elim⟩, ?_⟩
      simp [hs0, h10, h20, hw0, ha0]
    subst hm1'
    have c1 : CountUpTo muMax (1 : F p) := countUpTo_one
    -- signed: bit 5 of the flags, out of the one BYTE_ALU answer
    obtain ⟨-, hfl, hand⟩ := hbalu c1
    have hsig : input_signed.val = input_aluFlags.val / 32 % 2 ∧
        (input_signed = 0 ∨ input_signed = 1) := by
      rcases hand with h | ⟨hc, -⟩ | ⟨hc, -⟩
      · exact signed_of_and hfl h
      · exact (opsel_ne (by norm_num [opselAND]) (by norm_num [opselOR])
          (by norm_num [opselAND, opselOR]) hc).elim
      · exact (opsel_ne (by norm_num [opselAND]) (by norm_num [opselXOR])
          (by norm_num [opselAND, opselXOR]) hc).elim
    obtain ⟨hsv, hsb⟩ := hsig
    have hslt : input_signed.val < 2 := IsBool.val_lt_two hsb
    -- the halves
    have b10 := hh0 c1
    have b11 := hh1 c1
    have b20 := hh2 c1
    have b21 := hh3 c1
    have bx0 := hh4 c1
    have bx1 := hh5 c1
    have bx2 := hh6 c1
    have bx3 := hh7 c1
    -- the sign bits: the top bit of the half when signed, zero otherwise
    have sg_of : ∀ {h1 sg : F p}, h1.val < 2 ^ 16 →
        (CountUpTo muMax input_signed → h1.val < 2 ^ 16 ∧ sg.val = h1.val / 2 ^ 15) →
        (1 - input_signed) * sg = 0 →
        sg.val = (if input_signed.val = 1 then h1.val / 2 ^ 15 else 0) ∧ (sg = 0 ∨ sg = 1) := by
      intro h1 sg hb hm hz
      rcases hsb with hs | hs
      · subst hs
        have : sg = 0 := by simpa using hz
        subst this
        simp
      · subst hs
        have hv := (hm c1).2
        rw [val_one_eq, ite_eq_left_iff.mpr (fun h => (h rfl).elim)]
        exact ⟨hv, bit_of_val (by omega)⟩
    obtain ⟨hsg1, hsg1b⟩ := sg_of b11 hm1 hz1
    obtain ⟨hsg2, hsg2b⟩ := sg_of b21 hm2 hz2
    obtain ⟨-, hrs⟩ := hmres c1
    have hrsb : input_resSign = 0 ∨ input_resSign = 1 := bit_of_val (by omega)
    -- the operands and the written value, on naturals
    have va1l : input_arg1_lo.val = input_src1_h0.val + 2 ^ 16 * input_src1_h1.val := by
      rw [sub_eq_zero.mp he1l]; exact word_val b10 b11
    have va1h : input_arg1_hi.val = hiFill * input_src1_sgn.val := by
      rw [sub_eq_zero.mp he1h]; exact fill_val hsg1b
    have vrl : input_rvd_lo.val = input_res_x0.val + 2 ^ 16 * input_res_x1.val := by
      rw [sub_eq_zero.mp hel]; exact word_val bx0 bx1
    have vrh : input_rvd_hi.val = hiFill * input_resSign.val := by
      rw [sub_eq_zero.mp heh]; exact fill_val hrsb
    have vxl : (input_res_x0 + 65536 * input_res_x1).val
        = input_res_x0.val + 2 ^ 16 * input_res_x1.val := word_val bx0 bx1
    have vxh : (input_res_x2 + 65536 * input_res_x3).val
        = input_res_x2.val + 2 ^ 16 * input_res_x3.val := word_val bx2 bx3
    -- the decode entry, and with it the immediate's bounds
    have hd := hdec c1
    obtain ⟨-, -, bil, bih, -⟩ := DECODE.bounds_of_guarantees hd
    -- arg2: the immediate when rs2 is not read, the extended rv2 when it is
    have va2 : (input_src2_read = 0 →
          input_arg2_lo.val = input_imm_lo.val ∧ input_arg2_hi.val = input_imm_hi.val) ∧
        (input_src2_read ≠ 0 →
          input_arg2_lo.val = input_src2_h0.val + 2 ^ 16 * input_src2_h1.val ∧
          input_arg2_hi.val = hiFill * input_src2_sgn.val) := by
      refine ⟨fun h0 => ?_, fun h0 => ?_⟩
      · subst h0
        have z0 : input_src2_h0 = 0 := by simpa using hu20
        have z1 : input_src2_h1 = 0 := by simpa using hu21
        have zs : input_src2_sgn = 0 := by
          rcases hsg2b with h | h
          · exact h
          · have hz : input_src2_sgn.val = 0 := by rw [hsg2, z1]; split_ifs <;> simp
            exact (ZMod.val_eq_zero _).mp hz
        rw [z0, z1] at he2l
        rw [zs] at he2h
        constructor
        · rw [show input_arg2_lo = input_imm_lo by linear_combination he2l]
        · rw [show input_arg2_hi = input_imm_hi by linear_combination he2h]
      · have hr := (or_iff_right h0).mp hr2b
        subst hr
        have zl : input_imm_lo = 0 := by simpa using hi0
        have zh : input_imm_hi = 0 := by simpa using hi1
        rw [zl] at he2l
        rw [zh] at he2h
        constructor
        · rw [show input_arg2_lo = input_src2_h0 + 65536 * input_src2_h1 by
            linear_combination he2l]
          exact word_val b20 b21
        · rw [show input_arg2_hi = (hiFill : F p) * input_src2_sgn by linear_combination he2h]
          exact fill_val hsg2b
    have hfill : hiFill < 2 ^ 32 := by simp only [hiFill]; norm_num
    have sgv : ∀ {s : F p}, (s = 0 ∨ s = 1) → s.val < 2 := fun h => IsBool.val_lt_two h
    have a2lb : input_arg2_lo.val < 2 ^ 32 := by
      by_cases h0 : input_src2_read = 0
      · rw [(va2.1 h0).1]; exact bil
      · rw [(va2.2 h0).1]; omega
    have a2hb : input_arg2_hi.val < 2 ^ 32 := by
      by_cases h0 : input_src2_read = 0
      · rw [(va2.1 h0).2]; exact bih
      · rw [(va2.2 h0).2]; have := sgv hsg2b; interval_cases input_src2_sgn.val <;> omega
    have a1hb : input_arg1_hi.val < 2 ^ 32 := by
      rw [va1h]; have := sgv hsg1b; interval_cases input_src1_sgn.val <;> omega
    have a1lb : input_arg1_lo.val < 2 ^ 32 := by rw [va1l]; omega
    refine ⟨⟨hr1b, hr2b, hwrb, halub, haddb, hsubb, Or.inr rfl, U1, U2, I2,
      fun h => absurd h one_ne_zero, fun _ => ⟨hd, (hb1 rfl).1, hfl, (hb3 rfl).1,
      (hb4 rfl).1, (hb5 rfl).1, b10, b11, b20, b21, bx0, bx1, bx2, bx3, hsv,
      a1lb, a1hb, a2lb, a2hb, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩, ?_⟩
    · -- arg1
      rw [va1l, va1h]
      exact ext_of_sign b10 b11 hsg1
    · intro h0; rw [(va2.1 h0).1, (va2.1 h0).2]
    · intro h0; rw [(va2.2 h0).1, (va2.2 h0).2]
      exact ext_of_sign b20 b21 hsg2
    · -- rvd: always sign-extended
      rw [vrl, vrh]
      exact ext_of_sign bx0 bx1 (by simp [hrs])
    · -- the ADD path
      intro h0
      have ha := (or_iff_right h0).mp haddb
      subst ha
      have k0 : IsBool ((input_arg1_lo + input_arg2_lo
          - (input_res_x0 + 65536 * input_res_x1)) * inv32) :=
        mul_one_sub_eq_zero_iff.mp (by linear_combination hca0)
      have k1 : IsBool ((input_arg1_hi + input_arg2_hi
          + (input_arg1_lo + input_arg2_lo - (input_res_x0 + 65536 * input_res_x1)) * inv32
          - (input_res_x2 + 65536 * input_res_x3)) * inv32) :=
        mul_one_sub_eq_zero_iff.mp (by linear_combination hca1)
      obtain ⟨e0, e1⟩ := Add.carries_lift (l0 := input_arg1_lo) (l1 := input_arg1_hi)
        (r0 := input_arg2_lo) (r1 := input_arg2_hi)
        (s0 := input_res_x0 + 65536 * input_res_x1) (s1 := input_res_x2 + 65536 * input_res_x3)
        (by omega) a1hb a2lb a2hb (by rw [vxl]; omega) (by rw [vxh]; omega) rfl rfl k0 k1
      rw [vxl] at e0
      rw [vxh] at e1
      have := IsBool.val_lt_two k0
      have := IsBool.val_lt_two k1
      omega
    · -- the SUB path: `arg2 + res = arg1`
      intro h0
      have hs := (or_iff_right h0).mp hsubb
      subst hs
      have k0 : IsBool ((input_arg2_lo + (input_res_x0 + 65536 * input_res_x1)
          - input_arg1_lo) * inv32) :=
        mul_one_sub_eq_zero_iff.mp (by linear_combination hcs0)
      have k1 : IsBool ((input_arg2_hi + (input_res_x2 + 65536 * input_res_x3)
          + (input_arg2_lo + (input_res_x0 + 65536 * input_res_x1) - input_arg1_lo) * inv32
          - input_arg1_hi) * inv32) :=
        mul_one_sub_eq_zero_iff.mp (by linear_combination hcs1)
      obtain ⟨e0, e1⟩ := Add.carries_lift (l0 := input_arg2_lo) (l1 := input_arg2_hi)
        (r0 := input_res_x0 + 65536 * input_res_x1) (r1 := input_res_x2 + 65536 * input_res_x3)
        (s0 := input_arg1_lo) (s1 := input_arg1_hi)
        a2lb a2hb (by rw [vxl]; omega) (by rw [vxh]; omega) (by omega) a1hb rfl rfl k0 k1
      rw [vxl] at e0
      rw [vxh] at e1
      have := IsBool.val_lt_two k0
      have := IsBool.val_lt_two k1
      omega
    · -- the ALU path
      intro h0
      have ha := (or_iff_right h0).mp halub
      subst ha
      exact haluG c1
    · -- the requirements: every counted pull carries a bit
      have cnt : ∀ {x : F p}, IsBool x → x = 0 ∨ CountUpTo muMax x := eq_zero_or_countUpTo
      exact ⟨cnt hsb, cnt hsb, .inr c1, .inr rfl, .inr rfl, .inr rfl, .inr rfl, .inr rfl,
        .inr c1, .inr c1, .inr c1, .inr c1, .inr c1, .inr c1, .inr c1, .inr c1,
        cnt hr1b, cnt hr2b, cnt hwrb, cnt halub, .inr c1⟩

  completeness := by
    circuit_proof_start [main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign, isByte,
      Honest, regRead, regWrite, resWL, rv1Lo, rv2Lo, packedDecode, packedVal, aluMsg,
      lo1, lo2, resLo, resVal, dword, DECODE.channel, Alu.channel, Cpu32.channel,
      Memw.readChannel, Memw.writeChannel, Memw.Guarantees,
      Bitwise.isHalfTable, Bitwise.msb16Table, Bitwise.byteAluTable, Bitwise.areBytesTable]
    obtain ⟨hr1b, hr2b, hwrb, halub, haddb, hsubb, hmub, hsb, hpad, hdec, bhl, bfl, brs1, brs2,
      brd, b10, b11, b20, b21, bx0, bx1, bx2, bx3, hsv, hu1, hu2, himm, hs0, hs1, hrs,
      ea1l, ea1h, ea2l, ea2h, erl, erh, a1lb, a1hb, a2lb, a2hb, hadd, hsub, halu⟩ :=
      h_assumptions
    have nz : ∀ {x : F p}, CountUpTo muMax x → x ≠ 0 :=
      fun hc h => not_countUpTo_zero (h ▸ hc)
    have vxl : (input_res_x0 + 65536 * input_res_x1).val
        = input_res_x0.val + 2 ^ 16 * input_res_x1.val := word_val bx0 bx1
    have vxh : (input_res_x2 + 65536 * input_res_x3).val
        = input_res_x2.val + 2 ^ 16 * input_res_x3.val := word_val bx2 bx3
    -- the two fast paths
    have CA := addIf_complete (s0 := input_res_x0 + 65536 * input_res_x1)
      (s1 := input_res_x2 + 65536 * input_res_x3) haddb a1lb a1hb a2lb a2hb
      (by rw [vxl]; omega) (by rw [vxh]; omega)
      (fun h => by have := hadd h; simp only [dword, vxl, vxh]; omega)
    have CS := addIf_complete (r0 := input_res_x0 + 65536 * input_res_x1)
      (r1 := input_res_x2 + 65536 * input_res_x3) hsubb a2lb a2hb
      (by rw [vxl]; omega) (by rw [vxh]; omega) a1lb a1hb
      (fun h => by have := hsub h; simp only [dword, vxl, vxh]; omega)
    -- the guarded zeros
    have U1 : (1 - input_src1_read) * input_src1_h0 = 0 ∧
        (1 - input_src1_read) * input_src1_h1 = 0 ∧
        (1 - input_src1_read) * input_src1_w1 = 0 := by
      rcases hr1b with h | h
      · obtain ⟨a, b, c⟩ := hu1 h; simp [a, b, c]
      · simp [h]
    have U2 : (1 - input_src2_read) * input_src2_h0 = 0 ∧
        (1 - input_src2_read) * input_src2_h1 = 0 ∧
        (1 - input_src2_read) * input_src2_w1 = 0 := by
      rcases hr2b with h | h
      · obtain ⟨a, b, c⟩ := hu2 h; simp [a, b, c]
      · simp [h]
    have Z : (1 - input_signed) * input_src1_sgn = 0 ∧
        (1 - input_signed) * input_src2_sgn = 0 := by
      rcases hsb with h | h
      · obtain ⟨a, b⟩ := hs0 h; simp [a, b]
      · simp [h]
    have I : input_src2_read * input_imm_lo = 0 ∧ input_src2_read * input_imm_hi = 0 := by
      rcases hr2b with h | h
      · simp [h]
      · obtain ⟨a, b⟩ := himm (by rw [h]; exact one_ne_zero); simp [a, b]
    have P : (1 - input_mu) * input_src1_read = 0 ∧ (1 - input_mu) * input_src2_read = 0 ∧
        (1 - input_mu) * input_writeRegister = 0 ∧ (1 - input_mu) * input_signed = 0 ∧
        (1 - input_mu) * input_resSign = 0 ∧ (1 - input_mu) * input_alu = 0 := by
      rcases hmub with h | h
      · obtain ⟨a, b, c, d, e, f⟩ := hpad h; simp [a, b, c, d, e, f]
      · simp [h]
    -- BYTE_ALU[AND, 32, alu_flags] = 32·signed
    have h32 : (32 : F p).val = 32 := val_ofNat 32 (by norm_num)
    have BA : ∀ hc : CountUpTo muMax input_mu,
        (32 * input_signed).val = (32 : F p).val &&& input_aluFlags.val := by
      intro hc
      rw [h32, and32 bfl, ← hsv (nz hc)]
      rcases hsb with h | h
      · rw [h]; simp
      · rw [h, mul_one, h32, val_one_eq]
    refine ⟨mul_one_sub_eq_zero_iff.mpr hr1b, mul_one_sub_eq_zero_iff.mpr hr2b,
      mul_one_sub_eq_zero_iff.mpr hwrb, mul_one_sub_eq_zero_iff.mpr halub,
      mul_one_sub_eq_zero_iff.mpr haddb, mul_one_sub_eq_zero_iff.mpr hsubb,
      mul_one_sub_eq_zero_iff.mpr hmub, CA.1, CA.2, CS.1, CS.2,
      U1.1, U1.2.1, U1.2.2, U2.1, U2.2.1, U2.2.2,
      by rw [ea1l]; ring, by rw [ea1h]; ring, by rw [ea2l]; ring, by rw [ea2h]; ring,
      by rw [erl]; ring, by rw [erh]; ring,
      fun hc => ⟨b11, (hs1 (nz hc)).1⟩, Z.1, fun hc => ⟨b21, (hs1 (nz hc)).2⟩, Z.2,
      I.1, I.2, P.1, P.2.1, P.2.2.1, P.2.2.2.1, P.2.2.2.2.1, P.2.2.2.2.2,
      fun hc => ?_, fun _ => ⟨bhl, by simp⟩, fun _ => ⟨bfl, by simp⟩,
      fun _ => ⟨brs1, by simp⟩,
      fun _ => ⟨brs2, by simp⟩, fun _ => ⟨brd, by simp⟩,
      fun _ => b10, fun _ => b11, fun _ => b20, fun _ => b21,
      fun _ => bx0, fun _ => bx1, fun _ => bx2, fun _ => bx3,
      fun hc => halu (nz hc), fun hc => ⟨by rw [h32]; norm_num, bfl, Or.inl (BA hc)⟩,
      fun hc => ⟨bx1, hrs (nz hc)⟩⟩
    -- the decode entry: the row's packed fields are the entry's
    exact hdec (nz hc)

end LambdaVM.CPU32
