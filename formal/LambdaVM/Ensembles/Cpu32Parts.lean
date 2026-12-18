module

public import LambdaVM.Tables.Cpu32
public import LambdaVM.Ensembles.LtStaged

@[expose] public section

set_option linter.unusedTactic false
set_option linter.unusedSimpArgs false

/-!
# CPU32 as a component

What CPU32 contributes to the machine ensemble (`Ensembles/Machine.lean`). `CPU32`'s bus has
no guarantee, so a row owes only that its multiplicities are bits, and it has that from its
constraints. One exception: the two source signs are looked up at `signed`, which is a bit
only once `BYTE_ALU` has answered for the flags.
-/

namespace LambdaVM.Ensembles.Cpu32Parts

open Air.Flat

def cpu32Component (prog : DECODE.Program) : Component (F p) where
  circuit := CPU32.circuit prog
  generation := LtStaged.demandOn Cpu32.channel _

open LambdaVM.Bitwise (ByteAlu)

/-- `signed` is a bit: zero on a padding row, and bit 5 of the flags `BYTE_ALU` answered for
on an active one. No `IS_BIT` says so. -/
theorem signed_isBool {prog : DECODE.Program} {env : Environment (F p)}
    {input : Var CPU32.Row (F p)} {offset : ℕ}
    (hc : ((CPU32.main prog input).operations offset).ConstraintsHold env)
    (g : ((CPU32.main prog input).operations offset).ChannelGuarantees
      (ByteAlu.counted muMax) env) :
    IsBool (input.signed.eval env) := by
  have hi := g (Channel.pulledUpTo muMax ByteAlu input.mu
      ⟨((opselAND : F p) : Expression (F p)), 32, input.aluFlags, 32 * input.signed⟩)
    (by simp [circuit_norm, CPU32.main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign,
      isByte, ByteAlu, StaticLookupChannel.toChannel]) rfl
  simp only [circuit_norm, CPU32.main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign,
    isByte] at hc
  have hmu := hc (input.mu * (1 - input.mu)) (by simp)
  have hpad := hc ((1 - input.mu) * input.signed) (by simp)
  simp only [circuit_norm] at hmu hpad
  simp only [circuit_norm, ByteAlu, Bitwise.byteAluTable] at hi
  simp only [circuit_norm]
  rcases mul_one_sub_eq_zero_iff.mp hmu with h0 | h1
  · rw [h0] at hpad
    exact .inl (by simpa using hpad)
  · rw [h1] at hi
    obtain ⟨-, hfl, hand⟩ := hi countUpTo_one
    rcases hand with h | ⟨hc, -⟩ | ⟨hc, -⟩
    · exact (CPU32.signed_of_and hfl h).2
    · exact (CPU32.opsel_ne (by norm_num [opselAND]) (by norm_num [opselOR])
        (by norm_num [opselAND, opselOR]) hc).elim
    · exact (CPU32.opsel_ne (by norm_num [opselAND]) (by norm_num [opselXOR])
        (by norm_num [opselAND, opselXOR]) hc).elim

/-- What a row owes on every bus, from its constraints. The `MSB16` pulls of the two source
signs go out at `signed`, so they also need it to be a bit. -/
theorem requirements {prog : DECODE.Program} {env : Environment (F p)}
    {input : Var CPU32.Row (F p)} {offset : ℕ}
    (hc : ((CPU32.main prog input).operations offset).ConstraintsHold env)
    {i : AbstractInteraction (F p)}
    (hi : i ∈ ((CPU32.main prog input).operations offset).interactions)
    (hs : i.channel = Bitwise.Msb16.counted muMax → IsBool (input.signed.eval env)) :
    i.Requirements env := by
  simp only [circuit_norm, CPU32.main, isBit, addIf, isBitIf, Add.carry0, Add.carry1, sign,
    isByte] at hc hi
  have b1 := hc (input.src1.read * (1 - input.src1.read)) (by simp)
  have b2 := hc (input.src2.read * (1 - input.src2.read)) (by simp)
  have bw := hc (input.writeRegister * (1 - input.writeRegister)) (by simp)
  have ba := hc (input.alu * (1 - input.alu)) (by simp)
  have bm := hc (input.mu * (1 - input.mu)) (by simp)
  simp only [circuit_norm] at b1 b2 bw ba bm
  clear hc
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  iterate 2
    have hb := hs rfl
    simp only [circuit_norm] at hb ⊢
    exact eq_zero_or_countUpTo hb
  all_goals simp only [circuit_norm]
  · exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp bm)
  iterate 5 exact mul_one_sub_eq_zero_iff.mp bm
  iterate 8 exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp bm)
  · exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp b1)
  · exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp b2)
  · exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp bw)
  · exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp ba)
  iterate 2 exact eq_zero_or_countUpTo (mul_one_sub_eq_zero_iff.mp bm)
  exact fun _ => trivial

end LambdaVM.Ensembles.Cpu32Parts
