module

public import LambdaVM.Tables.Cpu

@[expose] public section

/-!
# What an ensemble reads off a CPU row

`CPU.soundness` takes every guarantee the row pulls and gives every requirement it owes. An
ensemble cannot use it that way: `REG` is finished one timestamp at a time, so when a row has
to show that the token it produces holds two words, the tokens it consumes later are not yet
vouched for, and neither is `BRANCH`. The lemmas here are the row's requirements taken one at
a time, each from the constraints and only the guarantees it needs.
-/

namespace LambdaVM.CPU
open Bitwise

variable {prog : DECODE.Program} {tsBase : F p} {env : Environment (F p)}
  {input : Var Row (F p)} {offset : ℕ}

/-- The row's timestamp, a preprocessed column, is away from both ends of the field, so the
step of a register slot does not wrap. -/
def TimestampInRange (tsBase : F p) (r : Row (F p)) : Prop :=
  2^16 < (r.f.timestamp + tsBase).val ∧ (r.f.timestamp + tsBase).val < 2^61

/-- **What the row owes `REG` at timestamp `k`**, given the guarantee of the tokens it
consumes below `k`. A read hands on the value it consumed, one slot earlier. A write is
checked halves or `MEMORY`'s answer. The `pc` token owes nothing. -/
theorem reg_requirements (hprog : Shape prog) {k : ℕ}
    (htime : TimestampInRange tsBase (eval env input))
    (hc : ((main prog tsBase input).operations offset).ConstraintsHold env)
    (gd : ((main prog tsBase input).operations offset).ChannelGuarantees
      ((DECODE.channel prog).counted muMax) env)
    (gb : ((main prog tsBase input).operations offset).ChannelGuarantees AreBytes.toRaw env)
    (gh : ((main prog tsBase input).operations offset).ChannelGuarantees IsHalfC env)
    (gm : ((main prog tsBase input).operations offset).ChannelGuarantees MemoryOp.channelC env)
    (greg : ∀ j ∈ ((main prog tsBase input).operations offset).interactionsWith Reg.channelC,
      Reg.tsOf (j.eval env).msg < k → j.Guarantees env) :
    ∀ i ∈ ((main prog tsBase input).operations offset).interactionsWith Reg.channelC,
      Reg.tsOf (i.eval env).msg = k → i.Requirements env := by
  obtain ⟨⟨v_timestamp, v_pc0, v_pc1, v_rs1, v_rs2, v_rd, v_readRegister1, v_readRegister2, v_writeRegister, v_imm0, v_imm1, v_halfLen, v_wordInstr, v_alu, v_aluFlags, v_add, v_sub, v_memory, v_memFlags, v_branch, v_ecall⟩,
    ⟨w_nextPc0, w_nextPc1, w_rvd0, w_rvd1, w_pcDoubleRead, w_rv1_0, w_rv1_1, w_rv2_0, w_rv2_1, w_arg2_0, w_arg2_1, w_res0, w_res1, w_res2, w_res3, w_branchCond⟩,
    ⟨u_prevTs1, u_prevTs2, u_prevTsD, u_oldRd0, u_oldRd1⟩⟩ := input
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
    resLo, resHi, packed, slot, forall_eq_or_imp, forall_eq] at hc
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
    resLo, resHi, packed, slot, forall_eq_or_imp, forall_eq, IsHalfC, IsHalf, AreBytes,
    StaticLookupChannel.toChannel, Alu.channel, Branch.channel, Reg.channel, Cpu32.channel,
    MemoryOp.channel, MemoryOp.channelC, Ecall.channel, DECODE.channel] at gd gb gh gm
  obtain ⟨g_dec, -⟩ := gd
  obtain ⟨-, -, -, -, b1, b2, b3, -⟩ := gb
  obtain ⟨-, -, -, -, -, -, -, g_r0, g_r1, g_r2, g_r3, -, g_s1, -, g_s2, -⟩ := gh
  obtain ⟨-, -, g_mem, -⟩ := gm
  obtain ⟨c_rr1, c_rr2, c_wr, c_w, c_alu, c_add, c_sub, c_mem, c_br, c_ec, -, -, -, -, -, -,
    c_wb, -, -, -, -, -, -, -, -, -, -, c_rvd0, c_rvd1, -, -, -, -, -, c_mb, -, -, c_mf, c_l0,
    c_l1, -⟩ := hc
  simp only [DECODE.table, isHalfTable, areBytesTable, MemoryOp.Guarantees]
    at g_dec b1 b2 b3 g_r0 g_r1 g_r2 g_r3 g_s1 g_s2 g_mem
  simp only [TimestampInRange, circuit_norm, explicit_provable_type] at htime
  -- the row's `REG` interactions, every other bus filtered out by name
  have n1 : (DECODE.channel prog).counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, DECODE.channel, DECODE.table, Reg.channel,
      StaticLookupChannel.toChannel])
  have n2 : Alu.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Alu.channel, Reg.channel])
  have n3 : Cpu32.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Cpu32.channel, Reg.channel])
  have n4 : MemoryOp.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, MemoryOp.channel, Reg.channel])
  have n5 : Branch.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Branch.channel, Reg.channel])
  have n6 : Bitwise.IsHalf.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Bitwise.IsHalf, Bitwise.isHalfTable, Reg.channel,
      StaticLookupChannel.toChannel])
  have n7 : Ecall.channel.counted muMax ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Ecall.channel, Reg.channel])
  have n8 : (Bitwise.AreBytes : Channel (F p) _).toRaw ≠ (Reg.channelC : RawChannel (F p)) :=
    ne_of_name (by simp [Channel.counted, Channel.toRaw, Bitwise.AreBytes,
      Bitwise.areBytesTable, Reg.channel, StaticLookupChannel.toChannel])
  simp only [DECODE.channel, Bitwise.IsHalf, Bitwise.AreBytes,
    StaticLookupChannel.toChannel] at n1 n6 n8
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf] at greg ⊢
  simp only [n1, n2, n3, n4, n5, n6, n7, n8, Reg.channelC, ↓reduceIte, slot] at greg ⊢
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq,
    Reg.tsOf_pulled, Reg.tsOf_emitted] at greg ⊢
  simp only [circuit_norm, Reg.channel, Reg.Guarantees, Reg.pcReg] at greg ⊢
  clear n1 n2 n3 n4 n5 n6 n7 n8
  generalize Expression.eval env v_timestamp = input_f_timestamp at *
  generalize Expression.eval env v_pc0 = input_f_pc0 at *
  generalize Expression.eval env v_pc1 = input_f_pc1 at *
  generalize Expression.eval env v_rs1 = input_f_rs1 at *
  generalize Expression.eval env v_rs2 = input_f_rs2 at *
  generalize Expression.eval env v_rd = input_f_rd at *
  generalize Expression.eval env v_readRegister1 = input_f_readRegister1 at *
  generalize Expression.eval env v_readRegister2 = input_f_readRegister2 at *
  generalize Expression.eval env v_writeRegister = input_f_writeRegister at *
  generalize Expression.eval env v_imm0 = input_f_imm0 at *
  generalize Expression.eval env v_imm1 = input_f_imm1 at *
  generalize Expression.eval env v_halfLen = input_f_halfLen at *
  generalize Expression.eval env v_wordInstr = input_f_wordInstr at *
  generalize Expression.eval env v_alu = input_f_alu at *
  generalize Expression.eval env v_aluFlags = input_f_aluFlags at *
  generalize Expression.eval env v_add = input_f_add at *
  generalize Expression.eval env v_sub = input_f_sub at *
  generalize Expression.eval env v_memory = input_f_memory at *
  generalize Expression.eval env v_memFlags = input_f_memFlags at *
  generalize Expression.eval env v_branch = input_f_branch at *
  generalize Expression.eval env v_ecall = input_f_ecall at *
  generalize Expression.eval env w_nextPc0 = input_x_nextPc0 at *
  generalize Expression.eval env w_nextPc1 = input_x_nextPc1 at *
  generalize Expression.eval env w_rvd0 = input_x_rvd0 at *
  generalize Expression.eval env w_rvd1 = input_x_rvd1 at *
  generalize Expression.eval env w_pcDoubleRead = input_x_pcDoubleRead at *
  generalize Expression.eval env w_rv1_0 = input_x_rv1_0 at *
  generalize Expression.eval env w_rv1_1 = input_x_rv1_1 at *
  generalize Expression.eval env w_rv2_0 = input_x_rv2_0 at *
  generalize Expression.eval env w_rv2_1 = input_x_rv2_1 at *
  generalize Expression.eval env w_arg2_0 = input_x_arg2_0 at *
  generalize Expression.eval env w_arg2_1 = input_x_arg2_1 at *
  generalize Expression.eval env w_res0 = input_x_res0 at *
  generalize Expression.eval env w_res1 = input_x_res1 at *
  generalize Expression.eval env w_res2 = input_x_res2 at *
  generalize Expression.eval env w_res3 = input_x_res3 at *
  generalize Expression.eval env w_branchCond = input_x_branchCond at *
  generalize Expression.eval env u_prevTs1 = input_t_prevTs1 at *
  generalize Expression.eval env u_prevTs2 = input_t_prevTs2 at *
  generalize Expression.eval env u_prevTsD = input_t_prevTsD at *
  generalize Expression.eval env u_oldRd0 = input_t_oldRd0 at *
  generalize Expression.eval env u_oldRd1 = input_t_oldRd1 at *
  obtain ⟨gp1, gp2, -⟩ := greg
  obtain ⟨hlo, hhi⟩ := htime
  have hrr1 := mul_one_sub_eq_zero_iff.mp c_rr1
  have hrr2 := mul_one_sub_eq_zero_iff.mp c_rr2
  have hwr := mul_one_sub_eq_zero_iff.mp c_wr
  have hw := mul_one_sub_eq_zero_iff.mp c_w
  have halu := mul_one_sub_eq_zero_iff.mp c_alu
  have hadd := mul_one_sub_eq_zero_iff.mp c_add
  have hsub := mul_one_sub_eq_zero_iff.mp c_sub
  have hmem := mul_one_sub_eq_zero_iff.mp c_mem
  have hbr := mul_one_sub_eq_zero_iff.mp c_br
  have hec := mul_one_sub_eq_zero_iff.mp c_ec
  have r0 := g_r0 countUpTo_one
  have r1 := g_r1 countUpTo_one
  have r2 := g_r2 countUpTo_one
  have r3 := g_r3 countUpTo_one
  have vlo : (input_x_res0 + 65536 * input_x_res1).val
      = input_x_res0.val + 65536 * input_x_res1.val := val_limb (by omega)
  have vhi : (input_x_res2 + 65536 * input_x_res3).val
      = input_x_res2.val + 65536 * input_x_res3.val := val_limb (by omega)
  -- a write is checked halves, or `MEMORY`'s answer; a conditional branch writes nothing
  have hrvdW : input_f_writeRegister = 1 →
      input_x_rvd0.val < 2^32 ∧ input_x_rvd1.val < 2^32 := by
    intro hwr1
    have hres : ∀ {x y : F p}, x = input_x_res0 + 65536 * input_x_res1 →
        y = input_x_res2 + 65536 * input_x_res3 → x.val < 2^32 ∧ y.val < 2^32 := by
      intro x y hx hy; rw [hx, hy, vlo, vhi]; omega
    rcases id hmem with hm | hm
    · rcases id hbr with hb | hb
      · rw [hm, hb] at c_rvd0 c_rvd1
        exact hres (by linear_combination c_rvd0) (by linear_combination c_rvd1)
      · rw [hm] at c_mf
        rcases (mul_one_sub_eq_zero_iff.mp (by linear_combination c_mf) :
          IsBool input_f_memFlags) with hj | hj
        · have hw0 : input_f_wordInstr = 0 := by rw [hb, mul_one] at c_wb; exact c_wb
          obtain ⟨e, he, -, -, -, -, ep⟩ := g_dec (by rw [hw0, sub_zero]; exact countUpTo_one)
          obtain ⟨wf, hv⟩ := packed_val hrr1 hrr2 hwr hw halu hadd hsub hmem hbr hec
            b1.1 b1.2 b2.1 b2.2 b3.1 b3.2
          have ef := fields_eq (DecodeCore.pack_inj wf (prog.wellFormed e he).fieldsWf
            (hv.symm.trans ep))
          have h0 := ((hprog.regs e he).2 (by rw [← ef]; simp [hb, val_one_eq])
            (by rw [← ef]; simp [hj])).1
          rw [← ef] at h0
          simp [hwr1, val_one_eq] at h0
        · rw [hb, hj] at c_l0 c_l1
          exact hres (by linear_combination c_l0) (by linear_combination c_l1)
    · exact g_mem (countUpTo_of_eq_one hm)
  -- the timestamp of slot 0 and of the slot before it, on naturals
  have hone : (input_f_timestamp + tsBase - (input_f_timestamp + tsBase - 1)).val = 1 := by
    rw [sub_sub_cancel]; exact val_one_eq
  have hS1 : (input_f_timestamp + tsBase - 1).val = (input_f_timestamp + tsBase).val - 1 :=
    Reg.val_of_step hone (by omega)
  have hS2 : (input_f_timestamp + (tsBase + 1)).val = (input_f_timestamp + tsBase).val + 1 := by
    have hp : (input_f_timestamp + tsBase).val + (1 : F p).val < p := by
      rw [val_one_eq]
      exact lt_of_lt_of_le (by omega : _ < 2^62) (by decide : 2^62 ≤ p)
    rw [show input_f_timestamp + (tsBase + 1) = input_f_timestamp + tsBase + 1 by ring,
      ZMod.val_add_of_lt hp, val_one_eq]
  refine ⟨fun _ => eq_zero_or_countUpTo hrr1, ?_, fun _ => eq_zero_or_countUpTo hrr2, ?_,
    fun _ => eq_zero_or_countUpTo hwr, fun _ h0 _ => hrvdW (hwr.resolve_left h0),
    fun _ => countUpTo_one⟩
  · -- slot 1 hands on what it consumed, at a timestamp below its own
    intro hk h0 hreg
    have h1 := countUpTo_of_eq_one (hrr1.resolve_left h0)
    have hs := g_s1 h1
    rw [show input_f_timestamp + (tsBase - 1) - input_t_prevTs1
      = input_f_timestamp + tsBase - 1 - input_t_prevTs1 by ring] at hs
    have := Reg.val_of_step (old := input_t_prevTs1) rfl (by rw [hS1]; omega)
    exact gp1 (by omega) h1 hreg
  · -- and so does slot 2
    intro hk h0 hreg
    have h1 := countUpTo_of_eq_one (hrr2.resolve_left h0)
    have hs := g_s2 h1
    have := Reg.val_of_step (old := input_t_prevTs2) rfl (le_of_lt (lt_trans hs hlo))
    exact gp2 (by omega) h1 hreg

/-- **What the row owes every bus but `REG` and `BRANCH`**: its pulls there go out once or
under a flag, and the flags are bits by the row's own constraints. -/
theorem flag_requirements
    (hc : ((main prog tsBase input).operations offset).ConstraintsHold env) :
    ∀ i ∈ ((main prog tsBase input).operations offset).interactions,
      i.channel ≠ Reg.channelC → i.channel ≠ Branch.channelC → i.Requirements env := by
  obtain ⟨⟨v_timestamp, v_pc0, v_pc1, v_rs1, v_rs2, v_rd, v_readRegister1, v_readRegister2, v_writeRegister, v_imm0, v_imm1, v_halfLen, v_wordInstr, v_alu, v_aluFlags, v_add, v_sub, v_memory, v_memFlags, v_branch, v_ecall⟩,
    ⟨w_nextPc0, w_nextPc1, w_rvd0, w_rvd1, w_pcDoubleRead, w_rv1_0, w_rv1_1, w_rv2_0, w_rv2_1, w_arg2_0, w_arg2_1, w_res0, w_res1, w_res2, w_res3, w_branchCond⟩,
    ⟨u_prevTs1, u_prevTs2, u_prevTsD, u_oldRd0, u_oldRd1⟩⟩ := input
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf, Add.carry0, Add.carry1,
    resLo, resHi, packed, slot, forall_eq_or_imp, forall_eq] at hc
  obtain ⟨c_rr1, c_rr2, c_wr, c_w, c_alu, -, -, c_mem, -, c_ec, -⟩ := hc
  have hrr1 := mul_one_sub_eq_zero_iff.mp c_rr1
  have hrr2 := mul_one_sub_eq_zero_iff.mp c_rr2
  have hwr := mul_one_sub_eq_zero_iff.mp c_wr
  have hw := mul_one_sub_eq_zero_iff.mp c_w
  have halu := mul_one_sub_eq_zero_iff.mp c_alu
  have hmem := mul_one_sub_eq_zero_iff.mp c_mem
  have hec := mul_one_sub_eq_zero_iff.mp c_ec
  have hnw : 1 - Expression.eval env v_wordInstr = 0 ∨
      CountUpTo muMax (1 - Expression.eval env v_wordInstr) := by
    rcases hw with h | h
    · exact .inr (by rw [h, sub_zero]; exact countUpTo_one)
    · exact .inl (by rw [h]; ring)
  intro i hi hr hb
  simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf] at hi
  repeat' rcases hi with rfl | hi
  all_goals first
    | exact absurd rfl hr
    | exact absurd rfl hb
    | (simp only [circuit_norm]; done)
    | (simp only [circuit_norm]
       first
         | exact hnw
         | exact eq_zero_or_countUpTo halu
         | exact eq_zero_or_countUpTo hw
         | exact eq_zero_or_countUpTo hmem
         | exact eq_zero_or_countUpTo hec
         | exact eq_zero_or_countUpTo hrr1
         | exact eq_zero_or_countUpTo hrr2
         | exact eq_zero_or_countUpTo hwr
         | exact countUpTo_one)

/-- Dismisses an interaction that is on another bus than the one `hch` says, by its name. -/
local macro "other_bus" hch:ident : tactic =>
  `(tactic| (
    have hname := congrArg RawChannel.name $hch
    set_option linter.unusedSimpArgs false in
    simp [circuit_norm, Channel.counted, Channel.toRaw, Alu.channel, Branch.channel,
      Reg.channel, Cpu32.channel, MemoryOp.channel, Ecall.channel, DECODE.channel,
      DECODE.table, Bitwise.IsHalf, Bitwise.isHalfTable, Bitwise.AreBytes,
      Bitwise.areBytesTable, StaticLookupChannel.toChannel] at hname))

/-- **The row's one `BRANCH` interaction**, a pull under `branch_cond`. If `branch_cond` is a
count the pull owes nothing more; if it is not, the pull is granted nothing, so its guarantee
holds for free. Either way an ensemble can go on without knowing that `branch_cond` is a
bit, which needs `BRANCH`'s own guarantee out of the way first. -/
theorem branch_requirement_or_guarantee :
    (∀ i ∈ ((main prog tsBase input).operations offset).interactions,
      i.channel = Branch.channelC → i.Requirements env) ∨
    (∀ i ∈ ((main prog tsBase input).operations offset).interactions,
      i.channel = Branch.channelC → i.Guarantees env) := by
  obtain ⟨⟨v_timestamp, v_pc0, v_pc1, v_rs1, v_rs2, v_rd, v_readRegister1, v_readRegister2, v_writeRegister, v_imm0, v_imm1, v_halfLen, v_wordInstr, v_alu, v_aluFlags, v_add, v_sub, v_memory, v_memFlags, v_branch, v_ecall⟩,
    ⟨w_nextPc0, w_nextPc1, w_rvd0, w_rvd1, w_pcDoubleRead, w_rv1_0, w_rv1_1, w_rv2_0, w_rv2_1, w_arg2_0, w_arg2_1, w_res0, w_res1, w_res2, w_res3, w_branchCond⟩,
    ⟨u_prevTs1, u_prevTs2, u_prevTsD, u_oldRd0, u_oldRd1⟩⟩ := input
  by_cases h : CountUpTo muMax (Expression.eval env w_branchCond)
  · left
    intro i hi hch
    simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf] at hi
    repeat' rcases hi with rfl | hi
    all_goals first
      | (other_bus hch; done)
      | (simp only [circuit_norm]; exact .inr h)
  · right
    intro i hi hch
    simp only [circuit_norm, main, areBytes, isBit, addIf, isBitIf] at hi
    repeat' rcases hi with rfl | hi
    all_goals first
      | (other_bus hch; done)
      | (simp only [circuit_norm]; exact fun h' => absurd h' h)

end LambdaVM.CPU
