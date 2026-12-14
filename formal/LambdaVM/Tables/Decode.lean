module

public import LambdaVM.Field
public import LambdaVM.StaticLookup
public import LambdaVM.Tables.DecodeCore

@[expose] public section

/-!
# DECODE: the program's instruction table

`prover/src/tables/decode.rs`. Six columns -- `pc` as `DWordWL` (2), `packed_decode` (1),
`imm` as `DWordWL` (2) and the multiplicity -- and **no constraints at all**. Its one bus
interaction receives `DECODE[pc, imm, packed_decode]` from the CPU table.

## What binds this table, and where

The five value columns are preprocessed. The verifier holds them and checks a proof's claimed
openings against its own copy, built from the ELF by `instructions_from_elf`: in the `.rs`'s
words, "this is what binds a proof to the program it claims to run". That check is **outside
the AIR**, so no constraint of this chip asserts it and no theorem here can.

The table is also **not fixed**: it is the program's instructions, one row a `pc`. So unlike
`KeccakRc`, whose 24 rows are a constant, this channel is taken against a program, and the
model carries that program as a parameter.

What the model therefore says is exactly what the AIR gives: a message on this bus is a row
of **the committed table**, whatever program that table came from. Tying that table to an ELF
is the verifier's job, and the model says so rather than pretending to prove it.

## Which spec

`spec/src/decode.toml` is identical by hash in `origin/main`, `origin/spec/main` and
`zf/spec-update@402ad9389` (PR #1049, open), so there is nothing to choose between. The PR
does rewrite `cpu.toml` and `cpu32.toml`, which consume `packed_decode`; whoever models those
has to read the PR's versions.

The bit layout of `packed_decode` is `packed_decode_shrunk` in `prover/src/tables/types.rs`,
not the prose list in `decode.toml`, which stops at bit 57 and does not name the interior of
`alu_flags`. It lives in `DecodeCore`, with `pack_inj`: the value names one instruction and no
other, which is what lets CPU's unpacking constraints pin anything.
-/

namespace LambdaVM.DECODE

open LambdaVM.DecodeCore

/-- A message on the DECODE bus, in `bus_interactions`' order: `pc` as two `DWordWL` limbs,
`imm` as two, then `packed_decode` direct. Five bus elements, as the `.rs` emits them. -/
structure Msg (F : Type) where
  pcLo : F
  pcHi : F
  immLo : F
  immHi : F
  packed : F
deriving ProvableStruct

/-- One row of the program's instruction table, as naturals: a `pc`, its immediate, and the
sixteen decoded fields packed. -/
structure Entry where
  pcLo : ℕ
  pcHi : ℕ
  immLo : ℕ
  immHi : ℕ
  fields : Fields

namespace Entry

/-- The message this row answers with. -/
def toMsg (e : Entry) : Msg ℕ := ⟨e.pcLo, e.pcHi, e.immLo, e.immHi, pack e.fields⟩

/-- What `generate_decode_trace` writes: the four limbs are words, and the packed fields are
well formed, so `pack` lands below `2 ^ 58`. -/
structure WellFormed (e : Entry) : Prop where
  pcLoLt : e.pcLo < 2 ^ 32
  pcHiLt : e.pcHi < 2 ^ 32
  immLoLt : e.immLo < 2 ^ 32
  immHiLt : e.immHi < 2 ^ 32
  fieldsWf : e.fields.WellFormed

theorem packed_lt {e : Entry} (h : e.WellFormed) : (toMsg e).packed < 2 ^ 58 :=
  pack_lt h.fieldsWf

end Entry

/-- The committed program: its instruction table, one entry a `pc`. The model takes this as a
parameter because the table is the program, not a constant. -/
structure Program where
  entries : List Entry
  wellFormed : ∀ e ∈ entries, e.WellFormed

namespace Program

/-- The rows the channel is taken against. -/
def rows (prog : Program) : List (Msg ℕ) := prog.entries.map Entry.toMsg

theorem mem_rows_iff {prog : Program} {m : Msg ℕ} :
    m ∈ prog.rows ↔ ∃ e ∈ prog.entries, e.toMsg = m := by
  simp [rows, List.mem_map]

end Program

/-- `DECODE[pc, imm, packed_decode]` (`BusId::Decode`): the message is a row of the committed
instruction table. The chip has no constraints, so this is the whole of what it asserts --
and the table's tie to an ELF is checked by the verifier against the preprocessed columns,
outside the AIR. -/
def table (prog : Program) : StaticLookupChannel (F p) Msg where
  name := "DECODE"
  table := prog.rows.map fun m =>
    ⟨(m.pcLo : F p), (m.pcHi : F p), (m.immLo : F p), (m.immHi : F p), (m.packed : F p)⟩
  Guarantees m :=
    ∃ e ∈ prog.entries,
      m.pcLo.val = e.pcLo ∧ m.pcHi.val = e.pcHi ∧
      m.immLo.val = e.immLo ∧ m.immHi.val = e.immHi ∧
      m.packed.val = pack e.fields
  guarantees_iff := by
    rintro ⟨pcLo, pcHi, immLo, immHi, packed⟩
    simp only [List.mem_map, Program.mem_rows_iff, Msg.mk.injEq]
    constructor
    · rintro ⟨e, he, h0, h1, h2, h3, hp⟩
      refine ⟨e.toMsg, ⟨e, he, rfl⟩, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [Entry.toMsg]; rw [← h0]; exact ZMod.natCast_zmod_val pcLo
      · simp only [Entry.toMsg]; rw [← h1]; exact ZMod.natCast_zmod_val pcHi
      · simp only [Entry.toMsg]; rw [← h2]; exact ZMod.natCast_zmod_val immLo
      · simp only [Entry.toMsg]; rw [← h3]; exact ZMod.natCast_zmod_val immHi
      · simp only [Entry.toMsg]; rw [← hp]; exact ZMod.natCast_zmod_val packed
    · rintro ⟨m, ⟨e, he, rfl⟩, h0, h1, h2, h3, hp⟩
      subst h0; subst h1; subst h2; subst h3; subst hp
      have hw := prog.wellFormed e he
      refine ⟨e, he, ?_, ?_, ?_, ?_, ?_⟩
      · exact val_natCast_of_lt_two_pow_40 (by simp only [Entry.toMsg]; have := hw.pcLoLt; omega)
      · exact val_natCast_of_lt_two_pow_40 (by simp only [Entry.toMsg]; have := hw.pcHiLt; omega)
      · exact val_natCast_of_lt_two_pow_40 (by simp only [Entry.toMsg]; have := hw.immLoLt; omega)
      · exact val_natCast_of_lt_two_pow_40 (by simp only [Entry.toMsg]; have := hw.immHiLt; omega)
      · -- `packed` is the one value that can pass `2 ^ 40`: it packs 58 bits, so it needs
        -- the bound against `p` itself rather than the `2 ^ 40` helper the limbs use.
        exact ZMod.val_natCast_of_lt (by
          simp only [Entry.toMsg]
          exact lt_trans (pack_lt hw.fieldsWf) (by decide))

/-- The channel a puller names: CPU and CPU32 both pull it. -/
abbrev channel (prog : Program) : Channel (F p) Msg := (table prog).toChannel

/-! ## What CPU gets out of a pull

A chip that pulls `DECODE` learns the message is some program entry. Composed with
`DecodeCore.pack_inj`, that pins the sixteen fields: the `packed_decode` it holds unpacks to
one instruction and no other. These two are the interface CPU and CPU32 will use. -/

/-- A pulled message's packed value unpacks to its entry's fields. -/
theorem unpack_of_guarantees {prog : Program} {m : Msg (F p)}
    (h : (table prog).Guarantees m) :
    ∃ e ∈ prog.entries,
      (∀ i < 10, unpackFlag m.packed.val i = e.fields.flag i) ∧
      (∀ i < 6, unpackByte m.packed.val i = e.fields.byte i) := by
  obtain ⟨e, he, -, -, -, -, hp⟩ := h
  have hw := prog.wellFormed e he
  exact ⟨e, he, by rw [hp]; exact unpackFlag_pack hw.fieldsWf,
    by rw [hp]; exact unpackByte_pack hw.fieldsWf⟩

/-- A pulled message's four limbs are words and its packed value fits 58 bits. `Guarantees`
alone does not say this: it gives an entry, and the bounds live on `Program.wellFormed`, so
without this every consumer would cross the two by hand. -/
theorem bounds_of_guarantees {prog : Program} {m : Msg (F p)}
    (h : (table prog).Guarantees m) :
    m.pcLo.val < 2 ^ 32 ∧ m.pcHi.val < 2 ^ 32 ∧
    m.immLo.val < 2 ^ 32 ∧ m.immHi.val < 2 ^ 32 ∧ m.packed.val < 2 ^ 58 := by
  obtain ⟨e, he, h0, h1, h2, h3, hp⟩ := h
  have hw := prog.wellFormed e he
  exact ⟨by rw [h0]; exact hw.pcLoLt, by rw [h1]; exact hw.pcHiLt,
    by rw [h2]; exact hw.immLoLt, by rw [h3]; exact hw.immHiLt,
    by rw [hp]; exact pack_lt hw.fieldsWf⟩

end LambdaVM.DECODE
