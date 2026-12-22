module

public meta import LambdaVM
public meta import Clean.Circuit.Json

/-!
Exports the operations of each modeled chip as JSON, for the differential check against the
Rust prover (`prover/src/tests/lean_diff.rs`), and the bus IDs of the verifier proofs. Variables
are numbered in `Row` field order, which is the Rust column order.

BITWISE has no row circuit: its export is the table size, the size of every static lookup
channel, and a sample of the table: the precomputed columns of `Bitwise.row i` and the message
every channel serves at row `i`. LOCAL_BYTES is exported the same way.
-/

open Lean LambdaVM

meta def exportCircuit (name : String) {Row : TypeMap} [ProvableType Row]
    (main : Var Row (F p) → Circuit (F p) Unit) : IO Unit := do
  let ops := (main (varFromOffset Row 0)).operations 0
  let json := Json.mkObj [("name", name), ("columns", size Row), ("operations", toJson ops)]
  IO.FS.writeFile s!"export/{name}.json" (json.pretty 100)
  IO.println s!"wrote export/{name}.json"

/-- BITWISE rows to sample: every `z` with edge bytes for `x` and `y` (the last row
included), and pseudo-random rows. -/
meta def bitwiseIndices : List ℕ :=
  let edge := [0, 1, 0x7F, 0x80, 0xFF]
  let grid := (List.range 16).flatMap fun z =>
    edge.flatMap fun y => edge.map fun x => Bitwise.index x y z
  let random := (List.range 256).map fun k => (k * 2654435761 + 12345) % Bitwise.numRows
  grid ++ random

meta def rowJson (r : Bitwise.Row) : Json :=
  toJson [r.x, r.y, r.z, r.and, r.or, r.xor, r.msb8, r.msb16, r.zero, r.sll, r.sllc]

/-- The messages a static lookup channel serves at each sampled row: `perRow` consecutive
entries of its table per BITWISE row (BYTE_ALU serves three, one per `opsel`). -/
meta def channelJson {M : TypeMap} [ProvableType M] (slc : StaticLookupChannel (F p) M)
    (perRow : ℕ) (indices : List ℕ) : IO Json := do
  let table := slc.table.toArray
  let messages ← indices.mapM fun i => (List.range perRow).mapM fun k => do
    let some m := table[perRow * i + k]?
      | throw <| IO.userError s!"{slc.name}: no entry {perRow * i + k} in a table of {table.size}"
    pure ((toElements m).toList.map fun e : F p => e.val)
  pure <| Json.mkObj [("channel", slc.name), ("size", table.size), ("messages", toJson messages)]

meta def exportBitwise : IO Unit := do
  let indices := bitwiseIndices
  let channels ← [
    channelJson Bitwise.areBytesTable 1 indices,
    channelJson Bitwise.isHalfTable 1 indices,
    channelJson Bitwise.isB20Table 1 indices,
    channelJson Bitwise.msb8Table 1 indices,
    channelJson Bitwise.msb16Table 1 indices,
    channelJson Bitwise.zeroTable 1 indices,
    channelJson Bitwise.hwslTable 1 indices,
    channelJson Bitwise.byteAluTable 3 indices].mapM id
  let json := Json.mkObj [("name", "bitwise"), ("numRows", Bitwise.numRows),
    ("indices", toJson indices),
    ("rows", Json.arr (indices.map (rowJson ∘ Bitwise.row)).toArray),
    ("channels", Json.arr channels.toArray)]
  IO.FS.writeFile "export/bitwise.json" json.compress
  IO.println "wrote export/bitwise.json"

/-- KECCAK_RC is small enough to export whole: 32 rows, padding included, one message each,
and the message is exactly the nine precomputed columns. So there is no sampling here and no
separate `rows` field -- the channel's messages *are* the table, and `lean_diff_keccak_rc`
checks every one of them against `generate_row` and against the Rust receiver. -/
meta def exportKeccakRc : IO Unit := do
  let channel ← channelJson KeccakRc.table 1 (List.range KeccakRc.numRows)
  let json := Json.mkObj [("name", "keccak_rc"), ("numRows", KeccakRc.numRows),
    ("channels", Json.arr #[channel])]
  IO.FS.writeFile "export/keccak_rc.json" json.compress
  IO.println "wrote export/keccak_rc.json"

/-- Field sets to sample for DECODE. `decode.rs` has no constraints and no fixed table -- its
rows are the program's -- so there is no circuit or table to export. What the differential can
pin is the one piece of arithmetic the chip does carry: `packed_decode`. These cover each flag
alone, each byte field at its edges, and pseudo-random mixtures. -/
meta def decodeSamples : List DecodeCore.Fields :=
  let zero : DecodeCore.Fields :=
    ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  let ofLists (f : List ℕ) (b : List ℕ) : DecodeCore.Fields :=
    ⟨f.getD 0 0, f.getD 1 0, f.getD 2 0, f.getD 3 0, f.getD 4 0, f.getD 5 0, f.getD 6 0,
     f.getD 7 0, f.getD 8 0, f.getD 9 0,
     b.getD 0 0, b.getD 1 0, b.getD 2 0, b.getD 3 0, b.getD 4 0, b.getD 5 0⟩
  -- one flag at a time, every other field zero
  let singles := (List.range 10).map fun i =>
    ofLists ((List.range 10).map fun j => if i = j then 1 else 0) []
  -- one byte field at a time, at each edge; 0 is left out because `zero` already covers it
  -- and repeating it per field would give six identical rows
  let edges := [1, 0x1F, 0x7F, 0x80, 0xFF]
  let bytes := (List.range 6).flatMap fun i =>
    edges.map fun v => ofLists [] ((List.range 6).map fun j => if i = j then v else 0)
  -- every flag and every byte at once
  let full := ofLists (List.replicate 10 1) (List.replicate 6 0xFF)
  -- each field of each sample drawn on its own, through SplitMix64's finalizer: a linear
  -- `h` would tie the flags to the parity of `k + j` and each byte to the one before it
  let random := (List.range 64).map fun k =>
    let h := fun (s : ℕ) =>
      let x := (k * 16 + s + 1) * 0x9E3779B97F4A7C15 % 2 ^ 64
      let x := (x ^^^ (x >>> 30)) * 0xBF58476D1CE4E5B9 % 2 ^ 64
      let x := (x ^^^ (x >>> 27)) * 0x94D049BB133111EB % 2 ^ 64
      x ^^^ (x >>> 31)
    ofLists ((List.range 10).map fun j => h j % 2)
            ((List.range 6).map fun j => h (j + 10) % 256)
  [zero, full] ++ singles ++ bytes ++ random

/-- An entry with the one-entry `Program` that holds it. -/
meta def decodeProgram (e : DECODE.Entry) (h : e.WellFormed) : DECODE.Entry × DECODE.Program :=
  (e, DECODE.Program.single e h)

/-- Entries whose `DECODE` message is taken out of `DECODE.table` itself, through a
one-entry `Program`, so the differential pins the order the chip's bus interaction sends.
The first has five pairwise distinct elements, nonzero high limbs among them, so any
permutation of `Msg` shows; the second is the padding entry at `pc = 1`; the third mixes
flags and bytes. -/
meta def decodePrograms : List (DECODE.Entry × DECODE.Program) :=
  [ decodeProgram
      ⟨0x80001234, 7, 0xFFFFFFFF, 5,
       ⟨1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF⟩⟩
      ⟨by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  , decodeProgram
      ⟨1, 0, 0, 0, ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩⟩
      ⟨by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩
  , decodeProgram
      ⟨0x1000, 0xFFFFFFFF, 0x12345678, 0xFFFFFFFF,
       ⟨1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 3, 0x1F, 7, 2, 0x21, 0x80⟩⟩
      ⟨by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩ ]

/-- DECODE exports the sixteen fields of each sample and the element they pack into, so
`lean_diff_decode` can check `DecodeCore.pack` against `ShrunkDecode::pack`, and, for the
entries of `decodePrograms`, the message `DECODE.table` serves, so it can check the element
order against the chip's bus interaction. The chip's five value columns are preprocessed
from the program and its one interaction carries them unchanged. -/
meta def exportDecode : IO Unit := do
  let samples := decodeSamples.map fun f =>
    toJson [f.flag 0, f.flag 1, f.flag 2, f.flag 3, f.flag 4, f.flag 5, f.flag 6, f.flag 7,
            f.flag 8, f.flag 9, f.byte 0, f.byte 1, f.byte 2, f.byte 3, f.byte 4, f.byte 5,
            DecodeCore.pack f]
  let entries ← decodePrograms.mapM fun (e, prog) => do
    let channel ← channelJson (DECODE.table prog) 1 [0]
    let f := e.fields
    pure <| Json.mkObj [
      ("entry", toJson [e.pcLo, e.pcHi, e.immLo, e.immHi,
        f.flag 0, f.flag 1, f.flag 2, f.flag 3, f.flag 4, f.flag 5, f.flag 6, f.flag 7,
        f.flag 8, f.flag 9, f.byte 0, f.byte 1, f.byte 2, f.byte 3, f.byte 4, f.byte 5]),
      ("channel", channel)]
  let json := Json.mkObj [("name", "decode"), ("samples", Json.arr samples.toArray),
    ("entries", Json.arr entries.toArray)]
  IO.FS.writeFile "export/decode.json" json.compress
  IO.println "wrote export/decode.json"

/-- LOCAL_BYTES rows to sample: every pair of edge bytes, which includes the last row, and
pseudo-random rows. -/
meta def localBytesIndices : List ℕ :=
  let edge := [0, 1, 0x7F, 0x80, 0xFF]
  let grid := edge.flatMap fun y => edge.map fun x => LocalBytes.index x y
  let random := (List.range 256).map fun k => (k * 2654435761 + 12345) % LocalBytes.numRows
  grid ++ random

/-- LOCAL_BYTES the way BITWISE is exported: the table size, the precomputed columns of the
sampled rows, and the messages each channel serves there (`LOCAL_BYTE_ALU` serves two per
row, `AND` then `XOR`). -/
meta def exportLocalBytes : IO Unit := do
  let indices := localBytesIndices
  let channels ← [
    channelJson LocalBytes.localAreBytesTable 1 indices,
    channelJson LocalBytes.localByteAluTable 2 indices].mapM id
  let rowJson (r : LocalBytes.Row) : Json := toJson [r.x, r.y, r.and, r.xor]
  let json := Json.mkObj [("name", "local_bytes"), ("numRows", LocalBytes.numRows),
    ("indices", toJson indices),
    ("rows", Json.arr (indices.map (rowJson ∘ LocalBytes.row)).toArray),
    ("channels", Json.arr channels.toArray)]
  IO.FS.writeFile "export/local_bytes.json" json.compress
  IO.println "wrote export/local_bytes.json"

/-- The bus ID `Verifier.rustBusId` gives each channel name, for the check against `BusId`. -/
meta def exportBusIds : IO Unit := do
  let names := ["ARE_BYTES", "IS_HALF", "IS_B20", "MSB8", "MSB16", "ZERO", "HWSL", "MEMW", "BRANCH",
    "DECODE", "COMMIT", "KECCAK", "KECCAK_RC", "BYTE_ALU", "ALU", "CPU32", "REG", "LOCAL_ARE_BYTES",
    "LOCAL_BYTE_ALU"]
  let json := Json.mkObj (names.map fun n => (n, toJson (Verifier.rustBusId n).val))
  IO.FS.writeFile "export/bus_ids.json" (json.pretty 100)
  IO.println "wrote export/bus_ids.json"

/-- The register file `exportRegisterTrace` builds its trace from: pseudo-random words with
`x0` zero, `x1` all ones, and one word pair in each of `init` and `fini` whose low limb is `0`
and high limb `1`, so a model that read either half of a value from the wrong column would
show. -/
meta def registerInit (i : ℕ) : ℕ :=
  if i < 2 then 0 else if i < 4 then 2 ^ 32 - 1 else if i = 6 then 0 else if i = 7 then 1
  else (i * 2654435761 + 12345) % 2 ^ 32

meta def registerFini (i : ℕ) : ℕ :=
  if i < 2 then 0 else if i = 4 then 0 else if i = 5 then 1
  else (i * 40503 + 777) % 2 ^ 32

/-- A register's final timestamp, or none for every fifth one, which was never accessed, so
both branches of `traceRow`'s `getD 1` appear. The PC is excepted, though `255 % 5 = 0`, so that
its row's `TS` is not the `1` of the initial token. -/
meta def registerFinalTs (reg : ℕ) : Option ℕ :=
  if reg % 5 = 0 ∧ reg ≠ 255 then none else some (reg * 977 + 3)

/-- `REGISTER.traceRow` on every row of the table, with the inputs it was taken at, so
`lean_diff_register` can run `generate_trace` on the same inputs and compare cell by cell.
`padding_cancels` and the `IS_PC` lemmas are about `traceRow`; this is what ties it to the
Rust. It also carries `exportFinalPcTs`, the constant `register.json` is taken at, and
`registerBaseAddress` on each register row, for `register_base_address` to be compared with. -/
meta def exportRegisterTrace : IO Unit := do
  let words := REGISTER.numRegisters * REGISTER.wordsPerRegister
  let rows := (List.range REGISTER.numRows).map fun r =>
    let row : REGISTER.Row (F p) :=
      REGISTER.traceRow registerInit registerFini registerFinalTs r
    (toElements row).toList.map (·.val)
  let finalTs := (List.range REGISTER.numRegisters).map fun row =>
    let reg := REGISTER.registerOfRow row
    Json.arr #[toJson reg, match registerFinalTs reg with | some t => toJson t | none => Json.null]
  let baseAddress := (List.range REGISTER.numRegisters).map fun row =>
    REGISTER.registerBaseAddress (REGISTER.registerOfRow row)
  let json := Json.mkObj [("name", "register_trace"), ("numRows", REGISTER.numRows),
    ("numRegisters", REGISTER.numRegisters), ("finalPcTs", REGISTER.exportFinalPcTs),
    ("init", toJson ((List.range words).map registerInit)),
    ("fini", toJson ((List.range words).map registerFini)),
    ("finalTs", Json.arr finalTs.toArray), ("baseAddress", toJson baseAddress),
    ("rows", toJson rows)]
  IO.FS.writeFile "export/register_trace.json" json.compress
  IO.println "wrote export/register_trace.json"

public meta def main : IO Unit := do
  exportCircuit "lt" LT.main
  exportCircuit "eq" EQ.main
  exportCircuit "shift" SHIFT.main
  exportCircuit "bytewise" BYTEWISE.main
  exportCircuit "mul" MUL.main
  exportCircuit "dvrm" DVRM.main
  exportCircuit "branch" BRANCH.main
  exportCircuit "keccak_round" KECCAK_ROUND.main
  exportCircuit "register" (REGISTER.main (REGISTER.exportFinalPcTs : F p))
  exportCircuit "memw_r" MEMW_R.main
  exportCircuit "halt" HALT.main
  exportCircuit "mem_load8" MEM_LOAD8.main
  exportCircuit "mem_store8" MEM_STORE8.main
  exportCircuit "memw_w" MEMW_W.main
  exportCircuit "mem_loadw" MEM_LOADW.main
  exportCircuit "mem_storew" MEM_STOREW.main
  exportCircuit "mem_load2w" MEM_LOAD2W.main
  exportCircuit "mem_store2w" MEM_STORE2W.main
  exportCircuit "page_w" (PAGE_W.main PAGE_W.exportBase)
  exportCircuit "page_p" (PAGE_W.mainPrivate PAGE_W.exportBlock)
  exportCircuit "page_z" (PAGE_W.mainZero PAGE_W.exportBlock)
  exportCircuit "cpu" (CPU.main CPU.exportProgram (CPU.exportTsBase : F p))
  exportCircuit "cpu32" (CPU32.main CPU32.exportProgram)
  exportRegisterTrace
  exportBitwise
  exportKeccakRc
  exportDecode
  exportLocalBytes
  exportBusIds
