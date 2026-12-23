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

/-- The bus IDs the verifier proofs use (`Verifier.rustBusId`), for the check against `BusId`. -/
meta def exportBusIds : IO Unit := do
  let names := ["ARE_BYTES", "IS_HALF", "IS_B20", "MSB8", "MSB16", "ZERO", "HWSL", "BRANCH",
    "COMMIT", "KECCAK", "KECCAK_RC", "BYTE_ALU", "ALU", "LOCAL_ARE_BYTES", "LOCAL_BYTE_ALU"]
  let json := Json.mkObj (names.map fun n => (n, toJson (Verifier.rustBusId n).val))
  IO.FS.writeFile "export/bus_ids.json" (json.pretty 100)
  IO.println "wrote export/bus_ids.json"

public meta def main : IO Unit := do
  exportCircuit "lt" LT.main
  exportCircuit "eq" EQ.main
  exportCircuit "shift" SHIFT.main
  exportCircuit "bytewise" BYTEWISE.main
  exportCircuit "mul" MUL.main
  exportCircuit "dvrm" DVRM.main
  exportCircuit "branch" BRANCH.main
  exportCircuit "keccak_round" KECCAK_ROUND.main
  exportBitwise
  exportKeccakRc
  exportLocalBytes
  exportBusIds
