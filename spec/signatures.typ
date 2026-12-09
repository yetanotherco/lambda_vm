#import "/book.typ": book-page
#import "/src.typ": load_signatures, load_config
#import "/expr.typ": type_to_code

#show: book-page("signatures.typ")

= RISC-V block buses

The table pairs each Rust bus name with its tag in the chip descriptions. The width counts field
elements after packing. Here `T` denotes one clock element, `timestamp`
denotes its two dispatch words, and addresses, register values and ALU
operands each use low and high 32-bit words. A register request with eight
value lanes puts its two words first and fills the remaining six lanes with
zero. In the typed chip notation an output is written before the semicolon.
Each entry gives the wire order, then the types in chip notation.
`prover/src/tables/types.rs:244`, `prover/src/tables/types.rs:373`,
`prover/src/tables/types.rs:423`, `crypto/stark/src/lookup.rs:216`,
`prover/src/tables/register_residual.rs:84`.

#let config = load_config()
#let sigs = load_signatures(config).signatures
#let field-count(t) = {
  if type(t) == array {
    t.at(1) * field-count(t.first())
  } else {
    config.variables.types.find(v => v.label == t).subtypes.len()
  }
}
#let arity(s) = s.input.map(field-count).sum() + if "output" in s { field-count(s.output) } else { 0 }
#let arguments(s) = {
  let inputs = s.input.map(type_to_code).join([, ])
  if "output" in s { type_to_code(s.output) + [; ] + inputs } else { inputs }
}
#let bus(id, rust-name, name, width, fields, file) = {
  let matches = sigs.filter(s => s.kind == "interaction" and s.tag == name and arity(s) == width)
  assert(matches.len() == 1, message: "Expected one " + name + " signature of width " + str(width))
  (
    [#id], [#raw(rust-name) #linebreak() #text(size: 8pt, raw(name))], [#width],
    [#raw(fields) #linebreak()
     #text(size: 8pt, arguments(matches.first())) #linebreak()
     #text(size: 8pt, raw("prover/src/tables/" + file))],
  )
}
#table(
  columns: (auto, auto, auto, 1fr),
  align: (right + top, left + top, right + top, left + top),
  table.header([*ID*], [*Bus / chip tag*], [*Width*], [*Ordered fields*]),
  ..bus(0, "AreBytes", "ARE_BYTES", 2, "x, y", "bitwise.rs:1011"),
  ..bus(1, "IsHalfword", "IS_HALF", 1, "x", "bitwise.rs:1026"),
  ..bus(2, "IsB20", "IS_B20", 1, "x", "bitwise.rs:1041"),
  ..bus(6, "Msb8", "MSB8", 2, "x, msb", "bitwise.rs:945"),
  ..bus(7, "Msb16", "MSB16", 2, "x, msb", "bitwise.rs:963"),
  ..bus(8, "Zero", "ZERO", 2, "x, is_zero", "bitwise.rs:985"),
  ..bus(9, "Hwsl", "HWSL", 4, "x, shift, low, carry", "bitwise.rs:1060"),
  ..bus(14, "Memw", "MEMW", 24, "old[8], 1, address, value[8], timestamp, 1, 0, 0", "register_residual.rs:84"),
  ..bus(14, "Memw", "MEMW", 16, "1, address, value[8], timestamp, 1, 0, 0", "register_residual.rs:84"),
  ..bus(17, "Branch", "BRANCH", 9, "next_pc, pc, offset, register, JALR", "branch.rs:311"),
  ..bus(18, "Decode", "DECODE", 5, "pc, imm, packed_decode", "decode.rs:381"),
  ..bus(19, "Ecall", "ECALL", 4, "timestamp, syscall", "cpu.rs:1277"),
  ..bus(21, "Commit", "COMMIT", 2, "index, byte", "copy_w.rs:1070"),
  ..bus(22, "Keccak", "KECCAK", 203, "T, block, round, state[200]", "keccak_w.rs:563"),
  ..bus(23, "KeccakRc", "KECCAK_RC", 9, "round, rc[8]", "keccak_rc.rs:135"),
  ..bus(24, "ByteAlu", "BYTE_ALU", 4, "op, x, y, result", "bitwise.rs:1090"),
  ..bus(25, "Alu", "ALU", 7, "lhs, rhs, flags, result", "cpu.rs:1123"),
  ..bus(26, "MemoryOp", "MEMOP", 9, "T, 0, address, value, flags, result", "word_cpu.rs:92"),
  ..bus(27, "Cpu32", "CPU32", 5, "T, 0, pc, half_length", "cpu.rs:1147"),
  ..bus(28, "Ecdas", "ECDAS", 133, "0, timestamp, xA[32], yA[32], xG[32], yG[32], round, op", "ecdas.rs:371"),
  ..bus(30, "Bit", "BIT", 3, "timestamp, round", "ecdas.rs:1426"),
  ..bus(38, "KeccakSponge", "KECCAK_SPONGE", 216, "T, block, remaining, source, output, state[200], offset, carried[8]", "keccak_w.rs:523"),
  ..bus(39, "Reg", "REG", 4, "register, T, value", "register.rs:279"),
  ..bus(40, "MemWord", "MEM_WORD", 5, "address, T, value", "word_memory.rs:55"),
  ..bus(41, "MemWordMsg", "MEM_WORD_MSG", 6, "1, address, T, new", "word_memory.rs:67"),
  ..bus(41, "MemWordMsg", "MEM_WORD_MSG", 8, "0, address, T, old, new", "word_memory.rs:86"),
  ..bus(42, "CopyWordNext", "COPY_WORD_NEXT", 17, "T, destination, source, count, is_set, is_write, shift, carried[8]", "copy_w.rs:879"),
  ..bus(46, "LocalAreBytes", "LOCAL_ARE_BYTES", 2, "x, y", "local_bytes.rs:54"),
  ..bus(47, "LocalByteAlu", "LOCAL_BYTE_ALU", 4, "op, x, y, result", "local_bytes.rs:62"),
  ..bus(48, "ShaRound", "SHA_ROUND", 11, "T, 0, round, a, b, c, d, e, f, g, h", "sha256_round.rs:155"),
  ..bus(49, "ShaM", "SHA256_M", 4, "T, 0, index, word", "sha256_round.rs:142"),
  ..bus(50, "ShaK", "SHA256_K", 2, "round, constant", "sha256_k.rs:46"),
  ..bus(53, "BnChain", "BN_CHAIN", 69, "1, timestamp, xA[16], yA[16], xG[16], yG[16], round, op", "bn254.rs:784"),
  ..bus(54, "BnBit", "BN_BIT", 4, "1, timestamp, index", "bn254.rs:803"),
  ..bus(55, "JumpDestNext", "JUMPDEST_NEXT", 7, "T, source, destination, remaining, state", "jumpdest.rs:405"),
  ..bus(56, "JumpDestStep", "JUMPDEST_STEP", 4, "state, byte, next, hit", "jumpdest.rs:480"),
)
The two local byte buses balance within a group. The Commit receiver is
computed from the public output. Register tokens and RAM tokens have separate
bus IDs. Both word-message shapes use ID 41 and begin with a distinct kind.
`prover/src/tables/local_bytes.rs:28`, `prover/src/tables/types.rs:300`,
`prover/src/tables/word_memory.rs:20`.

= Templates

#table(
  columns: (auto, 1fr),
  table.header([*Template*], [*Arguments*]),
  ..for s in sigs.filter(s => s.kind == "template") {
    ([#raw(s.tag)], [#if "cond" in s [#raw(s.cond) ⇒ ]#arguments(s)])
  }
)

IS_BIT and the two carry checks in ADD/SUB are row equations. IS_BYTE
uses a byte-pair lookup. SIGN combines the gated MSB16 lookup with a zero
sign in unsigned mode. NEG checks the two carries of negation with ZERO
lookups.
`prover/src/constraints/templates.rs:230`, `prover/src/constraints/templates.rs:323`,
`prover/src/tables/cpu32.rs:433`, `prover/src/tables/cpu32.rs:528`,
`prover/src/tables/cpu32.rs:698`, `prover/src/tables/dvrm.rs:620`.
