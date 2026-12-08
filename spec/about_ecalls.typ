#import "/book.typ": book-page
#show: book-page("about_ecalls.typ")

= ECALL numbers

The executor decodes the raw 64-bit value in x17 (a7). The negative values below are written as signed integers and encoded in two's complement. Each call defines its own register and memory results. (`executor/src/vm/instruction/execution.rs:24–47`, `executor/src/vm/instruction/execution.rs:67–107`)

#table(columns: (auto, 1fr), table.header([*a7*], [*Operation*]),
  [1], [Print the UTF-8 string at x10 of length x11.],
  [2], [Return a panic error with that UTF-8 string.],
  [64], [Write x12 bytes at x11 to public output. x10 supplies file descriptor 1 and receives the byte count.],
  [93], [Halt with next PC zero.],
  [−1], [SHA-256 compression of one block into the supplied state.],
  [−5], [Keccak-256 digest of a buffer.],
  [−12], [Recover a secp256k1 public key and write its status.],
  [−13], [256-bit modular multiplication, addition or subtraction.],
  [−14], [256-bit multiply-add with low and high outputs.],
  [−15], [512-by-256-bit division with quotient and remainder.],
  [−17], [BN254 G1 scalar multiplication.],
  [−19], [Arithmetic in the BLS12-381 base field.],
  [−20], [Arithmetic in its quadratic extension.],
  [−21], [Arithmetic in the BN254 base field.],
  [−22], [Arithmetic in its quadratic extension.],
  [−23], [Build the EVM JUMPDEST bitmap.],
  [−30], [Copy a byte range with snapshot semantics (memcpy or memmove).],
  [−31], [Copy forward at a gap of eight bytes to propagate a memset seed.],
)

Print and panic are executor operations. The write and halt behavior is defined in `executor/src/vm/instruction/execution.rs:687–726` and `executor/src/vm/instruction/execution.rs:1014–1016`. Hash, recovery and DMA numbers are defined in `executor/src/vm/instruction/execution.rs:113–151`, `executor/src/vm/instruction/execution.rs:233–251` and `executor/src/vm/instruction/execution.rs:298`. The integer, curve, field and bitmap contracts are in `executor/src/arith.rs:5–53`, `executor/src/bn254.rs:6–27`, `executor/src/fp381.rs:6–23` and `executor/src/jumpdest.rs:5–19`.
