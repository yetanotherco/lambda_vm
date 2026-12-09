# The byte-swap call (ECALL -24, x10 reversed in place) on four values, one
# read by the very next instruction, two swaps in a row (the value back) and
# three (the swap), and one JUMPDEST analysis (a block with both calls: their
# tables in kind order). Commits the six results and the bitmap (56 bytes).
	.data
	.align 3
vals:
	.dword 0x0123456789abcdef, 0, 0xffffffffffffffff, 0x00000000000000ff
code1:
	.byte 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b
out:
	.zero 48
bitmap:
	.zero 8

	.text
	.attribute	5, "rv64i2p1"
	.globl	main
main:
	la	t0, vals
	la	t1, out
	li	a7, -24
	ld	a0, 0(t0)
	ecall
	sd	a0, 0(t1)
	ld	a0, 8(t0)
	ecall
	sd	a0, 8(t1)
	ld	a0, 16(t0)
	ecall
	sd	a0, 16(t1)
	ld	a0, 24(t0)
	ecall
	add	t2, a0, a0
	sd	t2, 24(t1)
	ld	a0, 0(t0)
	ecall
	ecall
	sd	a0, 32(t1)
	ld	a0, 0(t0)
	ecall
	ecall
	ecall
	sd	a0, 40(t1)
	la	a0, bitmap
	la	a1, code1
	li	a2, 1
	li	a7, -23
	ecall

	li	a0, 1
	la	a1, out
	li	a2, 56
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall
