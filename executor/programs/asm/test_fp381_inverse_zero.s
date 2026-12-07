	.data
	.align 3
# Y = p: zero modulo BLS12-381's p, so it has no inverse.
y_val:
	.dword 0xb9feffffffffaaab, 0x1eabfffeb153ffff, 0x6730d2a0f6b0f624
	.dword 0x64774b84f38512bf, 0x4b1ba7b6434bacd7, 0x1a0111ea397fe69a
x_val:
	.dword 1, 0, 0, 0, 0, 0
d_val:
	.dword 7, 7, 7, 7, 7, 7

	.text
	.attribute	5, "rv64i2p1"
	.globl	main
main:
# FP381 (ecall -19) inverting Y: the executor refuses the call and stops the
# run before the result is written; the exit below is never reached.
	la	a0, d_val
	la	a1, x_val
	la	a2, y_val
	li	a3, 3
	li	a7, -19
	ecall

	li	a0, 0
	li	a7, 93
	ecall
