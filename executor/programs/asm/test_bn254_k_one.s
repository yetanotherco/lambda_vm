	.data
	.align 3
# G = (1, 2), bn254's generator.
g_pt:
	.dword 1, 0, 0, 0
	.dword 2, 0, 0, 0
# Scalars whose residue is 1: 1 and r + 1. Neither makes a step.
k_one:
	.dword 1, 0, 0, 0
k_r_plus_one:
	.dword 0x43e1f593f0000002, 0x2833e84879b97091, 0xb85045b68181585d, 0x30644e72e131a029
out:
	.zero 128

	.text
	.attribute	5, "rv64i2p1"
	.globl	main
main:
	# out[0] = [1]G, out[1] = [r + 1]G: G twice, by bn254 calls (ECALL -17)
	# that make no step.
	la	a0, out
	la	a1, g_pt
	la	a2, k_one
	li	a3, 1
	li	a7, -17
	ecall
	la	s0, out
	addi	a0, s0, 64
	la	a1, g_pt
	la	a2, k_r_plus_one
	li	a3, 1
	li	a7, -17
	ecall

	li	a0, 1
	mv	a1, s0
	li	a2, 128
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall
