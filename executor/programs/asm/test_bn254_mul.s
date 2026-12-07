	.data
	.align 3
# G = (1, 2), bn254's generator, and -G = (1, p - 2); each coordinate four
# little-endian doublewords, x then y.
g_pt:
	.dword 1, 0, 0, 0
	.dword 2, 0, 0, 0
neg_g:
	.dword 1, 0, 0, 0
	.dword 0x3c208c16d87cfd45, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029
# Scalars: 1, r + 1 (both k = 1: no step), 45, and one above 4r (reduced
# with q = 4 or 5).
k_one:
	.dword 1, 0, 0, 0
k_r_plus_one:
	.dword 0x43e1f593f0000002, 0x2833e84879b97091, 0xb85045b68181585d, 0x30644e72e131a029
k_small:
	.dword 45, 0, 0, 0
k_big:
	.dword 0x0123456789abcdef, 0xfedcba9876543210, 0x0f1e2d3c4b5a6978, 0xf0e1d2c3b4a59687
# Four results, 64 bytes each.
out:
	.zero 256

	.text
	.attribute	5, "rv64i2p1"
# a0 = the result's address, a1 = P's, a2 = K's, a3 = 1 (multiply).
	.macro bn254_mul r, p, k
	la	a0, \r
	la	a1, \p
	la	a2, \k
	li	a3, 1
	li	a7, -17
	ecall
	.endm

	.globl	main
main:
	# out[0] = [1]G, out[1] = [45]G, out[2] = [K](-G), out[3] = [r + 1]G.
	la	s0, out
	bn254_mul out, g_pt, k_one
	addi	a0, s0, 64
	la	a1, g_pt
	la	a2, k_small
	li	a3, 1
	li	a7, -17
	ecall
	addi	a0, s0, 128
	la	a1, neg_g
	la	a2, k_big
	li	a3, 1
	li	a7, -17
	ecall
	addi	a0, s0, 192
	la	a1, g_pt
	la	a2, k_r_plus_one
	li	a3, 1
	li	a7, -17
	ecall
	# The result over the point: out[1] = [45]out[1].
	addi	a0, s0, 64
	addi	a1, s0, 64
	la	a2, k_small
	li	a3, 1
	li	a7, -17
	ecall
	# The scalar inside the result: out[2] = [x(out[2])]G.
	addi	a0, s0, 128
	la	a1, g_pt
	addi	a2, s0, 128
	li	a3, 1
	li	a7, -17
	ecall
	# The result half over the point: out[1..] at out[0] + 32 = [45]out[0].
	addi	a0, s0, 32
	mv	a1, s0
	la	a2, k_small
	li	a3, 1
	li	a7, -17
	ecall

	# Commit the four results.
	li	a0, 1
	mv	a1, s0
	li	a2, 256
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall
