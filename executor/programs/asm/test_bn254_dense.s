	.attribute	5, "rv64i2p1"
	.data
	.align 3
# G = (1, 2), bn254's generator: x then y, four little-endian doublewords each.
g_pt:
	.dword 1, 0, 0, 0
	.dword 2, 0, 0, 0
k_seed:
	.dword 0x0123456789abcdef, 0xfedcba9876543210, 0x0f1e2d3c4b5a6978, 0x20e1d2c3b4a59687
k_one:
	.dword 1, 0, 0, 0
# The running point, 64 bytes.
pt:
	.zero 64

	.text
	.globl	main
main:
	# bn254 multiplications by count, for measurements: the private input's
	# first u32 (0xFF000004) is the count, its second (0xFF000008) the mode.
	# One seed call pt = [k_seed]G, then `count` calls:
	#   mode 0: pt = [x(pt)]pt, a dense scalar (about 379 steps) and a new
	#           point each call;
	#   mode 1: pt = [1]pt, a call with no step.
	# Then the point is committed (64 bytes) and the guest halts.
	li	t0, 0xFF000000
	lw	t4, 4(t0)
	lw	t5, 8(t0)
	la	s0, pt
	mv	a0, s0
	la	a1, g_pt
	la	a2, k_seed
	li	a3, 1
	li	a7, -17
	ecall
	beqz	t4, done
	bnez	t5, ones
dense:
	mv	a0, s0
	mv	a1, s0
	mv	a2, s0
	li	a3, 1
	li	a7, -17
	ecall
	addi	t4, t4, -1
	bnez	t4, dense
	j	done
ones:
	mv	a0, s0
	mv	a1, s0
	la	a2, k_one
	li	a3, 1
	li	a7, -17
	ecall
	addi	t4, t4, -1
	bnez	t4, ones
done:
	mv	a1, s0
	li	a0, 1
	li	a2, 64
	li	a7, 64
	ecall
	li	a0, 0
	li	a7, 93
	ecall
