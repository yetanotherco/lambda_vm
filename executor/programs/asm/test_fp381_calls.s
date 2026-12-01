	.data
	.align 3
# X and Y: two Fp2 values (twelve doublewords each, c0 then c1), not reduced.
x_val:
	.dword 0xfffffffffffffffa, 0x5555555555555555, 99, 7, 11, 0x0ffffffffffffffd
	.dword 3, 0, 0x1234, 0, 0, 0x0800000000000000
y_val:
	.dword 0xdeadbeef, 0xffffffffffffffff, 0xabcd, 0, 5, 0x0ffffffffffffff0
	.dword 9, 8, 7, 6, 5, 4
d_val:
	.dword 0, 0, 0, 0, 0, 0
	.dword 0, 0, 0, 0, 0, 0

	.text
	.attribute	5, "rv64i2p1"
	.globl	main
main:
	# The BLS12-381 field calls: a7 = -19 (base field) or -20 (extension),
	# a0 = the result's address, a1 = X's, a2 = Y's, a3 = 0 multiply, 1 add,
	# 2 subtract. Each shape of aliasing once.
	la	s0, x_val
	la	s1, y_val
	la	s2, d_val

	# Base field: D = X * Y.
	mv	a0, s2
	mv	a1, s0
	mv	a2, s1
	li	a3, 0
	li	a7, -19
	ecall
	# X = X + Y (the result over the first operand).
	mv	a0, s0
	mv	a1, s0
	mv	a2, s1
	li	a3, 1
	li	a7, -19
	ecall
	# D = X - D (the result over the second operand).
	mv	a0, s2
	mv	a1, s0
	mv	a2, s2
	li	a3, 2
	li	a7, -19
	ecall
	# D = D * D (all three one place).
	mv	a0, s2
	mv	a1, s2
	mv	a2, s2
	li	a3, 0
	li	a7, -19
	ecall

	# Extension: D = D * Y (the result over the first operand).
	mv	a0, s2
	mv	a1, s2
	mv	a2, s1
	li	a3, 0
	li	a7, -20
	ecall
	# X = Y - X.
	mv	a0, s0
	mv	a1, s1
	mv	a2, s0
	li	a3, 2
	li	a7, -20
	ecall
	# D = D + X.
	mv	a0, s2
	mv	a1, s2
	mv	a2, s0
	li	a3, 1
	li	a7, -20
	ecall
	# D = D * D.
	mv	a0, s2
	mv	a1, s2
	mv	a2, s2
	li	a3, 0
	li	a7, -20
	ecall
	# The result one word along, over itself: D[1..] = D * X (base field).
	addi	a0, s2, 8
	mv	a1, s2
	mv	a2, s0
	li	a3, 0
	li	a7, -19
	ecall

	# Commit D's twelve doublewords.
	li	a0, 1
	mv	a1, s2
	li	a2, 96
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall
