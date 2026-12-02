	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
	.globl	main
main:
	# Two blocks of calls, each one SHA-256 compression (ECALL -1), one
	# 256-bit multiply-mod (ECALL -13) and one BN254 base-field multiply
	# (ECALL -21), apart by a 17-cycle loop, then a 17-cycle loop before the
	# commit and the halt. The cycles below hold when each `la` is two
	# instructions; were the linker to make one of one, every later cycle
	# moves down by at most 7. With windows of 4 cycles a cut at window 2
	# (cycle 8) leaves every call to the last range, at window 9 (cycle 36)
	# block A to the first range and block B to the last, at window 18
	# (cycle 72) both blocks to the first range: each cut holds under either
	# expansion. Keep the cycles in the comments if this file changes.
	la	s0, state		# 0-1
	la	s1, message		# 2-3
	la	s2, low			# 4-5
	la	s3, modulus		# 6-7
	la	s4, x_bn		# 8-9
	la	s5, y_bn		# 10-11
	la	s6, d_bn		# 12-13

	# Block A.
	mv	a0, s0			# 14
	mv	a1, s1			# 15
	li	a7, -1			# 16
	ecall				# 17: SHA-256
	mv	a0, s2			# 18
	mv	a1, s2			# 19
	mv	a2, s3			# 20
	li	a3, 0			# 21
	li	a7, -13			# 22
	ecall				# 23: 7 * 7 mod 11
	mv	a0, s6			# 24
	mv	a1, s4			# 25
	mv	a2, s5			# 26
	li	a3, 0			# 27
	li	a7, -21			# 28
	ecall				# 29: D = X * Y in BN254's base field

	li	t0, 8			# 30
1:	addi	t0, t0, -1		# 31, 33, ..., 45
	bnez	t0, 1b			# 32, 34, ..., 46

	# Block B: the same calls on block A's results.
	mv	a0, s0			# 47
	mv	a1, s0			# 48
	li	a7, -1			# 49
	ecall				# 50: SHA-256 of the state
	mv	a0, s2			# 51
	mv	a1, s2			# 52
	mv	a2, s3			# 53
	li	a3, 0			# 54
	li	a7, -13			# 55
	ecall				# 56: 5 * 5 mod 11
	mv	a0, s6			# 57
	mv	a1, s6			# 58
	mv	a2, s5			# 59
	li	a3, 0			# 60
	li	a7, -21			# 61
	ecall				# 62: D = D * Y

	li	t0, 8			# 63
2:	addi	t0, t0, -1		# 64, 66, ..., 78
	bnez	t0, 2b			# 65, 67, ..., 79

	# Commit the SHA-256 state, then halt.
	li	a0, 1			# 80
	mv	a1, s0			# 81
	li	a2, 32			# 82
	li	a7, 64			# 83
	ecall				# 84
	li	a0, 0			# 85
	li	a7, 93			# 86
	ecall				# 87: halt

	.data
	.balign	8
state:
	.byte 106,9,230,103,187,103,174,133,60,110,243,114,165,79,245,58,81,14,82,127,155,5,104,140,31,131,217,171,91,224,205,25
message:
	.byte 97,98,99,128,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,24
	.balign	8
low:
	.dword 7, 0, 0, 0
modulus:
	.dword 11, 0, 0, 0
x_bn:
	.dword 3, 0, 0, 0
y_bn:
	.dword 5, 0, 0, 0
d_bn:
	.dword 0, 0, 0, 0
