	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
	.globl	main
main:
	# Both call families in one run: test_arith256's four arithmetic calls
	# (ecalls -13, -14, -15), then test_sha256's four SHA-256 compressions
	# (ecall -1). Commits the 64 arithmetic bytes (low, high), then the
	# 32-byte SHA-256 state.
	la	s0, low
	la	s1, high
	la	s2, modulus

	# Square in place: 7 * 7 mod 11 = 5.
	mv	a0, s0
	mv	a1, s0
	mv	a2, s2
	li	a3, 0
	li	a7, -13
	ecall

	# Both inputs alias the low output: 5 * 5 + 5 + 2 = 32.
	mv	a0, s0
	mv	a1, s1
	mv	a2, s0
	mv	a3, s0
	li	a7, -14
	ecall

	# Replace the high word with 2 and the low word with 10.
	mv	a0, s1
	mv	a1, s0
	mv	a2, s2
	li	a7, -15
	ecall

	# Subtract the quotient from the remainder modulo 11.
	mv	a0, s0
	mv	a1, s1
	mv	a2, s2
	li	a3, 2
	li	a7, -13
	ecall

	li	a7, -1

	la	a0, state
	la	a1, message
	ecall

	la	a0, state
	la	a1, state
	ecall

	la	a0, state
	la	a1, pad
	ecall

	la	a0, state
	la	a1, message
	ecall

	li	a0, 1
	mv	a1, s0
	li	a2, 64
	li	a7, 64
	ecall

	li	a0, 1
	la	a1, state
	li	a2, 32
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall

	.data
	.balign	8
low:
	.dword 7, 0, 0, 0
high:
	.dword 2, 0, 0, 0
modulus:
	.dword 11, 0, 0, 0
pad:
	.byte 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
state:
	.byte 106,9,230,103,187,103,174,133,60,110,243,114,165,79,245,58,81,14,82,127,155,5,104,140,31,131,217,171,91,224,205,25
after:
	.byte 200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231
message:
	.byte 97,98,99,128,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,24
