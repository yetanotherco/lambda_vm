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

# The same inputs in the BN254 layout, with only four words in each component.
x_bn:
	.dword 0xfffffffffffffffa, 0x5555555555555555, 99, 7
	.dword 3, 0, 0x1234, 0
y_bn:
	.dword 0xdeadbeef, 0xffffffffffffffff, 0xabcd, 0
	.dword 9, 8, 7, 6
d_bn:
	.zero 64

	.text
	.attribute	5, "rv64i2p1"
# a0 = result, a1 = X, a2 = Y, a3 = 0 multiply / 1 add / 2 subtract / 3 invert Y.
# Invert the preceding result in place. X has an ordinary, distinct read.
	.macro invert number
	mv	a0, s2
	mv	a1, s0
	mv	a2, s2
	li	a3, 3
	li	a7, \number
	ecall
	.endm

# Run all four operations in each field and exercise operand aliasing.
	.macro field_calls x, y, d, fp, fp2, bytes
	la	s0, \x
	la	s1, \y
	la	s2, \d

	# Base field: D = X * Y.
	mv	a0, s2
	mv	a1, s0
	mv	a2, s1
	li	a3, 0
	li	a7, \fp
	ecall
	# X = X + Y (the result over the first operand).
	mv	a0, s0
	mv	a1, s0
	mv	a2, s1
	li	a3, 1
	li	a7, \fp
	ecall
	# D = X - D (the result over the second operand).
	mv	a0, s2
	mv	a1, s0
	mv	a2, s2
	li	a3, 2
	li	a7, \fp
	ecall
	# D = D * D (all three one place).
	mv	a0, s2
	mv	a1, s2
	mv	a2, s2
	li	a3, 0
	li	a7, \fp
	ecall

	# Extension: D = D * Y (the result over the first operand).
	mv	a0, s2
	mv	a1, s2
	mv	a2, s1
	li	a3, 0
	li	a7, \fp2
	ecall
	# X = Y - X.
	mv	a0, s0
	mv	a1, s1
	mv	a2, s0
	li	a3, 2
	li	a7, \fp2
	ecall
	# D = D + X.
	mv	a0, s2
	mv	a1, s2
	mv	a2, s0
	li	a3, 1
	li	a7, \fp2
	ecall
	# D = D * D.
	mv	a0, s2
	mv	a1, s2
	mv	a2, s2
	li	a3, 0
	li	a7, \fp2
	ecall
	invert \fp
	invert \fp2
	# The result one word along, over itself: D[1..] = D * X (base field).
	addi	a0, s2, 8
	mv	a1, s2
	mv	a2, s0
	li	a3, 0
	li	a7, \fp
	ecall

	# Commit the extension-width result.
	li	a0, 1
	mv	a1, s2
	li	a2, \bytes
	li	a7, 64
	ecall

	.endm

	.globl	main
main:
	field_calls x_val, y_val, d_val, -19, -20, 96
	field_calls x_bn, y_bn, d_bn, -21, -22, 64

	li	a0, 0
	li	a7, 93
	ecall
