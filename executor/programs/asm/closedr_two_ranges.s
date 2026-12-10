	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
	.globl	main
main:
	# PoC closed ranges (prover/src/tests/closedr_block_tests.rs): a run the
	# test cuts in two. The first half writes stack words and commits 4
	# bytes; the second half reads those words back (values that cross the
	# cut), writes a heap page only it touches, commits 4 more bytes, halts.

	addi	sp, sp, -64
	li	t0, 0			# i
	li	t1, 8			# n
first:
	slli	t2, t0, 3
	add	t2, t2, sp
	addi	t3, t0, 100
	mul	t3, t3, t3
	sd	t3, 0(t2)		# stack[i] = (i + 100)^2
	addi	t0, t0, 1
	blt	t0, t1, first

	li	t0, 0xAA
	sb	t0, 0(sp)		# overwrite the low byte of stack[0]
	li	a0, 1
	mv	a1, sp
	li	a2, 4
	li	a7, 64
	ecall				# commit stack[0]'s 4 low bytes

	# Spin so the cut falls between the halves.
	li	t0, 0
	li	t1, 24
spin:
	addi	t0, t0, 1
	blt	t0, t1, spin

	lui	t4, 0x80		# heap page 0x80000, range 1's alone
	li	t0, 0
	li	t1, 8
second:
	slli	t2, t0, 3
	add	t2, t2, sp
	ld	t3, 0(t2)		# a word range 0 wrote
	xori	t3, t3, 0x55
	sd	t3, 0(t2)
	slli	t5, t0, 3
	add	t5, t5, t4
	sd	t3, 0(t5)		# heap[i] = stack[i] ^ 0x55
	addi	t0, t0, 1
	blt	t0, t1, second

	li	a0, 1
	mv	a1, t4
	li	a2, 4
	li	a7, 64
	ecall				# commit heap[0]'s 4 low bytes

	addi	sp, sp, 64
	li	a0, 0
	li	a7, 93
	ecall
