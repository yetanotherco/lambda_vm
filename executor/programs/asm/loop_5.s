	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
.Lfunc_end0:
	.globl	main
main:
	addi    a3,zero,5
	addi    a2,zero,0
	bne     a2, a3, 16
	addi    a4,zero,5
	beq     a2, a4, .Lexit		# the loop ran five times
	unimp				# a wrong path traps: the run fails
	addi    a2,a2,1
	jal     zero,-20
.Lexit:
	li	a0, 0
	li	a7, 93
	ecall
.Lfunc_end1:
	.size	main, .Lfunc_end1-main
