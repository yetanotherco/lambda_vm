	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
.Lfunc_end0:
	.globl	main
main:
	addi    a2,zero,1
	addi    a3,zero,1
	addi    a0,zero,2
	bne     a2, a3, 12
	li	a0, 0
	j	.Lexit			# to the halt call (a return to pc 0 is an error)
	unimp				# a wrong path traps: the run fails
.Lexit:
	li	a0, 0
	li	a7, 93
	ecall
.Lfunc_end1:
	.size	main, .Lfunc_end1-main
