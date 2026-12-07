	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
.Lfunc_end0:
	.globl	main
main:
	li	a0, 1			# halts with exit code 1: no success
	li	a7, 93
	ecall
.Lfunc_end1:
	.size	main, .Lfunc_end1-main
