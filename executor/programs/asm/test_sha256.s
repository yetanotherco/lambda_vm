	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
	.globl	main
main:
	# SHA-256 compression (ecall -1): x10 = the 32-byte state (replaced),
	# x11 = one 64-byte block; both 8-aligned.
	#
	#   call | state | block              | case
	#   -----+-------+--------------------+-------------------------------------
	#     0  | state | message            | "abc" from the IV: its digest
	#     1  | state | state              | the block's first four words are the state
	#     2  | state | state - 32 (pad)   | the block's last four words are the state
	#     3  | state | message            | a fourth compression, chained
	#
	# The state is committed at the end: 32 bytes.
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
	la	a1, state
	li	a2, 32
	li	a7, 64
	ecall

	li	a0, 0
	li	a7, 93
	ecall

	.data
	.balign	8
pad:
	.byte 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32
state:
	.byte 106,9,230,103,187,103,174,133,60,110,243,114,165,79,245,58,81,14,82,127,155,5,104,140,31,131,217,171,91,224,205,25
after:
	.byte 200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231
message:
	.byte 97,98,99,128,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,24
