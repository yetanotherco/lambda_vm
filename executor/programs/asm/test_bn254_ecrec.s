	.data
	.align 3
# G = (1, 2), bn254's generator, and a scalar above r.
g_pt:
	.dword 1, 0, 0, 0
	.dword 2, 0, 0, 0
k_big:
	.dword 0x0123456789abcdef, 0xfedcba9876543210, 0x0f1e2d3c4b5a6978, 0x2f1e2d3c4b5a6978
out:
	.zero 128

	.text
	.attribute	5, "rv64i2p1_m2p0_zmmul1p0"
	.globl	main
main:
	# One ECREC call (ECALL -12, test_ecrec's first signature) and two bn254
	# multiplications (ECALL -17) in one block: their step tables apart
	# (ECDAS and ECDAS_BN254), each chain on its own buses.
	addi	sp, sp, -176

	# --- call 1 ---
	li	t0, 0xDF93B6A1E4BA8432
	sd	t0, 0(sp)
	li	t0, 0x1F89E40074C68ABE
	sd	t0, 8(sp)
	li	t0, 0x15A359511C68533B
	sd	t0, 16(sp)
	li	t0, 0x3971C5D2F3511056
	sd	t0, 24(sp)
	li	t0, 0x4EA528F7F2B2D497
	sd	t0, 32(sp)
	li	t0, 0x1DB1F63722A162D5
	sd	t0, 40(sp)
	li	t0, 0x344CC2FCE726D632
	sd	t0, 48(sp)
	li	t0, 0x57D05B099E72B070
	sd	t0, 56(sp)
	li	t0, 0x4433221100EEFFC0
	sd	t0, 64(sp)
	li	t0, 0xBBAA009988776655
	sd	t0, 72(sp)
	li	t0, 0x33221100FFEEDDCC
	sd	t0, 80(sp)
	li	t0, 0xBBAA998877665544
	sd	t0, 88(sp)
	addi	a0, sp, 96
	addi	a1, sp, 0
	addi	a2, sp, 64
	li	a3, 0
	li	a7, -12
	ecall

	# bn254: out[0] = [K]G, out[1] = [K]out[0].
	la	a0, out
	la	a1, g_pt
	la	a2, k_big
	li	a3, 1
	li	a7, -17
	ecall
	la	s0, out
	addi	a0, s0, 64
	mv	a1, s0
	la	a2, k_big
	li	a3, 1
	li	a7, -17
	ecall

	# Commit the key (72 bytes) and the two points (128).
	li	a0, 1
	addi	a1, sp, 96
	li	a2, 72
	li	a7, 64
	ecall
	li	a0, 1
	mv	a1, s0
	li	a2, 128
	li	a7, 64
	ecall

	addi	sp, sp, 176
	li	a0, 0
	li	a7, 93
	ecall
