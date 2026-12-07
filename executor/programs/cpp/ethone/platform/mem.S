/* mem.S: memcpy, memmove, memset and memcmp of the C++ guest.
 *
 * The same routines as the Rust guests' runtime (syscalls/src/entrypoint.rs, keep
 * the two in step): memcpy and memmove are the copy call (-30) in chunks of at most
 * 256 bytes, memmove walking the chunks backwards when the destination starts
 * inside the source; memset seeds eight bytes and propagates them with the fill
 * call (-31); memcmp compares a doubleword at a time (an unaligned doubleword load
 * is one instruction on this VM). */

        .equ    COPY_CALL, -30
        .equ    FILL_CALL, -31
        .equ    MAX_CHUNK, 256

        .section .text.memcpy,"ax",@progbits
        .p2align 2
        .globl  memcpy
        .type   memcpy, @function
memcpy:
        mv      t0, a0
        mv      t1, a2
        beqz    t1, 2f
1:      li      a2, MAX_CHUNK
        bgeu    t1, a2, 3f
        mv      a2, t1
3:      li      a7, COPY_CALL
        ecall
        sub     t1, t1, a2
        add     a0, a0, a2
        add     a1, a1, a2
        bnez    t1, 1b
2:      mv      a0, t0
        ret
        .size   memcpy, .-memcpy

        .section .text.memmove,"ax",@progbits
        .p2align 2
        .globl  memmove
        .type   memmove, @function
memmove:
        mv      t0, a0
        beqz    a2, .Lmove_done
        bgeu    a1, a0, .Lmove_fwd      /* src >= dst: forward is safe */
        add     t2, a1, a2
        bgeu    a0, t2, .Lmove_fwd      /* dst >= src + n: disjoint */
        add     a0, a0, a2              /* dst inside [src, src + n): from the end */
        add     a1, a1, a2
        mv      t1, a2
.Lmove_back:
        li      a2, MAX_CHUNK
        bgeu    t1, a2, 1f
        mv      a2, t1
1:      sub     a0, a0, a2
        sub     a1, a1, a2
        li      a7, COPY_CALL
        ecall
        sub     t1, t1, a2
        bnez    t1, .Lmove_back
        j       .Lmove_done
.Lmove_fwd:
        mv      t1, a2
2:      li      a2, MAX_CHUNK
        bgeu    t1, a2, 3f
        mv      a2, t1
3:      li      a7, COPY_CALL
        ecall
        sub     t1, t1, a2
        add     a0, a0, a2
        add     a1, a1, a2
        bnez    t1, 2b
.Lmove_done:
        mv      a0, t0
        ret
        .size   memmove, .-memmove

        .section .text.memset,"ax",@progbits
        .p2align 2
        .globl  memset
        .type   memset, @function
memset:
        mv      t0, a0
        beqz    a2, .Lset_done
        li      t2, 16
        bltu    a2, t2, .Lset_bytes
        sb      a1, 0(a0)               /* seed eight bytes, byte stores (any alignment) */
        sb      a1, 1(a0)
        sb      a1, 2(a0)
        sb      a1, 3(a0)
        sb      a1, 4(a0)
        sb      a1, 5(a0)
        sb      a1, 6(a0)
        sb      a1, 7(a0)
        addi    t1, a2, -8
        mv      a1, a0                  /* the fill call reads from the seed */
        addi    a0, a0, 8
1:      li      a2, MAX_CHUNK
        bgeu    t1, a2, 2f
        mv      a2, t1
2:      li      a7, FILL_CALL
        ecall
        sub     t1, t1, a2
        add     a0, a0, a2
        add     a1, a1, a2
        bnez    t1, 1b
        j       .Lset_done
.Lset_bytes:
        mv      t1, a2
3:      sb      a1, 0(a0)
        addi    a0, a0, 1
        addi    t1, t1, -1
        bnez    t1, 3b
.Lset_done:
        mv      a0, t0
        ret
        .size   memset, .-memset

        .section .text.memcmp,"ax",@progbits
        .p2align 2
        .globl  memcmp
        .type   memcmp, @function
memcmp:
        beqz    a2, .Lcmp_equal
        lbu     a3, 0(a0)
        lbu     a4, 0(a1)
        bne     a3, a4, .Lcmp_byte_diff
        li      t0, 8
        bltu    a2, t0, .Lcmp_bytes
        add     a5, a0, a2              /* where the last doubleword of each operand starts */
        addi    a5, a5, -8
        add     a6, a1, a2
        addi    a6, a6, -8
.Lcmp_words:
        ld      t1, 0(a0)
        ld      t2, 0(a1)
        bne     t1, t2, .Lcmp_word_diff
        addi    a0, a0, 8
        addi    a1, a1, 8
        bltu    a0, a5, .Lcmp_words
        ld      t1, 0(a5)
        ld      t2, 0(a6)
        bne     t1, t2, .Lcmp_word_diff
.Lcmp_equal:
        li      a0, 0
        ret
.Lcmp_word_diff:
        andi    a3, t1, 0xff
        andi    a4, t2, 0xff
        bne     a3, a4, .Lcmp_byte_diff
        srli    t1, t1, 8
        srli    t2, t2, 8
        j       .Lcmp_word_diff
.Lcmp_bytes:
        addi    a0, a0, 1
        addi    a1, a1, 1
        addi    a2, a2, -1
        beqz    a2, .Lcmp_equal
        lbu     a3, 0(a0)
        lbu     a4, 0(a1)
        beq     a3, a4, .Lcmp_bytes
.Lcmp_byte_diff:
        sub     a0, a3, a4
        ret
        .size   memcmp, .-memcmp
