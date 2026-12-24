/* start.S: LambdaVM entry point of the C++ guest.
 *
 * The VM starts at the ELF entry with sp = 0xffff_ffff_ffff_fff0 (16-aligned); gp
 * is unused (the build links with -mno-relax). Runs the static constructors,
 * calls main, and halts with exit status 0 only when main returned 0. Any other
 * return stops the VM through the panic call instead (zeg_lambda_fail), so a run
 * that did not validate the block never ends in a clean halt.
 *
 * Adapted from ziskethone's cpp-guest/zisk/_start.s (MIT/Apache-2.0). */
        .section .text.init,"ax",@progbits
        .globl  _start
        .p2align 2
        .type   _start, @function
_start:
        /* C++ static constructors: every pointer in [__init_array_start, __init_array_end). */
        la      s0, __init_array_start
        la      s1, __init_array_end
1:      bgeu    s0, s1, 2f
        ld      t0, 0(s0)
        jalr    t0
        addi    s0, s0, 8
        j       1b
2:
        call    main
        bnez    a0, 3f
        li      a0, 0           /* exit status 0, the only one the HALT table accepts */
        li      a7, 93          /* Halt */
        ecall
3:      call    zeg_lambda_fail /* noreturn */
4:      j       4b
        .size   _start, .-_start
