    .globl main
main:
    la s0, low
    la s1, high
    la s2, modulus

    # Square in place: 7 * 7 mod 11 = 5.
    mv a0, s0
    mv a1, s0
    mv a2, s2
    li a3, 0
    li a7, -13
    ecall

    # Both inputs alias the low output: 5 * 5 + 5 + 2 = 32.
    mv a0, s0
    mv a1, s1
    mv a2, s0
    mv a3, s0
    li a7, -14
    ecall

    # Replace the high word with 2 and the low word with 10.
    mv a0, s1
    mv a1, s0
    mv a2, s2
    li a7, -15
    ecall

    # Subtract the quotient from the remainder modulo 11.
    mv a0, s0
    mv a1, s1
    mv a2, s2
    li a3, 2
    li a7, -13
    ecall

    li a0, 1
    mv a1, s0
    li a2, 64
    li a7, 64
    ecall

    li a0, 0
    li a7, 93
    ecall

    .data
    .p2align 3
low:
    .dword 7, 0, 0, 0
high:
    .dword 2, 0, 0, 0
modulus:
    .dword 11, 0, 0, 0
